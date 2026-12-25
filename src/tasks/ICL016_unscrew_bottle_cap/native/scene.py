"""Load the shared RoboDojo scene with one reviewed ICL016 bottle layout."""
import argparse
import json
import os
from pathlib import Path
from traceback import format_exc

import numpy as np
from scipy.spatial.transform import Rotation

from shared_runtime.camera_profile import (
    OFFICIAL_CAMERA_POSITION, OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG,
    OFFICIAL_FOCAL_LENGTH, OFFICIAL_HORIZONTAL_APERTURE, OFFICIAL_VERTICAL_APERTURE,
    OFFICIAL_TABLETOP_HEIGHT_M,
)

ROOT = Path(__file__).resolve().parent
REPO = Path("/data0/ouziyi/workspace/RoboDojo")
OFFICIAL = Path("/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets")
ASSETS = ROOT / "assets"
CAP_OFFSET = .104


def link_assets():
    for relative in (Path("Object/RoboDojo/Rigid"), Path("Object/RoboDojo"),
                     Path("Object"), Path(".")):
        for path in (OFFICIAL / relative).iterdir():
            target = ASSETS / relative / path.name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(path, target_is_directory=path.is_dir())


def project(pixel, height):
    x, y = np.asarray(pixel) / [1280., 720.] - .5
    ray = Rotation.from_euler("x", OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG, degrees=True).apply(
        [x * OFFICIAL_HORIZONTAL_APERTURE / OFFICIAL_FOCAL_LENGTH,
         -y * OFFICIAL_VERTICAL_APERTURE / OFFICIAL_FOCAL_LENGTH, -1.])
    camera = np.asarray(OFFICIAL_CAMERA_POSITION)
    return camera + ray * ((height - camera[2]) / ray[2])


def entry(label, position, orientation):
    category = "icl016_" + label
    metadata_file = ASSETS / f"Object/RoboDojo/Rigid/{category}/00000/metadata.json"
    metadata = json.loads(metadata_file.read_text())
    x, y, _ = position.tolist()
    return category, dict(category=category, category_idx=0, group=None,
                          xlim=[x, x], ylim=[y, y], zlim=None,
                          qpos=orientation, rotate_deg=0, rotate_rand=False,
                          relative_plane="Table", place_tag=None, margin=.005,
                          check_mode="bbox", need_check_stable=False, label=label,
                          default_pos=position.tolist(), default_ori=orientation,
                          scale=[1., 1., 1.], physics=metadata["physics"], visual={})


def make_scene(record):
    z = OFFICIAL_TABLETOP_HEIGHT_M + .035
    label = project(record["label_px"], z)
    cap = project(record["cap_px"], z)
    axis = cap - label
    axis /= np.linalg.norm(axis)
    yaw = np.arctan2(axis[1], axis[0])
    rotation = Rotation.from_euler("Z", yaw) * Rotation.from_euler("Y", np.pi / 2)
    if not np.allclose(rotation.apply([0., 0., 1.]), axis):
        raise ValueError("Bottle orientation is inconsistent with the marked cap")
    quat = np.roll(rotation.as_quat(), 1).tolist()
    body = label - axis * .019
    rigid = {category: [cfg] for category, cfg in
             (entry("body", body, quat), entry("cap", body + CAP_OFFSET * axis, quat))}
    return dict(human_reference=record, seed=record["seed"], bottle_axis_world=axis.tolist(),
                sim_registration="shared head camera normalized initial label and cap direction",
                layout=dict(Rigid=rigid, ProhibitedArea=[]))


def shift_scene(scene, delta):
    delta = [float(delta[0]), float(delta[1])]
    if np.linalg.norm(delta) > .040001:
        raise ValueError("Human layout correction cannot exceed 4 cm")
    for entries in scene["layout"]["Rigid"].values():
        for item in entries:
            item["default_pos"][0] += delta[0]
            item["default_pos"][1] += delta[1]
            item["xlim"] = [item["default_pos"][0]] * 2
            item["ylim"] = [item["default_pos"][1]] * 2
    scene["layout_shift_xy_m"] = delta


def read_records():
    source = ROOT / "layouts/human_pose_candidates.json"
    return {record["session_id"]: record for record in json.loads(source.read_text())
            if record["status"] == "reviewed"}


def attach_thread(stage, body, cap):
    from pxr import Gf, Sdf, UsdPhysics

    joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/ICL016ThreadPilot")
    joint.CreateBody0Rel().SetTargets([Sdf.Path(body)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(cap)])
    joint.CreateAxisAttr("Z")
    joint.CreateLocalPos0Attr(Gf.Vec3f(0., 0., CAP_OFFSET))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateCollisionEnabledAttr(False)
    return joint


def run(args, scene, on_environment=None):
    from shared_runtime.gpu_identity import resolve_gpu_selection
    from shared_runtime.official_launch import launch_official_app
    from shared_runtime.official_scene import create_official_scene

    link_assets()
    os.environ["ROBODOJO_ASSET_ROOT"] = str(ASSETS)
    selection = resolve_gpu_selection(args.gpu, graphics_order="kit_pci")
    out = args.output
    out.mkdir(parents=True)
    app = env = recorder = None
    try:
        app = launch_official_app(REPO, args.gpu, gpu_selection=selection, isolate_cuda=True,
                                  isaaclab_root=REPO / "third_party/IsaacLab")
        print("Isaac application started", flush=True)
        from unittest.mock import patch
        from env.scene_manager.objects.rigid import RigidObject
        from shared_runtime.native_x5 import numpy_value
        from shared_runtime.official_environment import load_official_config
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        from task.RoboDojo.tasks.put_bottles_into_dustbin import put_bottles_into_dustbin

        task_name = "put_bottles_into_dustbin"
        config = load_official_config(REPO, task_name, selection["cuda_gpu"], scene["seed"],
                                      capture_depth=True)
        configure_render_sync(config)
        original = RigidObject.__init__
        parts = {}

        def initialize(obj, *parameters, **kwargs):
            original(obj, *parameters, **kwargs)
            label = obj.instance_config.get("label")
            if label in ("cap", "body"):
                parts[label] = obj.prim_path
            if len(parts) == 2 and args.thread_pilot:
                attach_thread(obj.stage, parts["body"], parts["cap"])

        with patch.object(RigidObject, "__init__", initialize):
            env, config, visual = create_official_scene(
                REPO, task_name, selection["cuda_gpu"], scene["seed"], app, scene["layout"],
                native_config=config, task_factory=put_bottles_into_dustbin, capture_depth=True)
        visual["render_sync"] = render_sync_diagnostics(env)
        from gripper_visual import inspect_native_grippers, configure_camera_render
        visual["pathtracing"] = configure_camera_render()
        visual["gripper_housing"] = inspect_native_grippers(env.scene_manager.stage)
        print("Native environment reset", flush=True)
        objects = {obj.instance_config["label"]: obj for obj in
                   env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values()}
        poses = []
        for steps in (0, 75):
            for _ in range(steps):
                env.sim_step(render=False)
            sample = {}
            for label, obj in objects.items():
                pos, ori = obj.get_world_pose()
                sample[label] = dict(position_m=numpy_value(pos).tolist(),
                                     quaternion_wxyz=numpy_value(ori).tolist())
            poses.append(sample)
        if on_environment is not None:
            on_environment(env, config, visual, selection, objects)
            return
        if args.grasp_pilot or args.turn_pilot:
            from grasp_pilot import run_grasp
            motion = run_grasp(env, config, REPO, out, objects, args.right_arm, args.turn_pilot,
                               args.dataset)
            if args.dataset:
                result = dict(scene, **motion, visuals=visual, gpu_selection=selection,
                              asset_manifest=json.loads((ASSETS / "manifest.json").read_text()))
                (out / "episode.json").write_text(json.dumps(result, indent=2) + "\n")
                return
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        recorder = RGBVideoRecorder(env, out / "preview.mp4", camera_name="cam_head",
                                    fps=30, every_steps=1, all_cameras=True,
                                    include_third_person=True)
        recorder.warmup()
        for _ in range(5):
            env.sim_step(render=False)
            recorder.capture(force=True)
        result = dict(scene, poses=poses, visuals=visual, gpu_selection=selection,
                      thread_pilot=args.thread_pilot, camera_videos=recorder.camera_videos)
        (out / "scene_smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    except BaseException:
        (out / "failure.txt").write_text(format_exc())
        raise
    finally:
        if recorder is not None:
            recorder.close()
        if env is not None:
            env.close()
        if app is not None:
            app.close(wait_for_replicator=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="session_000")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--thread-pilot", action="store_true")
    parser.add_argument("--grasp-pilot", action="store_true")
    parser.add_argument("--turn-pilot", action="store_true")
    parser.add_argument("--right-arm", action="store_true")
    parser.add_argument("--dataset", action="store_true")
    parser.add_argument("--write-layouts", action="store_true")
    parser.add_argument("--layout-shift", nargs=2, type=float, default=(0., 0.))
    args = parser.parse_args()
    records = read_records()
    if args.write_layouts:
        queue = [make_scene(records[f"session_{index:03d}"]) for index in range(75)]
        (ROOT / "layouts/clean_queue.json").write_text(json.dumps(queue, indent=2) + "\n")
        return
    if args.output is None:
        parser.error("--output is required for a native run")
    if args.turn_pilot and not args.thread_pilot:
        parser.error("--turn-pilot requires --thread-pilot")
    if args.dataset and not args.turn_pilot:
        parser.error("--dataset requires --turn-pilot")
    scene = make_scene(records[args.session])
    shift_scene(scene, args.layout_shift)
    run(args, scene)


if __name__ == "__main__":
    main()
