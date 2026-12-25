"""Build and qualify the ICL036 Clean serveware scene on the shared X5 runtime."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np


TABLE_Z = 0.765
HEAD = "/World/envs/env_0/Camera_0/cam_head"
TASK = "organize_table"
INSTRUCTION = "Sort the plate, bowl and cup into their marked areas from left to right."
ITEMS = {
    "plate": {"model": 2, "start": [-0.26, -0.12], "goal": [-0.25, 0.20], "color": (0.36, 0.14, 0.06), "mass": 0.22},
    "bowl": {"model": 1, "start": [-0.015, -0.13], "goal": [0.0, 0.20], "color": (0.11, 0.32, 0.13), "mass": 0.32},
    "cup": {"model": 7, "start": [0.26, -0.11], "goal": [0.25, 0.20], "color": (0.05, 0.19, 0.48), "mass": 0.35},
}
ZONE_HALF_SIZE = (0.093, 0.087)
MOTION_SCALE = {"plate": 0.60, "bowl": 0.68, "cup": 1.0}
MOTION_GOALS = {"plate": (-0.25, -0.015), "bowl": (-0.04, -0.075), "cup": (0.25, -0.015)}
MIXED_STARTS = {"plate": (-0.149, -0.126), "bowl": (-0.272, -0.244), "cup": (0.242, -0.205)}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def layout_for_scene(repo, seed, motion=False, mixed_starts=False):
    from core.common.asset_paths import official_object_paths

    rng = np.random.default_rng(seed)
    layout = {"Rigid": {}, "Geometry": {}, "Articulation": {}}
    config = {"Rigid": []}
    evidence = {}
    for label, spec in ITEMS.items():
        paths = official_object_paths(repo, label, spec["model"])
        metadata = json.loads(paths["metadata"].read_text())
        scale = MOTION_SCALE[label] if motion else 1.0
        corners = np.asarray(metadata["geometry"]["aligned_bbox"]["vertices"], dtype=float) * scale
        physics = {"mass": spec["mass"], **metadata.get("physics", {}), "type": "rigid"}
        if motion and label == "cup":
            physics["mass"] = 0.15
        physics["mass"] *= scale ** 3
        start_xy = MIXED_STARTS[label] if mixed_starts else ([spec["start"][0], -0.23] if motion else spec["start"])
        goal_xy = MOTION_GOALS[label] if motion else spec["goal"]
        x, y = (np.asarray(start_xy) + rng.uniform(-0.014, 0.014, 2)).tolist()
        yaw = float(rng.uniform(-35.0, 35.0))
        half = math.radians(yaw) / 2
        start = [x, y, TABLE_Z - float(corners[:, 2].min()) + 0.002]
        orient = [math.cos(half), 0, 0, math.sin(half)]
        config["Rigid"].append({
            "common": {"relative_plane": "Table", "check_mode": "none", "place_tag": "up",
                       "xlim": [x, x], "ylim": [y, y], "rotate_rand": False},
            "category": [{"name": label, "index": [spec["model"]]}],
            "select_mode": {"nums": 1, "mode": "unique", "label": [label]},
        })
        layout["Rigid"][label] = [{
            "category": label, "category_idx": spec["model"], "label": label,
            "default_pos": start, "default_ori": orient, "xlim": [x, x], "ylim": [y, y],
            "zlim": None, "rotate_deg": 0, "rotate_rand": False, "place_tag": "up",
            "check_mode": "none", "qpos": [1, 0, 0, 0], "scale": [scale] * 3,
            "relative_plane": "Table", "group": None, "margin": 0.01,
            "need_check_stable": True, "visual": {}, "physics": physics,
        }]
        evidence[label] = {
            "model": spec["model"], "scale": scale, "mass_kg": physics["mass"],
            "bbox_local": corners.tolist(), "goal_center_xy": goal_xy,
            "goal_half_size_xy": ZONE_HALF_SIZE, "initial_yaw_deg": yaw,
            "metadata_sha256": hashlib.sha256(paths["metadata"].read_bytes()).hexdigest(),
        }
    return config, layout, evidence


def use_native_utils(repo):
    shim = Path(os.environ["ROBODOJO_UTILS_SHIM"]) / "utils"
    sys.path[:] = [str(repo)] + [
        entry for entry in sys.path if entry != str(repo) and not entry.rstrip("/").endswith("/cv2/utils")
    ]
    for name in tuple(sys.modules):
        if name == "utils" or name.startswith("utils."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        "utils", shim / "__init__.py", submodule_search_locations=[str(shim)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["utils"] = module
    spec.loader.exec_module(module)


def build_scene(repo, seed, gpu, app, task_config, layout):
    import yaml
    from omegaconf import OmegaConf
    from env.environment.task_env import TaskEnv
    import env.global_configs as paths
    import env.scene_manager.layout_manager as layout_manager
    from utils.pipeline_utils import process_config
    from core.common.asset_paths import asset_root, curobo_config_path
    from core.common.camera_stand import ensure_camera_stand
    from core.common.official_scene import create_official_scene
    from core.common.render_sync import configure_render_sync

    root = asset_root(repo)
    paths.ASSETS_PATH = str(root)
    paths.OBJECTS_PATH = str(root / "Object" / paths.BENCHMARK)
    paths.ROBOTS_PATH = str(root / "Robots")
    layout_manager.OBJECTS_PATH = paths.OBJECTS_PATH
    preset = yaml.safe_load((repo / "env_cfg/arx_x5.yml").read_text())
    settings = {
        section: yaml.safe_load((repo / "env_cfg" / section / (name + ".yml")).read_text())
        for section, name in preset["config"].items()
    }
    table = dict(settings["scene"]["Table"])
    table.setdefault("category_name", table["default"])
    layout.update(ensure_camera_stand({**layout, "Table": table}))
    stand = layout["Geometry"]["camera_stand"][0]
    x, y, z = stand["default_pos"]
    task_config["Geometry"] = [{
        "common": {"xlim": [x, x], "ylim": [y, y], "zlim": [z, z],
                   "qpos": stand["default_ori"], "rotate_rand": False, "relative_plane": stand["relative_plane"]},
        "category": [{"name": stand["category"], "index": [stand["category_idx"]]}],
        "select_mode": {"nums": 1, "mode": "unique", "label": [stand["label"]]},
    }]
    settings.update(task_env=task_config, eval_cfg=preset)
    config, _ = process_config(OmegaConf.create(settings), TASK)
    configure_render_sync(config)
    config.sim.scene.num_envs = 1
    config.sim.seed = [seed]
    config.robot.planner_device = f"cuda:{gpu}"
    config.robot.planner_override_path = str(curobo_config_path(repo))
    config.camera.annotator.capture_device = f"cuda:{gpu}"

    class ServewareScene(TaskEnv):
        def gen_instruction(self, env_idx):
            return [INSTRUCTION]

    return create_official_scene(
        repo, TASK, gpu, seed, app, layout, native_config=config, task_factory=ServewareScene
    )


def mark_regions(stage, evidence):
    from pxr import Gf, UsdGeom

    root = "/World/envs/env_0/ICL036TargetRegions"
    UsdGeom.Xform.Define(stage, root)
    w, h = ZONE_HALF_SIZE
    for name, spec in ITEMS.items():
        x, y = evidence[name]["goal_center_xy"]
        for edge, (cx, cy, dx, dy) in enumerate([
            (x, y - h, 2 * w, 0.005), (x, y + h, 2 * w, 0.005),
            (x - w, y, 0.005, 2 * h), (x + w, y, 0.005, 2 * h),
        ]):
            bar = UsdGeom.Cube.Define(stage, f"{root}/{name}_{edge}")
            bar.CreateSizeAttr(1)
            bar.AddTranslateOp().Set(Gf.Vec3d(cx, cy, TABLE_Z + 0.0008))
            bar.AddScaleOp().Set(Gf.Vec3f(dx, dy, 0.001))
            bar.CreateDisplayColorAttr([Gf.Vec3f(*spec["color"])])


def check_initial_state(env, evidence):
    from pxr import Usd, UsdPhysics
    from scipy.spatial.transform import Rotation
    from core.common.native_x5 import numpy_value

    scene = env.scene_manager
    objects = {obj.instance_config.get("label"): obj
               for obj in scene.get_objects(env_ids=[0], object_type="rigid").values()}
    stands = [obj for obj in scene.get_objects(env_ids=[0], object_type="geometry").values()
              if obj.instance_config.get("label") == "camera_stand"]
    if set(objects) != set(ITEMS) or len(stands) != 1 or not scene.stage.GetPrimAtPath(HEAD):
        raise RuntimeError("Expected the three serveware objects, shared stand and official head camera")
    for _ in range(96):
        env.sim_step(render=False)
    for label, obj in objects.items():
        pos, quat = obj.get_world_pose()
        position = numpy_value(pos).reshape(3)
        orientation = numpy_value(quat).reshape(4)
        rotation = Rotation.from_quat(np.roll(orientation, -1)).as_matrix()
        world_corners = np.asarray(evidence[label]["bbox_local"]) @ rotation.T + position
        linear = float(np.linalg.norm(numpy_value(obj.get_linear_velocity())))
        angular = float(np.linalg.norm(numpy_value(obj.get_angular_velocity())))
        root = scene.stage.GetPrimAtPath(obj.prim_path)
        colliders = [str(p.GetPath()) for p in Usd.PrimRange(root)
                     if p.HasAPI(UsdPhysics.CollisionAPI)
                     and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        floor_gap = float(world_corners[:, 2].min() - TABLE_Z)
        if not colliders or abs(floor_gap) > 0.025 or linear > 0.035 or angular > 0.25:
            raise RuntimeError(f"{label} failed initial contact or stability: colliders={len(colliders)}, "
                               f"gap={floor_gap:.4f}, linear={linear:.4f}, angular={angular:.4f}")
        upright = float(rotation[2, 2]) >= math.cos(math.radians(12))
        inside_goal = bool(np.all(np.abs(world_corners[:, :2] - np.asarray(evidence[label]["goal_center_xy"])) <= ZONE_HALF_SIZE))
        if not upright or inside_goal:
            raise RuntimeError(f"{label} must begin upright and outside its assigned region")
        evidence[label].update(prim_path=obj.prim_path, initial_position=position.tolist(),
                               initial_orientation=orientation.tolist(), initial_inside_goal=inside_goal,
                               floor_gap_m=floor_gap, linear_speed_m_s=linear, angular_speed_rad_s=angular,
                               collision_prims=colliders)
    return stands[0].prim_path


def snapshot(env, path):
    import cv2
    import omni.replicator.core as rep

    product = rep.create.render_product(HEAD, (640, 480), force_new=True, name="ICL036CleanPreview")
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    try:
        for _ in range(12):
            env.render()
        data = np.asarray(rgb.get_data())[:, :, :3].copy()
        if data.shape != (480, 640, 3) or data.std() < 5 or not cv2.imwrite(str(path), data[:, :, ::-1]):
            raise RuntimeError("Invalid head-camera preview")
    finally:
        rgb.detach([product.path])
        product.destroy()


def record_scene(env, output, seconds, physics_dt):
    from core.common.tiled_video_capture import RGBVideoRecorder

    fps = 30
    recorder = RGBVideoRecorder(env, output / "video_head.mp4", camera_name="cam_head",
                                fps=fps, every_steps=1, include_third_person=True)
    completed_steps = 0
    try:
        recorder.warmup()
        remaining_frames = seconds * fps - recorder.frame_count
        for frame in range(remaining_frames):
            target_steps = round((frame + 1) / (fps * physics_dt))
            for _ in range(target_steps - completed_steps):
                env.sim_step(render=False)
            completed_steps = target_steps
            recorder.capture(force=True)
    finally:
        recorder.close()
    if recorder.frame_count != seconds * fps:
        raise RuntimeError("Preview did not record the requested frame count")
    return recorder.camera_videos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, default=36)
    parser.add_argument("--preview-seconds", type=int, choices=range(0, 11), default=0)
    parser.add_argument("--motion", choices=("cup", "all"))
    parser.add_argument("--hard-catalog", type=Path)
    parser.add_argument("--mixed-starts", action="store_true")
    args = parser.parse_args()
    from core.common.official_launch import launch_official_app, prepare_cuda_launch

    args.output.mkdir(parents=True, exist_ok=False)
    split = "hard" if args.hard_catalog else "clean"
    mixed_starts = bool(args.hard_catalog or args.mixed_starts)
    result = {"task": "ICL036", "variant": f"{split}_serveware", "seed": args.seed, "instruction": INSTRUCTION}
    result["mixed_starts"] = mixed_starts
    env = app = None
    try:
        config, layout, evidence = layout_for_scene(args.repo, args.seed,
                                                   motion=bool(args.motion or mixed_starts), mixed_starts=mixed_starts)
        selection = prepare_cuda_launch(args.gpu, isolate_cuda=True)
        app = launch_official_app(
            args.repo, args.gpu, isolate_cuda=True, isaaclab_root=os.environ["ROBODOJO_ISAACLAB_ROOT"],
            extra_kit_args="--/validate/iommu/enabled=false --/validate/p2p/enabled=false",
        )
        use_native_utils(args.repo)
        env, native_config, visuals = build_scene(args.repo, args.seed, selection["cuda_gpu"], app, config, layout)
        save(args.output / "layout.json", layout)
        mark_regions(env.scene_manager.stage, evidence)
        result.update(objects=evidence, camera_stand=check_initial_state(env, evidence), camera=HEAD,
                      visuals=visuals, gpu=selection)
        if args.hard_catalog:
            from hard_scene import apply_and_qualify

            plan, quality = apply_and_qualify(env, args.output, args.seed, args.hard_catalog, evidence)
            result["hard_scene"] = plan
            result["hard_layout_quality"] = quality
            if not quality["acceptance"]["passed"]:
                raise RuntimeError(f"Hard layout failed: {quality['acceptance']['issues']}")
        snapshot(env, args.output / "head.png")
        if args.preview_seconds:
            result["preview_videos"] = record_scene(env, args.output, args.preview_seconds,
                                                    float(native_config.sim.dt))
        result["scene_passed"] = True
        print(f"ICL036_{split.upper()}_SCENE_VERIFIED", flush=True)
        if args.motion:
            from motion import run_motion

            targets = ("cup", "bowl", "plate") if args.motion == "all" else ("cup",)
            if args.motion == "all" and mixed_starts:
                targets = ("cup", "plate", "bowl")
            run_motion(env, native_config, args.repo, args.output, evidence, result, targets)
    except Exception as exc:
        result.setdefault("scene_passed", False)
        result.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        save(args.output / "result.json", result)
        if env is not None:
            env.close()
        if app is not None:
            app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
