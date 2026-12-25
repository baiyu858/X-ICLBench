"""Re-render measured PhysX states at their original frame timestamps, one camera at a time."""
import argparse
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from scene import ASSETS, REPO, ROOT


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_timeline(source, result):
    with (source / "video_frames.jsonl").open() as stream:
        frames = [{k: r[k] for k in ("frame", "step", "time_s")}
                  for r in map(json.loads, stream)]
    dt = float(result["physics_dt_s"])
    steps = [r["step"] for r in frames]
    if (len(frames) != result["video_frames"] or steps[0] != 0
            or any(x >= y for x,y in zip(steps, steps[1:]))):
        raise ValueError("Source video clock is incomplete")
    indexed = set(steps)
    recorded = {}
    with (source / "trajectory.jsonl").open() as stream:
        for i, r in enumerate(map(json.loads, stream)):
            if r["step"] != i or abs(r["time_s"] - i * dt) > 1e-9:
                raise ValueError(f"Invalid source physics clock at {i}")
            if i in indexed:
                recorded[i] = r
    if i != result["steps_completed"] or set(recorded) != indexed:
        raise ValueError("Source dynamics and video timestamps disagree")
    for i,r in enumerate(frames):
        if r["frame"] != i or abs(r["time_s"] - recorded[r["step"]]["time_s"]) > 1e-9:
            raise ValueError(f"Source frame {i} has no time-matched physics state")
    return frames, recorded


def write_pose(env, objects, row):
    import torch
    for robot, arm in zip(env.robot_manager.robot_key, ("left", "right"), strict=True):
        sample = next(r for r in row["robots"] if r["arm"] == arm)
        order = [sample["joint_names"].index(j) for j in robot.joint_names]
        def values(key):
            return robot.data.joint_pos.new_tensor([[sample[key][i] for i in order]])
        robot.write_joint_state_to_sim(values("positions"), values("velocities"))
    for name, obj in objects.items():
        state = row["objects"][name]
        obj.set_world_pose(position=np.asarray(state["position_m"], dtype="float32"),
                           orientation=np.asarray(state["quaternion_wxyz"], dtype="float32"))
        obj.set_linear_velocity(torch.as_tensor(state["linear_velocity_m_s"], dtype=torch.float32))
        obj.set_angular_velocity(torch.as_tensor(state["angular_velocity_rad_s"], dtype=torch.float32))
    env.sim.sim.forward()


@contextmanager
def camera_stream(env, name):
    from shared_runtime import camera_profile
    from shared_runtime.tiled_video_capture import RGBVideoRecorder
    from shared_runtime.native_x5 import numpy_value
    manager = env.capture_manager
    natives = list(env.camera_manager.camera_names[0])
    for product in manager.tiled_render_products:
        product.hydra_texture.set_updates_enabled(False)
    if name in natives:
        idx = natives.index(name)
        product = manager.tiled_render_products[idx]
        product.hydra_texture.set_updates_enabled(True)
        def read():
            item = manager.step(env_ids=[0], cam_ids=[idx])[0]
            return tuple(numpy_value(item[k][0]["data"]) for k in ("rgb", "distance_to_image_plane"))
        try:
            yield read, str(manager.camera_prim_paths[0][idx])
        finally:
            product.hydra_texture.set_updates_enabled(False)
    else:
        spec = camera_profile.THIRD_PERSON_CAMERAS[name]
        front = RGBVideoRecorder.__new__(RGBVideoRecorder)
        front._task_env, front._third_person = env, {}
        with patch.object(camera_profile, "THIRD_PERSON_CAMERAS", {name: spec}):
            front._setup_third_person_cameras()
        record = front._third_person[name]
        try:
            yield lambda: (record["rgb"].get_data(),record["depth"].get_data()), "/World/" + name
        finally:
            front._cleanup_third_person()


def capture_streams(env, objects, frames, states, work):
    import imageio.v2 as imageio
    from shared_runtime.lerobot_storage import DepthParquetWriter
    from shared_runtime.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES
    from shared_runtime.tiled_video_capture import _ensure_rtx_data_window_defaults
    _ensure_rtx_data_window_defaults()
    cameras = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
    cameras["cam_head"] = "video.mp4"
    depth = DepthParquetWriter(work / "depth.parquet", buffer_frames_per_camera=16, compression_level=9)
    index = [dict(r, depth={}) for r in frames]
    videos, paths = {}, {}
    try:
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist", "cam_left_front", "cam_right_front"):
            with camera_stream(env, name) as (read, path):
                paths[name] = path
                write_pose(env, objects, states[0])
                for _ in range(8):
                    env.render()
                with imageio.get_writer(work / cameras[name], fps=30, codec="libx264", macro_block_size=1,
                        output_params=["-preset","ultrafast","-tune","zerolatency"]) as writer:
                    for i, frame in enumerate(frames):
                        write_pose(env, objects, states[frame["step"]])
                        env.render()
                        rgb, z = read()
                        rgb = np.asarray(rgb)[...,:3]
                        z = np.asarray(z).squeeze()
                        if rgb.shape != (480,640,3) or z.shape != (480,640) or rgb.dtype != np.uint8:
                            raise ValueError(f"Unexpected {name} data at {i}: {rgb.shape} {rgb.dtype} {z.shape}")
                        writer.append_data(np.ascontiguousarray(rgb))
                        index[i]["depth"][name] = depth.record(name, z)
                        if i % 100 == 0:
                            print(f"{name} {i+1}/{len(frames)} from physics step {frame['step']}", flush=True)
                videos[name] = {"file":cameras[name],"frames":len(frames)}
    finally:
        depth.close()
    with (work/"video_frames.jsonl").open("w") as stream:
        for row in index:
            stream.write(json.dumps(row) + "\n")
    return videos, paths


def run(args):
    source, out = args.source.resolve(), args.output.resolve()
    output_root = ROOT / ("hard_collection_revised_20261215/episodes" if args.hard else "reports")
    if not source.is_relative_to(ROOT) or not out.is_relative_to(output_root) or out.exists():
        raise ValueError(f"Use a new output under {output_root}")
    result = read_json(source/"episode.json")
    session = result["human_reference"]["session_id"]
    if not result.get("success") or not result.get("clean_collection"):
        raise ValueError("Source is missing measured clean task success")
    if args.hard:
        from hard_profile import BATCH_SEED
        clean_episode = ROOT / "clean_collection/episodes" / session
        if source != clean_episode:
            raise ValueError("Hard capture requires a verified ICL016 layout")
        from install_replay import checked
        checked(source, session)
        result["hard_seed"] = BATCH_SEED + int(session[-3:])
        result["hard_collection"] = {"layout_source": str(source.relative_to(ROOT)),
                                     "visual_only_distractors": True}
        del result["clean_collection"]
    frames, states = read_timeline(source,result)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.recover:
        work = args.recover.resolve()
        if work.parent != out.parent or not work.name.startswith(f".{out.name}.writing_"):
            raise ValueError("Recovery directory must be an unpublished sibling for this session")
    else:
        work = out.with_name(f".{out.name}.writing_{os.getpid()}")
        work.mkdir()
    os.environ["ROBODOJO_ASSET_ROOT"] = str(ASSETS)
    from shared_runtime.gpu_identity import resolve_gpu_selection
    from shared_runtime.official_launch import launch_official_app
    selection = resolve_gpu_selection(args.gpu, graphics_order="kit_pci")
    app = launch_official_app(REPO, args.gpu, gpu_selection=selection, isolate_cuda=True,
                              isaaclab_root=REPO/"third_party/IsaacLab")
    env = None
    try:
        from shared_runtime.official_environment import load_official_config
        from shared_runtime.official_scene import create_official_scene
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        from task.RoboDojo.tasks.put_bottles_into_dustbin import put_bottles_into_dustbin
        from gripper_visual import inspect_native_grippers, configure_camera_render
        name = "put_bottles_into_dustbin"
        gpu, seed = selection["cuda_gpu"], result["seed"]
        cfg = load_official_config(REPO, name, gpu, seed, capture_depth=True)
        configure_render_sync(cfg)
        env, _, visuals = create_official_scene(REPO, name, gpu, seed, app, result["layout"],
                                    native_config=cfg, task_factory=put_bottles_into_dustbin, capture_depth=True)
        visuals["render_sync"] = render_sync_diagnostics(env)
        visuals["gripper_housing"] = inspect_native_grippers(env.scene_manager.stage)
        visuals["pathtracing"] = configure_camera_render()
        objects = {o.instance_config["label"]:o for o in
                   env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values()}
        if args.hard:
            from hard_profile import apply_profile
            if args.recover:
                result["hard_scene"] = read_json(work/"hard_scene.json")
            else:
                write_pose(env, objects, states[0])
                apply_profile(env, work, result, states)
                result["hard_scene"] = read_json(work/"hard_scene.json")
            visuals["color_rgb"] = result["hard_scene"]["applied_table"]["base_color_rgb"]
        acquisition = {"source_trajectory_sha256":sha256(source/"trajectory.jsonl"),
                       "source_clock_sha256":sha256(source/"video_frames.jsonl"),
                       "appearance":visuals["gripper_housing"], "renderer":visuals["pathtracing"]}
        if args.hard:
            acquisition["hard_scene_sha256"] = sha256(work/"hard_scene.json")
        marker = work/"render_acquisition.json"
        if args.recover:
            saved = read_json(marker) if marker.is_file() else {}
            if saved != acquisition:
                raise ValueError("Recovery requires the same acquisition-time robot, renderer, and physics clock")
            from shared_runtime.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES
            camera_files = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES, "cam_head":"video.mp4"}
            videos = {name:{"file":f,"frames":len(frames)} for name,f in camera_files.items()}
            paths = dict(zip(env.camera_manager.camera_names[0], env.capture_manager.camera_prim_paths[0]))
            paths.update({name:"/World/" + name for name in THIRD_PERSON_CAMERA_FILES})
            with (work/"video_frames.jsonl").open() as index:
                clock = [{k:r[k] for k in ("frame","step","time_s")} for r in map(json.loads,index)]
            if clock != frames:
                raise ValueError("Interrupted recording does not match source camera clock")
        else:
            write_json(marker, acquisition)
            env.sim_step(render=True)
            videos, paths = capture_streams(env, objects, frames, states, work)
        finish(source,out,work,result,session,frames,videos,paths,visuals,selection)
    except Exception:
        failure = traceback.format_exc()
        (work / "failure.txt").write_text(failure)
        print(failure, flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        app.close(wait_for_replicator=False)


def finish(source,out,work,result,session,frames,videos,paths,visuals,selection):
    from shared_runtime.five_camera_dataset import export_trajectories
    from audit_clean import audit
    for f in ("trajectory.jsonl","grasp_pilot.json","grasp_progress.json","turn_progress.json",
              "curobo_nominal_paths.jsonl","curobo_scene_snapshots.jsonl","curobo_planner_calls.jsonl"):
        if (source/f).is_file():
            shutil.copyfile(source/f,work/f)
    signature = sha256(work/"trajectory.jsonl")
    if signature != sha256(source/"trajectory.jsonl"):
        raise ValueError("Source physics trace hash mismatch")
    result.update(camera_videos=videos,visuals=visuals,gpu_selection=selection,
                  asset_manifest=read_json(ASSETS/"manifest.json"),
                  trajectory_export=export_trajectories(work),
                  recorded_state_replay=dict(source=str(source.relative_to(ROOT)),
                    physics_trajectory_sha256=signature, frame_index_sha256=sha256(source/"video_frames.jsonl"),
                    method="Render each measured physics state independently at its source camera timestamp",
                    selected_frame_steps=len(frames), physics_step_count=result["steps_completed"],
                    cameras=paths, camera_acquisition="sequential native render products",
                    fps=30, depth_buffer_frames_per_camera=16))
    # Audit needs the installed physics sample count to check the current files.
    result["dataset_validation"] = {"physics_samples": result["steps_completed"] + 1}
    write_json(work/"episode.json",result)
    report = audit(work,session)
    if "hard_collection" in result:
        from hard_profile import (audit_full_arm_clearance, lateral_coverage,
                                  validate_scene)
        report["hard_scene_validation"] = validate_scene(work, read_json(work/"episode.json"))
        plan = result["hard_scene"]
        rectangles = np.asarray([row["normalized_image_bounds"]
                                 for row in plan["head_view_validation"]["distractors"]])
        sides = lateral_coverage(rectangles)
        if min(sides) < 2 or plan.get("lateral_table_counts", sides) != sides:
            raise ValueError(f"Hard scene lacks balanced distractor coverage: {sides}")
        report["hard_scene_validation"]["lateral_table_counts"] = sides
        report["hard_scene_validation"]["full_trace_arm_clearance_m"] = audit_full_arm_clearance(
            work, plan["distractors"], plan["placement"]["tabletop_z"])
    result["dataset_validation"] = {key: report[key] for key in (
        "passed", "camera_count", "camera_names", "video_frames", "trajectory_rows",
        "depth_rows", "depth_total_rows", "depth_scale_m", "physics_samples")}
    result["render_validation"] = report["render_validation"]
    write_json(work/"episode.json",result)
    write_json(work/"replay_audit.json",report)
    work.rename(out)
    print(f"Audited native replay: {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--hard", action="store_true", help="Apply shared Hard scene to the measured ICL016 layout")
    parser.add_argument("--recover", type=Path, help="Validate a complete unpublished render after Kit shutdown")
    run(parser.parse_args())
