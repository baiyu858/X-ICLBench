"""Replay a stored ICL012 trajectory into RGB videos only."""
import hashlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from isaacsim.core.prims import XFormPrim

TASK = Path(__file__).resolve().parent.parent
REQUEST = json.loads((TASK / "runtime/replay_request.json").read_text())
CASE = REQUEST["case"]
SOURCE = Path(REQUEST["source"])
EXPECTED = TASK / "inputs/franka" / CASE / "effective_scene.json"
STARTED = time.monotonic()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def columns(row, prefix, count):
    return np.asarray([row[f"{prefix}_{i}"] for i in range(count)], dtype=np.float32)


def main(g):
    recorded_result = json.loads((SOURCE / "result.json").read_text())
    result_path = SOURCE / "source_result.json"
    result = json.loads((result_path if result_path.is_file() else SOURCE / "result.json").read_text())
    scene_path = SOURCE / "source_effective_scene.json"
    source_scene = json.loads((scene_path if scene_path.is_file() else SOURCE / "effective_scene.json").read_text())
    input_scene = json.loads(EXPECTED.read_text())
    assert result.get("status") == "completed" and result.get("accepted") is True
    assert result.get("source_episode") == CASE
    assert source_scene["source_layout_sha256"] == input_scene["source_layout_sha256"]
    assert source_scene["runtime_layout"] == input_scene["runtime_layout"]
    assert source_scene["hardware_authority"] == input_scene["hardware_authority"]
    replay_source = recorded_result.get("render_replay", {})
    if replay_source:
        assert replay_source["source_frames"] == result["frames"]
        assert replay_source["source_joint_sha256"] == sha256(SOURCE / "joint.parquet")
        assert replay_source["source_trace_sha256"] == sha256(SOURCE / "task_trace.jsonl")
        assert replay_source["source_scene_sha256"] == sha256(scene_path if scene_path.is_file() else SOURCE / "effective_scene.json")

    trace_lines = (SOURCE / "task_trace.jsonl").read_text().splitlines()
    trace = [json.loads(line) for line in trace_lines]
    timeline = [json.loads(line) for line in (SOURCE / "video_frames.jsonl").read_text().splitlines()]
    joint_rows = pq.read_table(SOURCE / "joint.parquet").to_pylist()
    action_rows = pq.read_table(SOURCE / "action.parquet").to_pylist()
    n = int(result["frames"])
    assert n == len(trace) == len(timeline) == len(joint_rows) == len(action_rows)
    assert n == int(result["video_duration_s"] * 30) and n < 1200
    assert json.loads((SOURCE / "modalities.json").read_text())["frames"] == n
    for i, (trace_row, timeline_row, joint_row, action_row) in enumerate(
            zip(trace, timeline, joint_rows, action_rows)):
        assert trace_row["frame_idx"] == timeline_row["frame_idx"] == joint_row["frame_idx"] == action_row["frame_idx"] == i
        assert abs(trace_row["timestamp"] - timeline_row["timestamp"]) < 1e-8
        assert abs(joint_row["timestamp"] - timeline_row["timestamp"]) < 1e-8
        for side in ("left", "right"):
            assert np.allclose(trace_row["measured_arm_joints_rad"][side],
                               columns(joint_row, f"{side}_arm_joint_states", 7), atol=2e-6)

    prior = g.get("c")
    assert prior is None or not getattr(prior, "capture", False), "Another ICL012 capture is active"
    from control import Control
    replay = Control(g)
    replay.repair_policy = {}

    import guard
    original_atomic = guard.atomic
    case_name = CASE.replace("/", "_")
    qualification = TASK / "reports/render_replay" / case_name / "initial_state_qualification.json"
    qualification.parent.mkdir(parents=True, exist_ok=True)

    def isolated_atomic(path, data):
        path = Path(path)
        if path.name == case_name + ".json" and path.parent.name == "initial_state_qualification":
            return original_atomic(qualification, data)
        return original_atomic(path, data)

    guard.atomic = isolated_atomic
    try:
        replay.reset(CASE)
    finally:
        guard.atomic = original_atomic
    assert replay.initial_state_qualification["passed"]

    from guard import resources
    admission = resources()
    if (admission["system"]["free_bytes"] < 4 * 2**30
            or admission["data"]["free_bytes"] < 5 * 2**30 + 512 * 2**20
            or admission["fs"]["free_inodes"] < 5000):
        raise RuntimeError("Render replay resource admission before output creation: " + str(admission))

    from icl061_modalities import VIDEO_FILES
    from shared_runtime.tiled_video_capture import RGBVideoRecorder

    name = "render_video_only_" + CASE.replace("/", "_") + "_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = TASK / "attempts" / name
    out.mkdir(exist_ok=False)

    class ReplayRecorder(RGBVideoRecorder):
        def warmup(self, **kwargs):
            self.discard = True
            try:
                super().warmup(**kwargs)
            finally:
                self.discard = False
            assert self._writer is None and self._frame_count == 1

        def _append_primary_frame(self, frame):
            if not getattr(self, "discard", False):
                super()._append_primary_frame(frame)

    recorders = {}
    writers_closed = False
    error = None
    max_render_hand_error = 0.0
    max_joint_error = 0.0
    render_sync_checks = 0
    arm_assets = {side: replay.rm.robot_key[replay.rm.robot_list.index(replay.robots[side])]
                  for side in ("left", "right")}
    hand_views = {
        side: XFormPrim(prim_paths_expr=[f"/World/envs/env_0/robot{index}/panda_hand"],
                        name=f"icl012_replay_hand_{side}", reset_xform_properties=False)
        for index, side in enumerate(("left", "right"))
    }
    robot_mesh_counts = {}
    for index, side in enumerate(("left", "right")):
        root = replay.stage.GetPrimAtPath(f"/World/envs/env_0/robot{index}")
        robot_mesh_counts[side] = sum(1 for prim in __import__("pxr.Usd", fromlist=["Usd"]).PrimRange(root)
                                      if prim.GetTypeName() in ("Mesh", "Capsule", "Cylinder", "Sphere", "Cube"))
    assert all(count > 0 for count in robot_mesh_counts.values()), robot_mesh_counts

    try:
        for camera, filename in VIDEO_FILES.items():
            recorder = ReplayRecorder(replay.env, out / filename, camera_name=camera,
                                      fps=30, every_steps=1, episode_writer=None)
            recorders[camera] = recorder
            recorder.warmup(render_frames=10 if len(recorders) == 1 else 1)

        for i, (trace_row, timeline_row, joint_row, action_row) in enumerate(
                zip(trace, timeline, joint_rows, action_rows)):
            if i % 30 == 0:
                replay.health()
                live_resources = resources()
                if (live_resources["system"]["free_bytes"] < 4 * 2**30
                        or live_resources["data"]["free_bytes"] < 5 * 2**30
                        or live_resources["fs"]["free_inodes"] < 5000):
                    raise RuntimeError("Render replay runtime guard: " + str(live_resources))

            for side in ("left", "right"):
                robot = replay.robots[side]
                asset = arm_assets[side]
                positions = asset.data.joint_pos.clone()
                velocities = torch.zeros_like(positions)
                positions[0, robot.arm_joint_indices] = torch.as_tensor(
                    columns(joint_row, f"{side}_arm_joint_states", 7), device=positions.device)
                positions[0, robot.gripper_joint_indices] = torch.as_tensor(
                    columns(joint_row, f"{side}_ee_joint_states", 2), device=positions.device)
                asset.write_joint_state_to_sim(positions, velocities)
                asset.set_joint_position_target(positions)
                asset.set_joint_velocity_target(velocities)
                measured = asset.data.joint_pos[0, robot.arm_joint_indices].detach().cpu().numpy()
                expected = columns(joint_row, f"{side}_arm_joint_states", 7)
                max_joint_error = max(max_joint_error, float(np.max(np.abs(measured - expected))))

            for label, state in trace_row["tubes"].items():
                obj = replay.rigid[label]
                obj.set_world_pose(torch.as_tensor(state["tip"], dtype=torch.float32),
                                   torch.as_tensor(state["quaternion_wxyz"], dtype=torch.float32))
                obj.set_linear_velocity(torch.zeros(3))
                obj.set_angular_velocity(torch.zeros(3))

            for asset in arm_assets.values():
                asset.write_data_to_sim()
            replay.env.sim.sim.forward()
            replay.env.sim_step(render=True)
            for asset in arm_assets.values():
                asset.update(replay.env.dt)

            if i % 30 == 0 or i == n - 1:
                for side, asset in arm_assets.items():
                    body = asset.body_names.index("panda_hand")
                    physical = asset.root_physx_view.get_link_transforms()[0, body, :3].detach().cpu().numpy()
                    rendered, _ = hand_views[side].get_world_poses(usd=True)
                    if hasattr(rendered, "detach"):
                        rendered = rendered.detach().cpu().numpy()
                    transform_error = float(np.linalg.norm(np.asarray(rendered)[0] - physical))
                    max_render_hand_error = max(max_render_hand_error, transform_error)
                    assert transform_error < 0.003, {"frame": i, "arm": side, "error_m": transform_error}
                render_sync_checks += 1

            for recorder in recorders.values():
                recorder.capture(force=True)

            if i % 30 == 0 or i == n - 1:
                from guard import atomic
                checkpoint = dict(time=time.time(), pid=os.getpid(), phase="render_replay",
                                  source_episode=CASE, output=str(out), frame=i + 1, total_frames=n,
                                  elapsed_s=time.monotonic() - STARTED,
                                  max_joint_state_error_rad=max_joint_error,
                                  max_physics_to_render_hand_error_m=max_render_hand_error,
                                  render_sync_checks=render_sync_checks)
                atomic(TASK / "runtime/heartbeat.json", checkpoint)
                atomic(out / "render_checkpoint.json", checkpoint)

        assert max_joint_error < 1e-3, max_joint_error
        assert all(recorder.frame_count == n + 1 for recorder in recorders.values())
        for recorder in recorders.values():
            recorder.close()
        writers_closed = True
        videos = {}
        for camera, filename in VIDEO_FILES.items():
            path = out / filename
            stream = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate,duration,codec_name",
                "-of", "json", str(path)], text=True))["streams"][0]
            assert stream["width"] == 640 and stream["height"] == 480
            assert stream["r_frame_rate"] == "30/1" and int(stream["nb_read_frames"]) == n
            assert stream["codec_name"] == "h264" and float(stream["duration"]) < 40
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            videos[camera] = {**stream, "sha256": sha256(path), "bytes": path.stat().st_size}

        audit = {
            "status": "candidate_rendered",
            "accepted": False,
            "source_episode": CASE,
            "source_nas": REQUEST.get("source_nas"),
            "frames": n,
            "duration_s": n / 30,
            "mode": "measured_joint_and_object_pose_playback",
            "physics_or_planning_reexecuted": False,
            "source_joint_sha256": sha256(SOURCE / "joint.parquet"),
            "source_action_sha256": sha256(SOURCE / "action.parquet"),
            "source_trace_sha256": sha256(SOURCE / "task_trace.jsonl"),
            "source_timeline_sha256": sha256(SOURCE / "video_frames.jsonl"),
            "source_scene_sha256": sha256(SOURCE / "effective_scene.json"),
            "input_scene_sha256": sha256(EXPECTED),
            "renderer_script_sha256": sha256(__file__),
            "render_transport": json.loads((TASK / "runtime/robot_render_transport.json").read_text()),
            "robot_visual_mesh_counts": robot_mesh_counts,
            "render_sync_checks": render_sync_checks,
            "max_physics_to_render_hand_error_m": max_render_hand_error,
            "max_joint_state_error_rad": max_joint_error,
            "videos": videos,
            "human_visual_review": "pending",
            "elapsed_s": time.monotonic() - STARTED,
        }
        (out / "render_replay_validation.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps({"output": str(out), **audit}, indent=2), flush=True)
    except BaseException as exc:
        error = {"error": repr(exc), "traceback": traceback.format_exc()}
        (out / "render_replay_failure.json").write_text(json.dumps(error, indent=2) + "\n")
        raise
    finally:
        close_errors = []
        for recorder in (() if writers_closed else recorders.values()):
            try:
                recorder.close()
            except Exception as exc:
                close_errors.append(repr(exc))
        if close_errors:
            (out / "render_replay_close_errors.json").write_text(json.dumps(close_errors, indent=2) + "\n")
            if error is None:
                raise RuntimeError("Replay video writer close failed: " + str(close_errors))


main(globals())
