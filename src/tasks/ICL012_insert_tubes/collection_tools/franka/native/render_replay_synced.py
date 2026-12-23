"""Repair all five RGB/depth views from the original measured trajectory.

This is a render playback, not a new physical task execution. Joint/action,
object observations and their original task evidence remain byte-identical.
"""
import copy
import hashlib
import json
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import omni.physx
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

TASK = Path(__file__).resolve().parent.parent
SCRIPT = TASK / "code/render_replay_synced.py"
REQUEST = json.loads((TASK / "runtime/replay_request.json").read_text())
SOURCE = Path(REQUEST["source"])
CASE = REQUEST["case"]
STARTED = time.monotonic()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def columns(row, prefix, count):
    return np.asarray([row[f"{prefix}_{k}"] for k in range(count)], dtype=np.float32)


def matrix(stage, path):
    return np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())).T


def main(g):
    from control import Control
    from guard import atomic, resources
    from icl061_modalities import CAMERAS, VIDEO_FILES
    from shared_runtime.tiled_video_capture import RGBVideoRecorder
    from shared_runtime.lerobot_storage import encode_depth_uint16_mm
    from scene_adapter import apply_source_visuals

    result = json.loads((SOURCE / "result.json").read_text())
    scene = json.loads((SOURCE / "effective_scene.json").read_text())
    expected = json.loads((TASK / "inputs/franka" / CASE / "effective_scene.json").read_text())
    assert result["status"] == "completed" and result["accepted"] is True
    assert result["source_episode"] == CASE
    assert scene["source_layout_sha256"] == expected["source_layout_sha256"]
    assert scene["hardware_authority"] == expected["hardware_authority"]
    assert scene["runtime_layout"]["Table"] == scene["source_layout"]["Table"]
    old_receipt = json.loads((TASK / "reports/nas_uploads" / (
        CASE.replace("episode_", "episode").replace("/", "_") + ".json")).read_text())
    protected = ("joint.parquet", "action.parquet", "task_trace.jsonl", "video_frames.jsonl",
                 "effective_scene.json", "result.json", "ee_pose.parquet", "ee_delta.parquet")
    for filename in protected:
        assert sha256(SOURCE / filename) == old_receipt["manifest"][filename]["sha256"], filename

    trace = [json.loads(line) for line in (SOURCE / "task_trace.jsonl").read_text().splitlines()]
    timeline = [json.loads(line) for line in (SOURCE / "video_frames.jsonl").read_text().splitlines()]
    joints = pq.read_table(SOURCE / "joint.parquet").to_pylist()
    actions = pq.read_table(SOURCE / "action.parquet").to_pylist()
    ee_source = pq.read_table(SOURCE / "ee_pose.parquet").to_pylist()
    camera_source = pq.read_table(SOURCE / "camera_pose.parquet").to_pylist()
    camera_source = {(row["frame_idx"], row["cam_name"]): row for row in camera_source}
    n = result["frames"]
    assert 0 < n < 1200 and n == len(trace) == len(timeline) == len(joints) == len(actions) == len(ee_source)
    assert abs(n / 30 - result["video_duration_s"]) < 1e-7
    assert len(camera_source) == n * 5
    for i, (t, f, j, a) in enumerate(zip(trace, timeline, joints, actions)):
        assert t["frame_idx"] == f["frame_idx"] == j["frame_idx"] == a["frame_idx"] == i
        assert max(abs(t["timestamp"] - f["timestamp"]), abs(j["timestamp"] - f["timestamp"])) < 1e-8
        if "measured_arm_joints_rad" in t:
            for side in ("left", "right"):
                assert np.allclose(t["measured_arm_joints_rad"][side], columns(j, f"{side}_arm_joint_states", 7), atol=2e-6)

    transport = json.loads((TASK / "runtime/robot_render_transport.json").read_text())
    assert not g["cfg"].sim.use_fabric and not g["env"].sim.sim.is_fabric_enabled()
    assert transport["usd_pose_writes"] is True
    assert g.get("c") is None or not g["c"].capture
    admission = resources()
    assert admission["system"]["free_bytes"] >= 4 * 2**30, admission
    assert admission["data"]["free_bytes"] >= 5 * 2**30 + 512 * 2**20, admission
    assert admission["fs"]["free_inodes"] >= 5000, admission

    replay = Control(g)
    replay.effective = copy.deepcopy(scene)
    replay.layout = copy.deepcopy(scene["runtime_layout"])
    replay.source_case = CASE
    apply_source_visuals(replay, scene)
    slot = scene["runtime_layout"]["Geometry"]["test_tube_slot"][0]
    replay.geometry["slot"].set_world_pose(np.asarray(slot["default_pos"]), np.asarray(slot["default_ori"]))
    replay.slotp = np.asarray(slot["default_pos"])

    out = TASK / "attempts" / ("render_synced_" + CASE.replace("/", "_") + "_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    # The downloaded source contains metadata only, never old RGB/depth payloads.
    assert not list(SOURCE.glob("*.mp4")) and not (SOURCE / "depth.parquet").exists()
    shutil.copytree(SOURCE, out)
    replay.out = out
    (out / "source_result.json").write_bytes((SOURCE / "result.json").read_bytes())
    (out / "source_camera_pose.parquet").write_bytes((SOURCE / "camera_pose.parquet").read_bytes())
    code_dir = out / "extensions/render_repair"
    code_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT, code_dir / "render_replay_synced.py")
    from omegaconf import OmegaConf
    (code_dir / "native_render_config_used.yml").write_text(OmegaConf.to_yaml(replay.cfg))
    atomic(code_dir / "render_transport.json", transport)
    atomic(out / "result.json", {**result, "status": "rendering_repair", "accepted": False})
    recorders = {}
    visual_samples = {}
    writers_closed = False
    metrics = dict(max_joint_error_rad=0., max_render_hand_error_m=0., max_source_hand_error_m=0.,
                   max_camera_position_error_m=0., max_camera_rotation_error=0., max_tube_pose_error_m=0.)

    class Sink:
        def __init__(self):
            self.frame = None
            self.depths = {}
            self.callbacks = set()
            self.rows = []
            self.camera_rows = []
            self.writers = {}
            self.frames = 0

        def record_depth(self, name, depth):
            if self.frame is None:
                return {"warmup": True}
            assert name in CAMERAS and name not in self.depths
            encoded = encode_depth_uint16_mm(depth)
            assert encoded.shape == (480, 640) and encoded.any(), name
            self.depths[name] = encoded.tobytes()
            return {"frame": self.frame, "width": 640, "height": 480}

        def record_frame(self, native_index, depth_metadata=None):
            if self.frame is None:
                return
            assert native_index == self.frame + 1
            names = set(depth_metadata)
            assert len(names) == 1 and not names & self.callbacks and names <= set(self.depths)
            self.callbacks.update(names)

        def complete(self):
            assert self.callbacks == set(CAMERAS) == set(self.depths)
            i = self.frame
            for name in CAMERAS:
                self.rows.append(dict(frame_idx=i, cam_name=name, depth_data=self.depths[name],
                    depth_width=640, depth_height=480, depth_dtype="uint16_le", depth_nbytes=640 * 480 * 2,
                    depth_scale_m=.001, aligned_depth_to_color=True))
                m = matrix(replay.stage, camera_source[(i, name)].get("prim_path", camera_paths[name]))
                old_m = np.asarray(camera_source[(i, name)]["camera_to_world"]).reshape(4, 4)
                metrics["max_camera_position_error_m"] = max(metrics["max_camera_position_error_m"], float(np.linalg.norm(m[:3, 3] - old_m[:3, 3])))
                metrics["max_camera_rotation_error"] = max(metrics["max_camera_rotation_error"], float(np.max(np.abs(m[:3, :3] - old_m[:3, :3]))))
                assert metrics["max_camera_position_error_m"] < .001, metrics
                assert metrics["max_camera_rotation_error"] < .001, metrics
                self.camera_rows.append(dict(frame_idx=i, timestamp=timeline[i]["timestamp"], cam_name=name, camera_to_world=m.reshape(-1).tolist()))
            self.frames += 1
            self.frame = None
            self.depths.clear()
            self.callbacks.clear()
            if self.frames % 16 == 0:
                self.flush()

        def flush(self):
            for name, rows in (("depth", self.rows), ("camera_pose", self.camera_rows)):
                if rows:
                    table = pa.Table.from_pylist(rows)
                    if name not in self.writers:
                        self.writers[name] = pq.ParquetWriter(out / (name + ".parquet"), table.schema,
                                                            compression="zstd", compression_level=9)
                    self.writers[name].write_table(table)
                    rows.clear()

        def close(self):
            try:
                self.flush()
            finally:
                for writer in self.writers.values():
                    writer.close()
                self.writers.clear()

    sink = Sink()

    class Recorder(RGBVideoRecorder):
        def warmup(self, **kwargs):
            self.discard = True
            try:
                super().warmup(**kwargs)
            finally:
                self.discard = False
            assert self._writer is None and self.frame_count == 1

        def _append_primary_frame(self, frame):
            if not getattr(self, "discard", False):
                super()._append_primary_frame(frame)

    camera_paths = {name: camera.prim_path for name, camera in zip(
        replay.env.camera_manager.camera_names[0], replay.env.camera_manager.cameras[0])}
    assets = {side: replay.rm.robot_key[replay.rm.robot_list.index(robot)] for side, robot in replay.robots.items()}
    error = None
    try:
        for name, filename in VIDEO_FILES.items():
            recorder = Recorder(replay.env, out / filename, camera_name=name, fps=30, every_steps=1, episode_writer=sink)
            recorders[name] = recorder
            recorder.warmup(render_frames=10 if len(recorders) == 1 else 1)
        origin_step = int(replay.env.sim.sim.current_time_step_index)
        render_started = time.monotonic()
        for i, (t, f, j) in enumerate(zip(trace, timeline, joints)):
            if i % 30 == 0:
                replay.health()
                live = resources()
                assert live["system"]["free_bytes"] >= 4 * 2**30 and live["data"]["free_bytes"] >= 5 * 2**30 and live["fs"]["free_inodes"] >= 5000, live
            for side, asset in assets.items():
                robot = replay.robots[side]
                positions = asset.data.joint_pos.clone()
                velocities = torch.zeros_like(positions)
                arm = columns(j, f"{side}_arm_joint_states", 7)
                positions[0, robot.arm_joint_indices] = torch.as_tensor(arm, device=positions.device)
                positions[0, robot.gripper_joint_indices] = torch.as_tensor(columns(j, f"{side}_ee_joint_states", 2), device=positions.device)
                asset.write_joint_state_to_sim(positions, velocities)
                actual = asset.root_physx_view.get_dof_positions()[0, robot.arm_joint_indices].detach().cpu().numpy()
                metrics["max_joint_error_rad"] = max(metrics["max_joint_error_rad"], float(np.max(np.abs(actual - arm))))
            for label, state in t["tubes"].items():
                obj = replay.rigid[label]
                obj.set_world_pose(torch.as_tensor(state["tip"], dtype=torch.float32), torch.as_tensor(state["quaternion_wxyz"], dtype=torch.float32))
                obj.set_linear_velocity(torch.zeros(3))
                obj.set_angular_velocity(torch.zeros(3))
            # Publish exactly the recorded pose; never step physics during playback.
            replay.env.sim.sim.physics_sim_view.update_articulations_kinematic()
            omni.physx.get_physx_interface().update_transformations(False, True, False)
            for index, (side, asset) in enumerate(assets.items()):
                body = asset.body_names.index("panda_hand")
                physical = asset.root_physx_view.get_link_transforms()[0, body, :3].detach().cpu().numpy()
                rendered = matrix(replay.stage, f"/World/envs/env_0/robot{index}/panda_hand")[:3, 3]
                metrics["max_render_hand_error_m"] = max(metrics["max_render_hand_error_m"], float(np.linalg.norm(rendered - physical)))
                ee = columns(ee_source[i], f"{side}_arm_joint_state_ee_pose_absolute", 7).astype(float)
                rotation = Rotation.from_quat(ee[[4, 5, 6, 3]]).as_matrix()
                source_hand = ee[:3] - rotation @ np.asarray([0., 0., replay.common["robot"]["tcp_offset_m"]])
                metrics["max_source_hand_error_m"] = max(metrics["max_source_hand_error_m"], float(np.linalg.norm(rendered - source_hand)))
            assert metrics["max_joint_error_rad"] < 1e-5 and metrics["max_render_hand_error_m"] < .001 and metrics["max_source_hand_error_m"] < .001, metrics
            for label, state in t["tubes"].items():
                p, _ = replay.rigid[label].get_world_pose()
                metrics["max_tube_pose_error_m"] = max(metrics["max_tube_pose_error_m"], float(np.linalg.norm(np.asarray(p) - state["tip"])))
            assert metrics["max_tube_pose_error_m"] < .001, metrics
            if i == 0:
                replay.record_actual_scene()
            sink.frame = i
            render = replay.env.render
            try:
                for index, recorder in enumerate(recorders.values()):
                    if index:
                        replay.env.render = lambda: None
                    recorder.capture(force=True)
            finally:
                replay.env.render = render
            sink.complete()
            if i in (0, n // 3, 2 * n // 3, n - 1):
                visual_samples[i] = {name: Image.fromarray(recorder._previous_frame).resize((320, 240))
                                     for name, recorder in recorders.items()}
            assert int(replay.env.sim.sim.current_time_step_index) == origin_step
            if i % 30 == 0 or i == n - 1:
                checkpoint = dict(time=time.time(), phase="render_synced", frame=i + 1, total_frames=n,
                    source_episode=CASE, output=str(out), pid=os.getpid(), elapsed_s=time.monotonic() - STARTED,
                    render_elapsed_s=time.monotonic() - render_started, metrics=metrics, resources=resources())
                atomic(TASK / "runtime/heartbeat.json", checkpoint)
                atomic(out / "render_checkpoint.json", checkpoint)
                print("RENDER_PROGRESS", i + 1, n, round(checkpoint["render_elapsed_s"], 2), flush=True)
        assert sink.frames == n and all(recorder.frame_count == n + 1 for recorder in recorders.values())
        video_health = {name: dict(frames=recorder.frame_count - 1, changed_frames=recorder.changed_frame_count,
                                  identical_frames=recorder.identical_frame_count)
                        for name, recorder in recorders.items()}
        assert all(row["changed_frames"] > 1 for row in video_health.values()), video_health
        for recorder in recorders.values():
            recorder.close()
        sink.close()
        writers_closed = True
        contact = Image.new("RGB", (len(visual_samples) * 320, 5 * 265), (25, 25, 25))
        draw = ImageDraw.Draw(contact)
        for col, (frame, views) in enumerate(visual_samples.items()):
            for row, name in enumerate(CAMERAS):
                contact.paste(views[name], (col * 320, row * 265 + 25))
                draw.text((col * 320 + 5, row * 265 + 5), f"{name} | frame {frame}", fill="white")
        contact.save(out / "render_contact_sheet.jpg")
        assert pq.ParquetFile(out / "depth.parquet").metadata.num_rows == n * 5
        assert pq.ParquetFile(out / "camera_pose.parquet").metadata.num_rows == n * 5
        for filename in protected:
            if filename != "result.json":
                assert sha256(SOURCE / filename) == sha256(out / filename), filename
        audit = dict(status="rendered_pending_independent_validation", accepted=False, source_episode=CASE,
            source_nas=REQUEST["source_nas"], frames=n, duration_s=n / 30, mode="recorded_joint_and_object_pose_render_playback",
            original_physics_and_planning_reused=True, physics_steps_during_render_playback=0,
            synchronized_replaced_modalities=["five_RGB_videos", "five_depth_streams", "camera_pose"],
            source_manifest={name: {"sha256": sha256(SOURCE / name), "size": (SOURCE / name).stat().st_size} for name in protected},
            original_camera_pose_sha256=sha256(SOURCE / "camera_pose.parquet"), render_transport=transport,
            metrics=metrics, video_health=video_health, sampled_visual_frames=list(visual_samples),
            renderer_script_sha256=sha256(code_dir / "render_replay_synced.py"), elapsed_s=time.monotonic() - STARTED,
            render_loop_s=time.monotonic() - render_started, resident_pid=os.getpid(), admission=admission)
        atomic(out / "render_replay_validation.json", audit)
        atomic(out / "result.json", {**result, "status": "repair_candidate", "accepted": False, "render_repair": audit})
        atomic(TASK / "runtime/last_rendered_repair.json", dict(output=str(out), source_episode=CASE, frames=n, elapsed_s=audit["elapsed_s"]))
        print("RENDER_COMPLETE", json.dumps({"output": str(out), "frames": n, "metrics": metrics, "elapsed_s": audit["elapsed_s"]}), flush=True)
    except BaseException as exc:
        error = dict(error=repr(exc), traceback=traceback.format_exc(), frame=sink.frames, metrics=metrics,
                     elapsed_s=time.monotonic() - STARTED, source_episode=CASE)
        atomic(out / "render_replay_failure.json", error)
        atomic(out / "result.json", {**result, "status": "render_repair_failed", "accepted": False, "render_repair_failure": error})
        raise
    finally:
        if not writers_closed:
            close_errors = []
            for writer in [*recorders.values(), sink]:
                try:
                    writer.close()
                except Exception as exc:
                    close_errors.append(repr(exc))
            if close_errors:
                atomic(out / "render_close_errors.json", close_errors)


main(globals())
