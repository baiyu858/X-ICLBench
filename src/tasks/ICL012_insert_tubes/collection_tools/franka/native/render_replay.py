"""Re-render one stored ICL012 trajectory without re-planning or physics rollout."""
import hashlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path
from isaacsim.core.prims import XFormPrim

import numpy as np
import pyarrow.parquet as pq
import torch

TASK = Path(__file__).resolve().parent.parent
CASE = "clean/episode_072"
SOURCE = TASK / "reports/render_replay/clean_episode072/source"
EXPECTED = TASK / "inputs/franka" / CASE / "effective_scene.json"
STARTED = time.monotonic()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def columns(row, prefix, count):
    return np.asarray([row[f"{prefix}_{i}"] for i in range(count)], dtype=np.float32)


def main(g):
    result = json.loads((SOURCE / "result.json").read_text())
    source_scene = json.loads((SOURCE / "effective_scene.json").read_text())
    input_scene = json.loads(EXPECTED.read_text())
    assert result.get("status") == "completed" and result.get("accepted") is True
    assert result.get("source_episode") == CASE
    assert source_scene["source_layout_sha256"] == input_scene["source_layout_sha256"]
    assert source_scene["runtime_layout"] == input_scene["runtime_layout"]
    assert source_scene["hardware_authority"] == input_scene["hardware_authority"]

    trace_lines = (SOURCE / "task_trace.jsonl").read_text().splitlines()
    trace = [json.loads(line) for line in trace_lines]
    timeline = [json.loads(line) for line in (SOURCE / "video_frames.jsonl").read_text().splitlines()]
    joint_rows = pq.read_table(SOURCE / "joint.parquet").to_pylist()
    action_rows = pq.read_table(SOURCE / "action.parquet").to_pylist()
    n = int(result["frames"])
    assert n == len(trace) == len(timeline) == len(joint_rows) == len(action_rows)
    assert n == int(result["video_duration_s"] * 30) and n < 1200
    assert json.loads((SOURCE / "modalities.json").read_text())["frames"] == n
    for i, (t, f, j, a) in enumerate(zip(trace, timeline, joint_rows, action_rows)):
        assert t["frame_idx"] == f["frame_idx"] == j["frame_idx"] == a["frame_idx"] == i
        assert abs(t["timestamp"] - f["timestamp"]) < 1e-8
        assert abs(j["timestamp"] - f["timestamp"]) < 1e-8
        for side in ("left", "right"):
            assert np.allclose(t["measured_arm_joints_rad"][side], columns(j, f"{side}_arm_joint_states", 7), atol=2e-6)

    prior = g.get("c")
    assert prior is None or not getattr(prior, "capture", False), "Another ICL012 capture is active"
    from control import Control

    replay = Control(g)
    replay.repair_policy = {}

    # Keep the prior initialization audit intact while recording this replay's qualification.
    import guard
    original_atomic = guard.atomic
    qualification = TASK / "reports/render_replay/clean_episode072/initial_state_qualification.json"

    def isolated_atomic(path, data):
        path = Path(path)
        if path.name == "clean_episode_072.json" and path.parent.name == "initial_state_qualification":
            return original_atomic(qualification, data)
        return original_atomic(path, data)

    guard.atomic = isolated_atomic
    try:
        replay.reset(CASE)
    finally:
        guard.atomic = original_atomic
    assert replay.initial_state_qualification["passed"]

    name = "render_replay_clean_episode_072_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = TASK / "attempts" / name
    assert not out.exists()
    replay.begin(name)
    error = None
    arm_assets = {side: replay.rm.robot_key[replay.rm.robot_list.index(replay.robots[side])]
                  for side in ("left", "right")}
    hand_views = {
        side: XFormPrim(
            prim_paths_expr=[f"/World/envs/env_0/robot{index}/panda_hand"],
            name=f"icl012_replay_hand_{side}",
            reset_xform_properties=False,
        )
        for index, side in enumerate(("left", "right"))
    }
    max_render_hand_error = 0.0
    render_sync_checks = 0
    initial_bytes = sum(p.stat().st_size for p in SOURCE.iterdir() if p.is_file())
    for i, (trace_row, timeline_row, joint_row, action_row) in enumerate(zip(trace, timeline, joint_rows, action_rows)):
        if i % 30 == 0:
            replay.health()
            from guard import resources
            res = resources()
            if res["system"]["free_bytes"] < 4 * 2**30 or res["data"]["free_bytes"] < 5 * 2**30 or res["fs"]["free_inodes"] < 5000:
                raise RuntimeError("Render replay resource guard: " + str(res))

        target_map = {}
        gripper_map = {}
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
            target_map[side] = columns(action_row, f"{side}_joint_target", 7).tolist()
            gripper_map[side] = columns(action_row, f"{side}_joint_target", 9)[7:].tolist()

        for label, state in trace_row["tubes"].items():
            obj = replay.rigid[label]
            obj.set_world_pose(torch.as_tensor(state["tip"], dtype=torch.float32),
                               torch.as_tensor(state["quaternion_wxyz"], dtype=torch.float32))
            obj.set_linear_velocity(torch.zeros(3))
            obj.set_angular_velocity(torch.zeros(3))

        for asset in arm_assets.values():
            asset.write_data_to_sim()
        replay.env.sim.sim.forward()
        # Fabric only publishes articulation link transforms at a simulation
        # boundary. Hold each recorded joint target for one minimal step so
        # Hydra sees this pose before all five camera captures.
        replay.env.sim_step(render=True)
        for asset in arm_assets.values():
            asset.update(replay.env.dt)
        if i % 30 == 0 or i == n - 1:
            for side, asset in arm_assets.items():
                body = asset.body_names.index("panda_hand")
                physical = asset.root_physx_view.get_link_transforms()[0, body, :3].detach().cpu().numpy()
                rendered, _ = hand_views[side].get_world_poses(usd=not bool(replay.cfg.sim.use_fabric))
                if hasattr(rendered, "detach"):
                    rendered = rendered.detach().cpu().numpy()
                error = float(np.linalg.norm(np.asarray(rendered)[0] - physical))
                max_render_hand_error = max(max_render_hand_error, error)
                assert error < 0.003, {"frame": i, "arm": side, "render_hand_error_m": error}
            render_sync_checks += 1
        replay.modalities.set_context(
            frame=i,
            phase=timeline_row.get("phase", trace_row["phase"]),
            step=int(timeline_row["step"]),
            timestamp=float(timeline_row["timestamp"]),
            absolute_step=timeline_row.get("absolute_step"),
            targets=target_map,
            gripper_targets=gripper_map,
        )
        render = replay.env.render
        try:
            for index, recorder in enumerate(replay.rec.values()):
                if index:
                    replay.env.render = lambda: None
                recorder.capture(force=True)
        finally:
            replay.env.render = render
        replay.trace.write(trace_lines[i] + "\n")
        replay.frames += 1
        replay.step = int(timeline_row["step"])

    replay.report.update(
        status="replay_candidate",
        accepted=False,
        source_episode=CASE,
        source_nas="/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes_bak/clean/episode072",
        render_replay={
            "mode": "measured_joint_and_object_pose_playback",
            "physics_or_planning_reexecuted": False,
            "source_frames": n,
            "render_sync": {
                "simulation_boundary_steps_per_frame": 1,
                "fabric_enabled": bool(replay.cfg.sim.use_fabric),
                "hand_transform_checks": render_sync_checks,
                "max_physics_to_render_hand_error_m": max_render_hand_error,
            },
            "source_metadata_bytes_localized": initial_bytes,
            "source_joint_sha256": sha256(SOURCE / "joint.parquet"),
            "source_trace_sha256": sha256(SOURCE / "task_trace.jsonl"),
            "source_scene_sha256": sha256(SOURCE / "effective_scene.json"),
            "renderer_script_sha256": sha256(__file__),
        },
    )
    replay.finish()

    # Keep the source task result verbatim, and record render provenance separately.
    (out / "source_result.json").write_bytes((SOURCE / "result.json").read_bytes())
    final_result = dict(result)
    final_result["status"] = "replay_candidate"
    final_result["accepted"] = False
    final_result["render_replay"] = replay.report["render_replay"]
    final_result["render_replay"]["candidate_path"] = str(out)
    (out / "result.json").write_text(json.dumps(final_result, indent=2) + "\n")
    (out / "source_effective_scene.json").write_bytes((SOURCE / "effective_scene.json").read_bytes())

    rendered_joint = pq.read_table(out / "joint.parquet").to_pylist()
    max_joint_error = max(
        abs(rendered_joint[i][key] - joint_rows[i][key])
        for i in range(n)
        for key in joint_rows[i]
        if key.startswith(("left_arm_joint_states_", "right_arm_joint_states_", "left_ee_joint_states_", "right_ee_joint_states_"))
    )
    depth = pq.ParquetFile(out / "depth.parquet")
    assert depth.metadata.num_rows == n * 5
    joint_error_limit = 1e-3
    assert max_joint_error < joint_error_limit, max_joint_error
    videos = {}
    from icl061_modalities import VIDEO_FILES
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
        videos[camera] = stream

    audit = {
        "status": "candidate_rendered",
        "accepted": False,
        "source_episode": CASE,
        "frames": n,
        "duration_s": n / 30,
        "max_joint_state_error": max_joint_error,
        "joint_state_error_limit_rad": joint_error_limit,
        "max_physics_to_render_hand_error_m": max_render_hand_error,
        "render_sync_checks": render_sync_checks,
        "depth_rows": depth.metadata.num_rows,
        "videos": videos,
        "source_scene_sha256": sha256(SOURCE / "effective_scene.json"),
        "elapsed_s": time.monotonic() - STARTED,
        "human_visual_review": "pending",
    }
    (out / "render_replay_validation.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"output": str(out), **audit}, indent=2), flush=True)


main(globals())
