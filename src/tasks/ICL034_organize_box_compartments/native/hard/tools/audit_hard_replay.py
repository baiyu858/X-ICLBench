"""Verify that Hard replay commands and auxiliary streams match the capture timeline."""
from collections import Counter
import hashlib
import json
import sys

import numpy as np
import pyarrow.parquet as pq

from collect_hard import OUTPUT, ROOT, read, write

CAMERAS = {"cam_head", "cam_left_front", "cam_right_front", "cam_left_wrist", "cam_right_wrist"}


def audit_replay(episode):
    with (episode / "video_frames.jsonl").open() as timeline:
        frames = [json.loads(line) for line in timeline]
    indices = np.arange(len(frames))
    timestamps = np.array([frame["timestamp"] for frame in frames])
    steps = np.array([frame["step"] for frame in frames])
    if not len(frames) or not np.array_equal(indices, [frame["frame_idx"] for frame in frames]):
        raise ValueError(f"Invalid frame indices in {episode.name}")
    if not np.isfinite(timestamps).all() or not (np.diff(timestamps) > 0).all() or not (np.diff(steps) > 0).all():
        raise ValueError(f"Invalid timeline in {episode.name}")

    actions = pq.read_table(episode / "action.parquet")
    if (len(actions.column_names) != 18 or not np.array_equal(actions["frame_idx"], indices)
            or not np.allclose(actions["timestamp"], timestamps, atol=1e-6, rtol=0)
            or any(not np.isfinite(actions[name]).all() for name in actions.column_names[2:])):
        raise ValueError(f"Invalid actions in {episode.name}")

    camera_poses = pq.read_table(episode / "camera_pose.parquet")
    names = np.asarray(camera_poses["cam_name"])
    camera_frames = np.asarray(camera_poses["frame_idx"])
    camera_times = np.asarray(camera_poses["timestamp"])
    matrices = np.asarray(camera_poses["camera_to_world"].to_pylist())
    if (Counter(names) != {name: len(frames) for name in CAMERAS}
            or matrices.shape != (5 * len(frames), 16) or not np.isfinite(matrices).all()):
        raise ValueError(f"Invalid camera transforms in {episode.name}")
    for name in CAMERAS:
        selected = names == name
        if (not np.array_equal(camera_frames[selected], indices)
                or not np.allclose(camera_times[selected], timestamps, atol=1e-6, rtol=0)):
            raise ValueError(f"Camera timeline mismatch for {name} in {episode.name}")

    result = read(episode / "result.json")
    digest = hashlib.sha256()
    step_count = 0
    with (episode / "commands.jsonl").open("rb") as commands:
        for step_count, command in enumerate(commands, start=1):
            digest.update(command)
    if (digest.hexdigest() != result["clean_motion_sha256"] or step_count != result["steps"]
            or steps[-1] > step_count):
        raise ValueError(f"Replay command mismatch in {episode.name}")
    return {"episode": episode.name, "frames": len(frames), "command_steps": step_count}


if __name__ == "__main__":
    slots = [int(argument) for argument in sys.argv[1:]] or range(75)
    rows = [audit_replay(OUTPUT / f"episode_{slot:03}") for slot in slots]
    report = {"passed": True, "episodes": len(rows),
              "frames": sum(row["frames"] for row in rows),
              "command_steps": sum(row["command_steps"] for row in rows)}
    if len(rows) == 75:
        write(ROOT / "reports/supplemental_audit.json", report)
    print(report, flush=True)
