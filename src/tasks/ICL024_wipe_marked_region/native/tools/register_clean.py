"""Verify a physics plan and its five-camera replay before clean registration."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from contact import inactive_arm_contact
from collection_config import CATALOG, CLEAN, CLOTH_USD, EDITION, PROFILE, REFERENCE_EDITION, ROOT, motion_reference, restore_cloth_layout
from finalize_captures import finalize_recording


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_replay(planned, recorded):
    report = {}
    for name, bound in (("joint.parquet", .02), ("ee_pose.parquet", .02), ("ee_delta.parquet", .01)):
        source = pq.read_table(planned / name).to_pandas()
        target = pq.read_table(recorded / name).to_pandas()
        if list(source) != list(target) or not source[["frame_idx","timestamp"]].equals(
                target[["frame_idx","timestamp"]]):
            raise ValueError(f"Replay {name} timeline differs")
        columns = [col for col in source if col not in ("frame_idx","timestamp")]
        error = np.max(np.abs(source[columns].to_numpy()-target[columns].to_numpy()))
        if error > bound:
            raise ValueError(f"Replay {name} error {error:.6f} exceeds {bound}")
        report[name] = float(error)
    return report


def check_provenance(plan, recording, planned, captured):
    for key in ("session","source_id"):
        if planned[key] != captured[key]:
            raise ValueError(f"Plan and capture disagree on {key}")
    if digest(recording/"source_layout.json") != captured["layout_sha256"]:
        raise ValueError("Layout digest does not match")
    if PROFILE == "clean" and planned.get("edition") == REFERENCE_EDITION:
        if (plan.resolve() != motion_reference(captured["session"]).resolve()
                or digest(plan/"source_layout.json") != planned["layout_sha256"]
                or restore_cloth_layout(load(plan/"source_layout.json")) != load(recording/"source_layout.json")):
            raise ValueError("Recording does not preserve the validated source layout")
    elif planned.get("edition") != EDITION or any(
        planned[key] != captured[key] for key in ("layout_sha256","asset_sha256")
    ):
        raise ValueError("Plan and capture disagree on layout or cloth")


def register(plan, recording):
    plan, recording = plan.resolve(), recording.resolve()
    plan.relative_to(ROOT)
    recording.relative_to(ROOT)
    planned = load(plan/"result.json")
    captured = load(recording/"result.json")
    if not (planned["passed"] and captured["passed"] and captured.get("physics_pass")):
        raise ValueError("The plan and its recording must both pass physics")
    for record in (planned,captured):
        if (record.get("grasp_count") != 1
                or record.get("wipe_arms") != [record.get("grasp_arm")]):
            raise ValueError("The new collection requires one gripper for the entire wipe")
    if (captured.get("edition") != EDITION or captured.get("cloth_mesh_updates") != 0
            or captured["asset_sha256"] != digest(CLOTH_USD)):
        raise ValueError("Recording must use the original static cloth mesh")
    if Path(captured["replayed_from"]).resolve() != plan:
        raise ValueError("Recording used a different command source")
    if any(captured["remaining_mark_cells"]) or captured["contact_steps"] <= 0:
        raise ValueError("Incomplete cloth contact coverage")
    if inactive_arm_contact(recording/"cloth_contacts.jsonl",captured["grasp_arm"]) > .1:
        raise ValueError("Cloth collided with the parked arm")
    check_provenance(plan,recording,planned,captured)
    if digest(plan/"commands.jsonl") != digest(recording/"commands.jsonl"):
        raise ValueError("Saved commands differ from the replay source")
    if not (recording/"curobo_planner_calls.jsonl").stat().st_size:
        raise ValueError("Missing official cuRobo planner evidence")
    if PROFILE == "hard":
        from hard_wipe_scene import validate_hard_manifest
        validate_hard_manifest(recording,captured)
    catalog = load(CATALOG)
    source = catalog["sessions"][int(captured["session"])]
    if source["id"] != captured["source_id"]:
        raise ValueError("Episode mismatches the fixed clean source index")
    report = finalize_recording(recording,captured)
    replay_error = check_replay(plan,recording)
    provenance = load(recording/"source_layout.json")["_icl024"]
    seed = {"seed":provenance["seed"],"profile":provenance["profile"],"source_id":source["id"]}
    (recording/"seed.json").write_text(json.dumps(seed,indent=2)+"\n")
    payload = dict(source_id=source["id"],source_session=source["session"],seed=seed["seed"],
                   layout_sha256=captured["layout_sha256"],asset_sha256=captured["asset_sha256"],
                   commands_sha256=digest(recording/"commands.jsonl"),dataset=report,
                   replay_max_absolute_difference=replay_error,
                   remaining_mark_cells=captured["remaining_mark_cells"],grasp_arm=captured["grasp_arm"],
                   duration_s=captured["duration_s"],edition=captured["edition"],passed=True)
    destination = CLEAN
    destination.mkdir(parents=True,exist_ok=True)
    with (destination/"register.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        episode = destination/source["session"]
        if episode.exists():
            raise FileExistsError(episode)
        (recording/"acceptance.json").write_text(json.dumps(payload,indent=2)+"\n")
        recording.rename(episode)
    print(f"Registered {source['session']} ({source['id']})",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("recording",type=Path)
    args = parser.parse_args()
    register(args.plan,args.recording)


if __name__ == "__main__":
    main()
