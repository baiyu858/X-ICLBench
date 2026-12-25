"""Register one physically valid, visually checked and replayed Clean episode."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from export_clean import refresh, write_json
from laptop_replay import physical_result, read_trace
from shared_runtime.five_camera_dataset import validate_dataset

ROOT = Path(__file__).resolve().parents[1]


def json_file(path):
    return json.loads(path.read_text())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def register(source, replay_dir, review, *, antislip_candidate=False, hard_revision=None):
    for file in (source, replay_dir, review):
        file.relative_to(ROOT)
    report = json_file(source / "diagnostic.json")
    if report.get("planner_backend") != "curobo" or report.get("laptop_contact_pilot_passed") is not True:
        raise ValueError("Recording did not complete cuRobo-driven open and close")
    plan_capture = report.get("planned_capture_source")
    if plan_capture is not None:
        plan = (ROOT / plan_capture["episode"]).resolve()
        plan.relative_to(ROOT)
        original = json_file(plan / "diagnostic.json")
        plan_digest = digest(plan / "trajectory.jsonl")
        if (original.get("planner_backend") != "curobo"
                or original.get("laptop_contact_pilot_passed") is not True
                or original.get("physical_result", {}).get("passed") is not True
                or report.get("replay_validated") is not True
                or digest(plan / "diagnostic.json") != plan_capture["diagnostic_sha256"]
                or plan_digest != plan_capture["trajectory_sha256"]
                or plan_digest != report["replay_source_trajectory_sha256"]
                or not physical_result(read_trace(plan / "trajectory.jsonl", original["physics_dt_s"]),
                                       original["physics_dt_s"])["passed"]):
            raise ValueError("Capture does not match its original cuRobo execution")
    rows = read_trace(source / "trajectory.jsonl", report["physics_dt_s"])
    physical = physical_result(rows, report["physics_dt_s"])
    if not physical["passed"]:
        raise ValueError(f"Physical acceptance failed: {physical['checks']}")
    dataset = validate_dataset(source, report, report["frames"], report["physx_steps"])
    layout_path = source / "layout.json"
    layout = json_file(layout_path)
    meta = layout["_icl018"]
    session = meta["session"]
    profile = meta.get("profile", "clean")
    catalog, = [item for item in json_file(ROOT / "reference" / f"catalog_{profile}.json")["sessions"]
                if item["session"] == session]
    if meta["preview_id"] != catalog["id"] or meta["seed"] != report["seed"]:
        raise ValueError("Episode source layout and clean catalog disagree")
    replay = json_file(replay_dir / "diagnostic.json")
    if replay.get("replay_validated") is not True or replay["seed"] != report["seed"]:
        raise ValueError("Independent PhysX replay did not pass")
    replay_rows = read_trace(replay_dir / "trajectory.jsonl", replay["physics_dt_s"])
    if not physical_result(replay_rows, replay["physics_dt_s"])["passed"]:
        raise ValueError("Independent PhysX replay did not meet current acceptance criteria")
    trace_hash = digest(source / "trajectory.jsonl")
    if replay.get("replay_source_trajectory_sha256") != trace_hash:
        raise ValueError("Replay was run against another motor trajectory")
    if profile == "hard":
        hard = json_file(source / "hard_scene.json")
        if hard_revision is not None:
            from hard_policy import verify_appearance
            hard_revision.relative_to(ROOT)
            verify_appearance(hard, meta["table_style"], source, replay["hard_scene"])
        elif (hard["table"]["style"] != meta["table_style"]
              or hard["table"]["kind"] != "solid" or hard["table"]["texture_file"] is not None):
            raise ValueError("Hard scene does not match the recorded tabletop")
        if (hard["human_preview_id"] != catalog["id"]
                or hard["lighting_generalization"]["episode_index"] != meta["episode_index"]
                or abs(hard["placement"]["tabletop_z"] - .765) > .001
                or replay["hard_scene"]["plan_sha256"] != hard["plan_sha256"]
                or not report.get("hard_visual_quality", {}).get("passed")
                or not report.get("hard_motion_clearance", {}).get("passed")
                or not replay.get("hard_motion_clearance", {}).get("passed")
                or digest(source / hard["overrides_file"]) != hard["overrides_sha256"]):
            raise ValueError("Hard scene or its independent evidence does not match the human layout")
    visual = json_file(review)
    if (visual.get("passed") is not True or not visual.get("observations")
            or visual.get("human_preview_id") != catalog["id"]
            or visual.get("simulation_head_sha256") != digest(source / "video.mp4")):
        raise ValueError("Missing layout/workflow comparison for this human/video pair")
    provenance = json_file(source / "asset_provenance.json")
    if antislip_candidate:
        if provenance["variant"] != "closed_lid_antislip":
            raise ValueError("Expected the provisional antislip laptop asset")
        output = ROOT / "reports/antislip_clean/receipts"
    elif profile == "hard":
        output = (hard_revision or ROOT / "hard_collection") / "receipts"
    else:
        output = ROOT / "clean"
    output.mkdir(parents=True, exist_ok=True)
    entry = {
        "task": "ICL018", "suite": profile, "session": session, "seed": report["seed"],
        "human_preview_id": catalog["id"], "human_recording": catalog["path"],
        "episode": str(source.relative_to(ROOT)), "layout_sha256": digest(layout_path),
        "trajectory_sha256": trace_hash, "episode_diagnostic_sha256": digest(source / "diagnostic.json"),
        "physical": physical, "dataset": dataset,
        "replay": str(replay_dir.relative_to(ROOT)), "replay_fidelity": replay["replay_fidelity"],
        "visual_review": str(review.relative_to(ROOT)), "visual_review_sha256": digest(review),
    }
    with (output / "register.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for receipt in output.glob("session_*.json"):
            existing = ROOT / json_file(receipt)["episode"]
            existing_provenance = json_file(existing / "asset_provenance.json")
            if provenance["asset_sha256"] != existing_provenance["asset_sha256"]:
                raise ValueError("The collection uses a different laptop asset")
        write_json(output / f"{session}.json", entry, exclusive=True)
    if antislip_candidate:
        print(f"{session} passed provisional antislip validation")
    elif profile == "hard":
        print(f"{session} accepted ({refresh(output.parent, output)}/75)", flush=True)
    else:
        print(f"{session} accepted ({refresh()}/75)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("visual_review", type=Path)
    parser.add_argument("--antislip-candidate", action="store_true")
    args = parser.parse_args()
    register(args.episode.resolve(), args.replay.resolve(), args.visual_review.resolve(),
             antislip_candidate=args.antislip_candidate)
