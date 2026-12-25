"""Publish verified ICL018 sessions in the ICL007 Clean delivery structure."""
import fcntl
import json
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from laptop_replay import CLOSED_DEG, INITIAL_CLOSED_DEG

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "clean_collection"
RECEIPTS = ROOT / "clean"
VIDEOS = (
    "video.mp4", "video_left_front.mp4", "video_right_front.mp4",
    "video_left_wrist.mp4", "video_right_wrist.mp4",
)
FILES = (
    *VIDEOS, "video_frames.jsonl", "depth.parquet", "joint.parquet",
    "ee_pose.parquet", "ee_delta.parquet", "trajectory.jsonl", "layout.json",
    "asset_provenance.json", "diagnostic.json", "curobo_planner_calls.jsonl",
    "curobo_nominal_paths.jsonl", "curobo_scene_snapshots.jsonl",
)


def read(path):
    return json.loads(path.read_text())


def write_json(path, value, *, exclusive=False):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            if exclusive:
                os.link(temporary, path)
            else:
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def publish(entry, collection=COLLECTION):
    session = entry["session"]
    profile = entry["suite"]
    if not re.fullmatch(r"session_0(?:[0-6][0-9]|7[0-4])", session):
        raise ValueError(f"Unexpected Clean session {session}")
    if not all(entry[key]["passed"] is True for key in ("physical", "dataset", "replay_fidelity")):
        raise ValueError(f"Unverified episode {session}")
    physical = entry["physical"]
    initial_angle = physical.get("initial_hinge_deg", math.inf)
    if (physical.get("checks", {}).get("initial_closed") is not True
            or not math.isfinite(initial_angle) or abs(initial_angle) > INITIAL_CLOSED_DEG):
        raise ValueError(f"Initial lid closure was not verified for {session}")
    settled_angle = physical.get("maximum_settled_hinge_deg", math.inf)
    if not 0. <= settled_angle <= CLOSED_DEG:
        raise ValueError(f"Final lid closure was not verified for {session}")
    source = (ROOT / entry["episode"]).resolve()
    replay = (ROOT / entry["replay"]).resolve()
    review = (ROOT / entry["visual_review"]).resolve()
    for path in (source, replay, review):
        path.relative_to(ROOT)
    layout = read(source / "layout.json")
    human = layout.pop("_icl018")
    if human["session"] != session or human["seed"] != entry["seed"] or human["preview_id"] != entry["human_preview_id"]:
        raise ValueError(f"Layout does not match receipt for {session}")
    provenance = read(source / "asset_provenance.json")
    replay_report = read(replay / "diagnostic.json")
    visual = read(review)
    if (replay_report.get("replay_validated") is not True
            or replay_report.get("replay_source_trajectory_sha256") != entry["trajectory_sha256"]
            or visual.get("passed") is not True):
        raise ValueError(f"Replay or visual evidence does not match {session}")
    report = read(source / "diagnostic.json")
    metadata = {
        "session_id": session, "seed": entry["seed"], "profile": profile, "status": "validated",
        "native_layout": layout, "human_reference": human, "layout_sha256": entry["layout_sha256"],
        "asset_sha256": {provenance["asset"]: provenance["asset_sha256"]},
        "physics_dt_s": report["physics_dt_s"], "camera_videos": report["camera_videos"],
        "dataset_validation": entry["dataset"], "physical_result": entry["physical"],
        "source_sha256": report["source_sha256"], "motor_trajectory_sha256": entry["trajectory_sha256"],
        "replay_fidelity": entry["replay_fidelity"], "visual_review": visual,
    }
    files = {name: source / name for name in FILES}
    files.update({
        "replay.json": replay / "diagnostic.json",
        "visual_review.json": review,
        "head_views.jpg": review.with_name(visual["image"]),
    })
    if profile == "hard":
        scene = read(source / "hard_scene.json")
        metadata.update(hard_scene=scene,
                        hard_visual_quality=report["hard_visual_quality"])
        files.update({name: source / name for name in
                      ("hard_scene.json", "hard_scene_overrides.usda", "distractor_catalog.json",
                       "hard_quality.json", "head_clutter_mask.png", "head_table_mask.png")})
        if texture := scene["table"]["texture_file"]:
            files[texture] = source / texture
    destination = collection / "episodes" / session
    if destination.exists():
        if (read(destination / "episode.json") != metadata
                or any(not (destination / name).samefile(path) for name, path in files.items())):
            raise ValueError(f"Existing delivery differs from the receipt for {session}")
        return
    with tempfile.TemporaryDirectory(prefix=f".{session}.", dir=destination.parent) as directory:
        staged = Path(directory) / session
        staged.mkdir()
        for name, path in files.items():
            path = path.resolve(strict=True)
            path.relative_to(ROOT)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing delivery file {path}")
            os.link(path, staged / name)
        write_json(staged / "episode.json", metadata)
        staged.rename(destination)


def refresh(collection=COLLECTION, receipts=RECEIPTS):
    (collection / "episodes").mkdir(parents=True, exist_ok=True)
    with (collection / "export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = [read(path) for path in sorted(receipts.glob("session_*.json"))]
        for entry in entries:
            publish(entry, collection)
        sessions = {entry["session"]: f"episodes/{entry['session']}" for entry in entries}
        write_json(collection / "status.json", {
            "state": "completed" if len(sessions) == 75 else "collecting",
            "updated_at": time.time(), "target": 75, "accepted_count": len(sessions),
            "accepted": sessions,
        })
    return len(sessions)


def promote_antislip():
    staging = ROOT / "reports/antislip_clean"
    candidates = staging / "receipts"
    current_names = {path.name for path in RECEIPTS.glob("session_*.json")}
    candidate_names = {path.name for path in candidates.glob("session_*.json")}
    if current_names - candidate_names:
        missing = ", ".join(sorted(current_names - candidate_names))
        raise ValueError(f"Antislip replacements still waiting for validation: {missing}")
    if not candidate_names:
        raise ValueError("No antislip candidates have passed validation")
    archive = ROOT / "reports/previous_clean_weighted"
    archive.mkdir(exist_ok=False)
    next_receipts = archive / "next_receipts"
    next_collection = archive / "next_collection"
    moved = []
    try:
        shutil.copytree(candidates, next_receipts, ignore=shutil.ignore_patterns("*.lock"))
        count = refresh(next_collection, next_receipts)
        for source, target in (
            (RECEIPTS, archive / "receipts"), (COLLECTION, archive / "clean_collection"),
            (next_receipts, RECEIPTS), (next_collection, COLLECTION),
        ):
            source.rename(target)
            moved.append((target, source))
    except BaseException:
        for target, source in reversed(moved):
            target.rename(source)
        raise
    return count


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--antislip-candidates", action="store_true")
    mode.add_argument("--promote-antislip", action="store_true")
    args = parser.parse_args()
    if args.antislip_candidates:
        staging = ROOT / "reports/antislip_clean"
        print(f"Exported {refresh(staging / 'validated', staging / 'receipts')} antislip candidates")
    elif args.promote_antislip:
        print(f"Published {promote_antislip()}/75 Clean episodes using the antislip asset")
    else:
        print(f"Exported {refresh()}/75 Clean episodes")
