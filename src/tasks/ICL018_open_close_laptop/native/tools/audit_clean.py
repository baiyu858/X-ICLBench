"""Audit delivered ICL018 episodes against their catalog, trajectories, and replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from export_clean import COLLECTION, FILES, RECEIPTS, ROOT, read, write_json
from laptop_replay import fidelity, physical_result, read_trace
from register_clean import digest
from shared_runtime.five_camera_dataset import validate_dataset


def audit_episode(session, delivery, catalog, receipts=RECEIPTS, batch=None):
    source = read(receipts / f"{session}.json")
    metadata = read(delivery / "episode.json")
    scene = read(delivery / "layout.json")
    recorded = (ROOT / source["episode"]).resolve()
    replay = (ROOT / source["replay"]).resolve()
    recorded.relative_to(ROOT)
    replay.relative_to(ROOT)
    profile = source["suite"]
    expected_seed = (28000 if profile == "hard" else 18000) + int(session[8:])
    human = scene.pop("_icl018")
    if (source["session"] != session or metadata["session_id"] != session
            or metadata["seed"] != expected_seed or human["seed"] != expected_seed
            or human["session"] != session or human["preview_id"] != catalog["id"]
            or metadata["human_reference"] != human or metadata["native_layout"] != scene):
        raise ValueError(f"Catalog or layout mismatch for {session}")
    if any(not (delivery / name).samefile(recorded / name) for name in FILES):
        raise ValueError(f"Delivery files differ from the recorded episode for {session}")
    if not (delivery / "replay.json").samefile(replay / "diagnostic.json"):
        raise ValueError(f"Replay report differs for {session}")
    if (digest(delivery / "layout.json") != source["layout_sha256"]
            or digest(delivery / "diagnostic.json") != source["episode_diagnostic_sha256"]):
        raise ValueError(f"Metadata digest mismatch for {session}")
    trace = delivery / "trajectory.jsonl"
    trace_digest = digest(trace)
    motion = read(delivery / "diagnostic.json")
    repeat = read(delivery / "replay.json")
    if (trace_digest != source["trajectory_sha256"] or repeat["seed"] != expected_seed
            or repeat["replay_source_trajectory_sha256"] != trace_digest
            or repeat["physics_dt_s"] != motion["physics_dt_s"]):
        raise ValueError(f"Replay is not tied to the recorded trajectory for {session}")
    review = read(delivery / "visual_review.json")
    if (review["passed"] is not True or review["human_preview_id"] != catalog["id"]
            or digest(delivery / "visual_review.json") != source["visual_review_sha256"]
            or review["simulation_head_sha256"] != digest(delivery / "video.mp4")
            or (delivery / "head_views.jpg").stat().st_size == 0):
        raise ValueError(f"Visual review does not match {session}")

    hard_metrics = {}
    if profile == "hard":
        from hard_profile import LIMITS
        from shared_runtime.hard_quality import assess_rendered_layout

        plan = read(delivery / "hard_scene.json")
        quality = read(delivery / "hard_quality.json")
        slot = batch["human_slot_pairing"][str(int(session[8:]))]
        expected_lighting = batch["lighting"]["assignments"][slot]
        split = "train" if slot < 50 else "eval"
        asset_ids = {row["asset"]["id"] for row in plan["distractors"]}
        if "icl018_hard_revision" in plan:
            from hard_policy import verify_appearance
            verify_appearance(plan, human["table_style"], delivery, repeat["hard_scene"])
        else:
            from hard_policy import ALLOWED_STYLES, WOVEN_STYLES
            expected_kind = "pattern" if plan["table"]["style"] in WOVEN_STYLES else "solid"
            if (plan["table"]["style"] not in ALLOWED_STYLES
                    or plan["table"]["style"] != human["table_style"]
                    or plan["table"]["kind"] != expected_kind
                    or (expected_kind == "pattern") != (plan["table"]["texture_file"] is not None)
                    or (plan["lighting_generalization"]["enabled"]
                        and max(plan["lighting_generalization"]["color_rgb"])
                        - min(plan["lighting_generalization"]["color_rgb"]) > 1.000001)):
                raise ValueError(f"Hard appearance violates the ICL018 constraints for {session}")
        lighting_slot = plan.get("shared_lighting_assignment", plan["lighting_generalization"])
        if (human["episode_index"] != slot or plan["config"]["clutter_split"] != split
                or len(asset_ids) != batch["clutter_count"] or asset_ids - set(batch[f"{split}_ids"])
                or any(lighting_slot[key] != value
                       for key, value in expected_lighting.items())
                or plan["catalog"]["sha256"] != batch["catalog_sha256"]):
            raise ValueError(f"Hard schedule or asset pool mismatch for {session}")
        if (metadata["hard_scene"] != plan or plan["human_preview_id"] != catalog["id"]
                or plan["lighting_generalization"]["episode_index"] != human["episode_index"]
                or abs(plan["placement"]["tabletop_z"] - .765) > .001
                or len(plan["distractors"]) != 10
                or repeat["hard_scene"]["plan_sha256"] != plan["plan_sha256"]
                or not motion.get("hard_motion_clearance", {}).get("passed")
                or not repeat.get("hard_motion_clearance", {}).get("passed")
                or not assess_rendered_layout(quality, limits=LIMITS)["passed"]
                or digest(delivery / plan["overrides_file"]) != plan["overrides_sha256"]
                or digest(delivery / plan["catalog"]["snapshot_file"]) != plan["catalog"]["sha256"]):
            raise ValueError(f"Hard scene evidence mismatch for {session}")
        hard_metrics = dict(lighting_slot=slot, lighting=expected_lighting["color_name"],
                            hard_split=split, clutter_ids=sorted(asset_ids),
                            table_style=plan["table"]["style"],
                            clutter_coverage=quality["clutter_coverage_of_table"],
                            minimum_clearance_m=motion["hard_motion_clearance"]["minimum_link_envelope_clearance_m"])

    dt = motion["physics_dt_s"]
    rows = read_trace(trace, dt)
    replayed = read_trace(replay / "trajectory.jsonl", dt)
    physics = physical_result(rows, dt)
    replay_physics = physical_result(replayed, dt)
    difference = fidelity(replayed, rows)
    if not (physics["passed"] and replay_physics["passed"] and difference["passed"]):
        raise ValueError(f"Physical action or replay failed for {session}")
    dataset = validate_dataset(delivery, motion, motion["frames"], motion["physx_steps"])
    if not dataset["passed"]:
        raise ValueError(f"Five-camera dataset validation failed for {session}")
    return {
        "session": session, "seed": expected_seed, "recording": physics,
        "replay": replay_physics, "replay_fidelity": difference, "dataset": dataset,
        **hard_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--hard-collection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(ROOT)
    profile = "hard" if args.hard else "clean"
    if args.hard_collection is not None and not args.hard:
        parser.error("--hard-collection requires --hard")
    collection = (args.hard_collection or ROOT / "hard_collection").resolve() if args.hard else COLLECTION
    collection.relative_to(ROOT)
    receipts = collection / "receipts" if args.hard else RECEIPTS
    status = read(collection / "status.json")
    expected = {f"session_{index:03d}" for index in range(75)}
    catalog = {entry["session"]: entry for entry in read(ROOT / "reference" / f"catalog_{profile}.json")["sessions"]}
    sessions = set(status["accepted"])
    if set(catalog) != expected or status["accepted_count"] != len(sessions) or sessions - expected:
        raise ValueError("Delivery index and human catalog have inconsistent session IDs")
    if args.require_complete and sessions != expected:
        raise ValueError(f"Missing {profile} sessions: {', '.join(sorted(expected - sessions))}")
    batch = read(collection / "batch_plan.json") if args.hard else None
    if batch is not None:
        slot_map = batch["human_slot_pairing"]
        if set(slot_map) != {str(i) for i in range(75)} or set(slot_map.values()) != set(range(75)):
            raise ValueError("Hard lighting slots must pair one-to-one with human sessions")
        if len({entry["id"] for entry in catalog.values()}) != len(expected):
            raise ValueError("Hard human videos must pair one-to-one with sessions")
    def verify(session):
        relative = Path(status["accepted"][session])
        if relative != Path("episodes", session):
            raise ValueError(f"Unexpected delivery directory for {session}")
        result = audit_episode(session, collection / relative, catalog[session], receipts, batch)
        print(f"{session} passed", flush=True)
        return result

    if args.hard:
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(verify, sorted(sessions)))
    else:
        rows = [verify(session) for session in sorted(sessions)]

    write_json(output, {
        "count": len(rows), "target": 75, "missing": sorted(expected - sessions),
        "max_settled_recording_deg": max((r["recording"]["maximum_settled_hinge_deg"] for r in rows), default=None),
        "max_settled_replay_deg": max((r["replay"]["maximum_settled_hinge_deg"] for r in rows), default=None),
        "episodes": rows,
    })
    print(f"{len(rows)}/75 {profile} episodes audited.")


if __name__ == "__main__":
    main()
