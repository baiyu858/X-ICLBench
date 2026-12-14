"""Independent Hard media, fixed-slot, appearance and task-motion audit."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import hashlib
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from collect_hard import OUTPUT, ROOT, check, read, write

sys.path.insert(0, str(ROOT / "src"))
from spec import CLOSED_DEG, TARGETS, digest
from hard_profile import shape_measure, source_for
import numpy as np
from validate_episode import validate_modalities
from shared_runtime.clutter_selection import episode_split


def audit_one(slot):
    episode = OUTPUT / f"episode_{slot:03}"
    if not check(episode, slot):
        raise ValueError(f"Invalid or missing episode {slot}")
    seed = read(episode / "seed.json")
    layout = read(episode / "source_layout.json")
    hard = read(episode / "hard_scene.json")
    quality = read(episode / "hard_render_quality.json")
    height = read(episode / "table_height_check.json")
    result = read(episode / "result.json")
    frozen = read(ROOT / "reports/hard_batch_plan.json")
    pool = read(ROOT / "reports/clutter_pool.json")
    config = frozen["assignments"][slot]
    split = episode_split(slot)
    lights = hard["lighting_generalization"]
    ids = [a["asset"]["id"] for a in hard["distractors"]]
    if (digest(layout) != seed["source_layout_sha256"] or
            seed["native_layout_sha256"] != read(source_for(slot) / "seed.json")["source_layout_sha256"]):
        raise ValueError(f"Layout provenance mismatch in slot {slot}")
    geometry = shape_measure(np.asarray([row["position_xyz_m"][:2] for row in hard["distractors"]]),
                             hard["placement"]["distribution"]["target_centers_world_m"])
    if (seed["hard_plan_sha256"] != hard["plan_sha256"] or not quality["assessment"]["passed"] or
            not geometry["passed"] or
            not hard["placement"]["distribution"]["passed"] or quality["object_count"] != len(ids)):
        raise ValueError(f"Clutter scene mismatch in slot {slot}")
    if (len(set(ids)) != len(ids) or not 9 <= len(ids) <= 11 or
            not set(ids) <= set(pool["pools"][split]) or hard["config"]["clutter_split"] != split):
        raise ValueError(f"Clutter pool or count mismatch in slot {slot}")
    if (lights["color_name"] != config["color_name"] or
            lights["schedule_sha256"] != frozen["schedule_sha256"]):
        raise ValueError(f"Lighting slot mismatch in slot {slot}")
    if (hard["table"]["kind"] != "solid" or hard["table"]["texture_file"] is not None or
            height["added_tablecloth_geometry"] or abs(height["top_z_m"] - .765) > .002 or
            height["bounds_before_m"] != height["bounds_after_m"]):
        raise ValueError(f"Table geometry or color contract mismatch in slot {slot}")
    catalog = episode / hard["catalog"]["snapshot_file"]
    if hashlib.sha256(catalog.read_bytes()).hexdigest() != hard["catalog"]["sha256"]:
        raise ValueError(f"Hard asset catalog changed in slot {slot}")
    layer = episode / hard["overrides_file"]
    if hashlib.sha256(layer.read_bytes()).hexdigest() != hard["overrides_sha256"]:
        raise ValueError(f"Hard layer changed in slot {slot}")
    if len(result["final_frames"]) != 8 or any(
            abs(frame["hinge_deg"]) > CLOSED_DEG or set(frame["items"]) != TARGETS.keys() or
            any(not item["outline_inside_pocket"] or not item["inside_correct_slot"]
                for item in frame["items"].values()) for frame in result["final_frames"]):
        raise ValueError(f"Physical terminal validation failed in slot {slot}")
    modalities = validate_modalities(episode)
    if not modalities["passed"]:
        raise ValueError(f"Independent media decode failed in slot {slot}: {modalities['failure_reasons']}")
    return {"episode": episode.name, "slot": slot, "split": split, "seed": seed["seed"],
            "layout_sha256": seed["source_layout_sha256"], "hard_plan_sha256": hard["plan_sha256"],
            "layout_family": seed["layout_family"], "lighting": lights["color_name"], "table": hard["table"]["style"],
            "distractors": ids, "frames": modalities["frames"], "seconds": result["motion_duration_s"],
            "visible_coverage": quality["clutter_coverage_of_table"],
            "minimum_local_angular_spread_deg": min(geometry["local_angular_spread_deg"]),
            "maximum_nearest_clutter_per_target_m": max(geometry["nearest_clutter_per_target_m"])}


if __name__ == "__main__":
    import json
    rows = []
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for row in pool.map(audit_one, range(75)):
            rows.append(row)
            write(ROOT / "reports/audit_progress.json", {"checked": len(rows), "total": 75})
            print(row["episode"], row["lighting"], len(row["distractors"]), flush=True)
    lights = Counter(row["lighting"] for row in rows)
    splits = Counter(row["split"] for row in rows)
    assert lights == {"native": 37, "red": 13, "green": 13, "blue": 12}
    assert splits == {"train": 50, "eval": 25}
    assert len({row["seed"] for row in rows}) == len({row["layout_sha256"] for row in rows}) == 75
    report = {"passed": True, "accepted": len(rows), "lighting": dict(lights), "splits": dict(splits),
              "tables": dict(Counter(row["table"] for row in rows)),
              "clutter_count_histogram": dict(Counter(len(row["distractors"]) for row in rows)),
              "clutter_frequency": {split: dict(Counter(a for row in rows if row["split"] == split
                                                          for a in row["distractors"])) for split in splits},
              "real_rgb_mask_coverage": [min(row["visible_coverage"] for row in rows),
                                          max(row["visible_coverage"] for row in rows)],
              "frames_per_camera": sum(row["frames"] for row in rows),
              "min_clutter_angular_spread_deg": min(row["minimum_local_angular_spread_deg"] for row in rows),
              "max_nearest_clutter_per_target_m": max(row["maximum_nearest_clutter_per_target_m"] for row in rows)}
    write(ROOT / "reports/final_audit.json", report)
    index = OUTPUT.with_name("hard_index.jsonl")
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(report, flush=True)
