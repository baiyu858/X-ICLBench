"""Audit the final clean dataset with the shared five-camera reader and layout provenance."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from collect import OUTPUT, ROOT, check, save

sys.path.insert(0, str(ROOT / "src"))
from spec import CLOSED_DEG, TARGETS, digest
from validate_episode import validate_modalities


def main():
    counts = Counter()
    layouts = set()
    seeds = set()
    placements = {label: [] for label in TARGETS}
    audit_rows = []
    clean_reference = None
    episodes = sorted(OUTPUT.glob("episode_*"))
    # 30-fps decoding and depth checks are independent per episode.
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as executors:
        decoded = executors.map(validate_modalities, episodes)
        for index, (folder, modalities) in enumerate(zip(episodes, decoded), start=1):
            base = {"episode": folder.name}
            try:
                result = json.loads((folder / "result.json").read_text())
                seed = json.loads((folder / "seed.json").read_text())
                layout = json.loads((folder / "source_layout.json").read_text())
                layout_hash = digest(layout)
                profile = json.loads((folder / "scene_profile.json").read_text())
                asset_hashes = json.loads((folder / "asset_hashes.json").read_text())
                clean_signature = {
                    "camera_profile": profile["camera_profile"],
                    "table_color": profile["color_rgb"],
                    "assets": asset_hashes,
                    "fixtures": {key: layout.get(key) for key in ("Room", "Table", "Ground", "Background", "Light", "Geometry")},
                }
                if clean_reference is None:
                    clean_reference = clean_signature
                elif clean_signature != clean_reference:
                    raise ValueError("Clean fixed scene configuration differs")
                if layout_hash in layouts or seed["seed"] in seeds:
                    raise ValueError("Duplicate seed or layout")
                if layout_hash != seed["source_layout_sha256"] or seed["profile"] != "clean":
                    raise ValueError("Invalid clean provenance")
                if not check(folder) or not result.get("reward") or not all(result["reward"]):
                    raise ValueError("Process, recording or task reward failed")
                if any(abs(frame["hinge_deg"]) > CLOSED_DEG or frame["items"].keys() != TARGETS.keys()
                       or not all(item["inside_correct_slot"] for item in frame["items"].values())
                       for frame in result["final_frames"]):
                    raise ValueError("Final physical hold failed")
                if not modalities["passed"]:
                    raise ValueError(modalities["failure_reasons"])
                for label in TARGETS:
                    placements[label].append(layout["Rigid"][label][0]["default_pos"][:2])
                counts[seed["seed"] % 4] += 1
                layouts.add(layout_hash)
                seeds.add(seed["seed"])
                base.update(accepted=True, seed=seed["seed"], layout_sha256=layout_hash,
                            frames=modalities["frames"], closing_angle_deg=result["final_frames"][-1]["hinge_deg"])
            except (OSError, ValueError, TypeError, KeyError) as error:
                base.update(accepted=False, error=str(error))
            audit_rows.append(base)
            print(base, flush=True)
            save(ROOT / "reports/audit_progress.json", {
                "checked": index, "target": len(episodes), "accepted": len(layouts),
            })
    footprint = {label: np.ptp(points, axis=0).tolist() for label, points in placements.items() if points}
    passed = len(layouts) == 75 and counts == Counter({0: 19, 1: 19, 2: 19, 3: 18}) and len(audit_rows) == 75
    report = {"passed": passed, "accepted": len(layouts), "per_layout_family": dict(counts),
              "prop_xy_range_m": footprint, "fixed_scene_signature": (digest(clean_reference) if clean_reference else None),
              "total_synchronized_frames": sum(row.get("frames", 0) for row in audit_rows),
              "max_final_lid_angle_deg": max((abs(row["closing_angle_deg"]) for row in audit_rows if row["accepted"]), default=None),
              "episodes": audit_rows}
    save(ROOT / "reports/final_audit.json", report)
    if passed:
        with (OUTPUT.with_name("clean_final_index.jsonl")).open("w") as stream:
            for row in audit_rows:
                stream.write(json.dumps(row) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
