"""Find geometrically feasible randomizations before launching the renderer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from hard_profile import BATCH_SEED, POOL, ROOT, geometry_context, make_sampler, source_for
from shared_runtime.clutter_selection import clutter_config_for_episode
from shared_runtime.official_environment import load_official_config
from spec import TABLE_Z, save


def plan_candidates(slot, source, count=2, start=0, stop=220, *, anchor_targets=False):
    layout = json.loads((source / "source_layout.json").read_text())
    native_seed = json.loads((source / "seed.json").read_text())["seed"]
    config = load_official_config(ROOT / "runtime/RoboDojo", "store_tools_in_toolbox", 0, native_seed)
    targets, zones, links, payload = geometry_context(layout, config, source)
    sampler = make_sampler(targets, zones, links, payload, anchor_targets=anchor_targets)
    cfg = clutter_config_for_episode(POOL, slot, clearance_m=.010, max_placement_attempts=3000)
    accepted = []
    for trial in range(start, stop):
        seed = 3404000 + slot * 10000 + trial
        try:
            plan = sampler(seed, episode_index=slot, batch_seed=BATCH_SEED, config=cfg,
                           tabletop_z=TABLE_Z, table_bounds_xy=[-.688,-.588,.688,.488],
                           protected_regions=zones, light_paths=["/World/Native"])
        except ValueError:
            continue
        accepted.append({"trial": trial, "seed": seed, "count": len(plan["distractors"]),
                         "distribution": plan["placement"]["distribution"]})
        if len(accepted) == count:
            break
    return {"slot": slot, "native_seed": native_seed, "candidates": accepted}


def feasible(slot):
    report = plan_candidates(slot, source_for(slot))
    accepted = report["candidates"]
    print(slot, len(accepted), [r["trial"] for r in accepted], flush=True)
    save(ROOT / f"reports/preflight/slot{slot:03}.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--slots", nargs="+", type=int, default=list(range(75)))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    (ROOT / "reports/preflight").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(feasible, args.slots))
