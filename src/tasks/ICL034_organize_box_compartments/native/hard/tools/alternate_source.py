"""Pair a blocked Hard slot with a newly validated native-layout trajectory."""
import json
import os
from pathlib import Path
import sys

from preflight import ROOT, plan_candidates

TASK_ROOT = ROOT.parents[1]
SOURCE_ROOT = TASK_ROOT / "native/reports"


def choose(slot, source):
    source = source.resolve()
    source.relative_to(SOURCE_ROOT)
    result = json.loads((source / "result.json").read_text())
    exit_code = json.loads((source / "exit_code.json").read_text())
    assets = TASK_ROOT / "datasets/clean/episode_000/asset_hashes.json"
    if (not result.get("success") or result["mode"] != "expert" or not result["modalities"]["passed"]
            or exit_code["process_exit_code"] != 0 or (source / "asset_hashes.json").read_bytes() != assets.read_bytes()):
        raise ValueError(f"Alternate source did not pass original Clean task and modality gates: {source}")
    dest = ROOT / f"reports/alternate_sources/slot{slot:03}"
    preflight = ROOT / f"reports/preflight/slot{slot:03}.json"
    if dest.exists() or preflight.exists():
        raise FileExistsError(f"Slot {slot} already admits a planned scene")
    report = plan_candidates(slot, source, count=3, stop=100, anchor_targets=True)
    if not report["candidates"]:
        raise ValueError(f"Alternate source still cannot surround the targets: {slot}")
    for mapped in dest.parent.glob("slot*/alternate_binding.json"):
        if json.loads(mapped.read_text())["source"] == str(source):
            raise ValueError("Each alternate source may only serve one Hard slot")
    dest.mkdir(parents=True)
    for name in ("result.json", "exit_code.json", "commands.jsonl", "joint.parquet",
                 "source_layout.json", "seed.json", "asset_hashes.json", "physics_trace.jsonl"):
        os.link(source / name, dest / name)
    previous = json.loads((ROOT / "reports/hard_batch_plan.json").read_text())["clean_sources"][slot]
    binding = {"slot": slot, "source": str(source), "previous": previous,
               "reason": "No feasible clutter surroundings on the original fixed base layout after 220 seeds"}
    (dest / "alternate_binding.json").write_text(json.dumps(binding, indent=2) + "\n")
    temp = preflight.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(preflight)
    print(slot, report["native_seed"], [row["trial"] for row in report["candidates"]], flush=True)


if __name__ == "__main__":
    choose(int(sys.argv[1]), Path(sys.argv[2]))
