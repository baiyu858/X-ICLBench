"""Replay opposite diagonal layouts from their saved native layout and seed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from collect import ROOT, write_json
from supervisor import CLEAN, FAST, HARD, REPORTS, available_ram, capacity
from validate import read

def replay(source, gpu, destination):
    destination.mkdir(parents=True, exist_ok=False)
    command = ["bash", "tools/run_isolated.sh", str(gpu), "tools/collect.py",
               "--no-video", "--replay", str(source / "layout.json"), "--output", str(destination)]
    if FAST:
        command.append("--fast")
    if HARD:
        command.extend(("--hard","--hard-replay",str(source/"hard_scene.json"),
                        "--attempt",str(read(source/"acceptance.json")["hard_attempt"])))
    with (destination / "run.log").open("w") as log:
        process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, timeout=1500, check=False)
    result_path = destination / "result.json"
    result = read(result_path) if result_path.exists() else {}
    hard_ok = True
    if HARD:
        p = destination/"hard_scene.json"
        hard_ok = p.exists() and read(source/"hard_scene.json")["plan_sha256"] == read(p)["plan_sha256"]
    return {"source": source.name, "scene_replayed":hard_ok, "gpu": gpu, "exit_code": process.returncode,
            "reward": result.get("reward"), "reveal_order": result.get("revealed"),
            "initial_pose_error_m": result.get("replay_start_max_position_error_m"),
            "passed": hard_ok and process.returncode == 0 and result.get("diagnostic_passed") is True
                      and result.get("reward") == [1.0] and result.get("revealed") == ["red", "green", "blue"]}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=[7, 6, 0, 1])
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    final = REPORTS / "clean_final_audit.json"
    while args.wait and not final.exists():
        state = read(REPORTS / "collection_status.json")["phase"]
        if state in {"attempts_exhausted", "stopped"}:
            break
        time.sleep(20)
    if not final.exists() or read(final)["accepted"] != 75:
        raise RuntimeError("Final clean index must be complete before independent replays")
    index = CLEAN / "DATASET_INDEX.jsonl"
    records = [json.loads(line) for line in index.open()]
    def slope(row):
        by_x = sorted((row["layout"][color]["position"] for color in ("red","green","blue")),
                      key=lambda xyz: xyz[0])
        return (by_x[-1][1] - by_x[0][1]) / (by_x[-1][0] - by_x[0][0])
    targets = (min(records, key=slope), max(records, key=slope))
    directory = REPORTS / "replays"
    directory.mkdir(exist_ok=True)
    remaining = list(targets)
    running = {}
    results = []
    attempts = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while remaining or running:
            for gpu, (row, future) in list(running.items()):
                if not future.done():
                    continue
                del running[gpu]
                try:
                    report = future.result()
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    report = {"passed": False, "gpu": gpu, "slot": row["slot"], "error": str(error)}
                results.append(report)
                if not report["passed"] and attempts[row["slot"]] < 3:
                    remaining.append(row)
            budget = capacity() if remaining else {}
            ram = available_ram()
            for gpu in args.gpus:
                free, load = budget.get(gpu, (0, 100))
                if not remaining or len(running) >= 2 or ram < 23:
                    break
                if gpu in running or free < 19500 or load > 65:
                    continue
                row = remaining.pop(0)
                slot = row["slot"]
                source = CLEAN / f"episode_{slot:03d}"
                prefix = f"episode_{slot:03d}_try_"
                prior = sorted(directory.glob(prefix + "*"))
                trial = int(prior[-1].name.rsplit("_",1)[1]) + 1 if prior else 0
                attempts[slot] = attempts.get(slot, 0) + 1
                future = pool.submit(replay, source, gpu, directory / (prefix + f"{trial:02d}"))
                running[gpu] = (row, future)
                ram -= 12
            write_json(directory / "audit.json",
                       {"running": [row["slot"] for row,_ in running.values()], "attempts": results,
                        "target_slots": [row["slot"] for row in targets],
                        "passed": sum(x["passed"] for x in results) == len(targets)})
            if remaining or running:
                time.sleep(8)
    return 0 if sum(x["passed"] for x in results) == len(targets) else 1

if __name__ == "__main__":
    raise SystemExit(main())
