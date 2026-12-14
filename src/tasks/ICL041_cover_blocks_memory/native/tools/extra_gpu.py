"""Use a measured spare GPU budget without interrupting the main collector."""
import argparse
from pathlib import Path
import subprocess
import time

from supervisor import (ROOT, CLEAN, BASELINE_CLEAN, FAST, HOLDS, REPORTS, STATE, accept, accepted_rows,
                        available_ram, capacity, read, write_json)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    if not FAST:
        parser.error("This supplemental worker is for the accelerated collection")
    attempts = REPORTS / "supplemental"
    attempts.mkdir(exist_ok=True)
    while True:
        state = read(STATE)
        if state["phase"] not in {"collecting", "waiting_resources"}:
            return
        free, utilization = capacity().get(args.gpu, (0, 100))
        in_flight = {value["slot"] for value in state["workers"].values()}
        gpu_busy = any(key.split(":", 1)[0] == str(args.gpu) for key in state["workers"])
        held = set(read(HOLDS))
        eligible = set(state["remaining"]) - in_flight - held
        if not eligible or gpu_busy or free < 19500 or utilization > 62 or available_ram() < 25:
            time.sleep(20)
            continue
        slot = max(eligible)
        write_json(HOLDS, sorted(held | {slot}))
        try:
            time.sleep(6)
            state = read(STATE)
            if state["phase"] not in {"collecting", "waiting_resources"}:
                continue
            if slot in accepted_rows() or any(value["slot"] == slot for value in state["workers"].values()):
                continue
            directory = attempts / f"slot_{slot:03d}_{time.time_ns()}"
            directory.mkdir()
            source = BASELINE_CLEAN / f"episode_{slot:03d}" / "layout.json"
            command = ["bash", "tools/run_isolated.sh", str(args.gpu), "tools/collect.py",
                       "--fast", "--replay", str(source), "--output", str(directory)]
            with (directory / "run.log").open("w") as log:
                process = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, timeout=1500)
            write_json(directory / "exit.json", {"code": process.returncode, "gpu": args.gpu})
            if process.returncode == 0:
                accept(directory, accepted_rows())
        except subprocess.SubprocessError as error:
            print(error, flush=True)
        finally:
            write_json(HOLDS, sorted(set(read(HOLDS)) - {slot}))
        if not (CLEAN / f"episode_{slot:03d}").exists():
            time.sleep(30)

if __name__ == "__main__":
    main()
