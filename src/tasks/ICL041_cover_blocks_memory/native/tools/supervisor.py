"""Resumable background collection with separate attempt directories."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path
from statistics import median
import math
import re
import shutil
import signal
import subprocess
import time

from collect import ROOT, write_json
from validate import diversity, episode, read

HARD = os.environ.get("ICL041_HARD") == "1"
FAST = HARD or os.environ.get("ICL041_FAST_CLEAN") == "1"
REPORTS = ROOT / ("reports/hard" if HARD else "reports/fast_clean" if FAST else "reports")
ATTEMPTS = REPORTS / "attempts"
BASELINE_CLEAN = ROOT / "datasets/clean_final"
ACCELERATED_CLEAN = ROOT / "datasets/clean"
CLEAN = ROOT / "datasets/hard" if HARD else ACCELERATED_CLEAN if FAST else BASELINE_CLEAN
STATE = REPORTS / "collection_status.json"
HOLDS = REPORTS / "held_slots.json"
TARGET = 75
INFRA_PATTERNS = (
    "failed to create any gpu", "device lost", "error_device_lost", "cuda error", "out of memory",
    "segmentation fault", "illegal memory access", "invalid gpu",
)

def capacity():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=12,
    )
    return {gpu: (free, utilization) for gpu, free, utilization in
            (map(int, line.split(",")) for line in rows.splitlines())}

def available_ram():
    value = re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(), re.MULTILINE)
    return int(value[1]) / 1024**2

def manual_gpus():
    occupied = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc / "cmdline").read_bytes().decode().split("\0")
            if "tools/collect.py" not in args or "--gpu" not in args or "--output" not in args:
                continue
            output = args[args.index("--output")+1]
            if output.startswith(str(ATTEMPTS) + "/") or not output.startswith(("reports/", str(ROOT))):
                continue
            if (proc / "cwd").resolve() == ROOT:
                occupied.add(int(args[args.index("--gpu")+1]))
        except (OSError, ValueError, IndexError):
            continue
    return occupied

def renderer_lost(directory):
    with (directory / "run.log").open("rb") as log:
        length = log.seek(0, 2)
        log.seek(max(0, length - 12000))
        recent = log.read().lower()
    return b"error_device_lost" in recent or b"vk_error_device_lost" in recent


def accepted_rows():
    rows = {}
    for directory in CLEAN.glob("episode_*"):
        row = read(directory / "acceptance.json")
        if int(directory.name.split("_")[-1]) != row["slot"]:
            raise ValueError(f"Wrong acceptance directory: {directory}")
        rows[row["slot"]] = row
    return rows

def reconcile(rows):
    """Recover finished attempts left between validated write and atomic rename."""
    for directory in sorted(ATTEMPTS.glob("slot_*")):
        status = directory / "exit.json"
        if not status.exists() or read(status).get("code") != 0:
            continue
        slot = int(directory.name.split("_")[1])
        if slot in rows or (directory / "rejected.json").exists():
            continue
        accept(directory, rows)

def accept(directory, rows):
    try:
        row = episode(directory)
        if HARD:
            baseline_layout = read(ACCELERATED_CLEAN / f"episode_{row['slot']:03d}" / "layout.json")
            hard_layout = read(directory / "layout.json")
            if (row.get("dataset_split") not in {"train","eval"} or
                    baseline_layout["native"] != hard_layout["native"] or
                    baseline_layout["source"] != hard_layout["source"]):
                raise ValueError("Hard episode does not match its accelerated task layout")
        elif FAST:
            previous = BASELINE_CLEAN / f"episode_{row['slot']:03d}"
            baseline = read(previous / "acceptance.json")
            old_layout = read(previous / "layout.json")
            new_layout = read(directory / "layout.json")
            if old_layout["source"] != new_layout["source"] or old_layout["native"] != new_layout["native"]:
                raise ValueError("Fast collection must use the saved baseline layout")
            result = read(directory / "result.json")
            paths = [event for event in result["events"] if event["event"] == "retimed_path"]
            if (result.get("speed_profile") != "fast_clean" or
                    result["motion_duration_s"] > 47 or len(paths) != 48 or
                    sum(event["phase"] == "park" for event in paths) != 6 or
                    row["video_frames_per_camera"] > .80 * baseline["video_frames_per_camera"]):
                raise ValueError("Fast motion does not meet the recorded speed or trajectory contract")
            dt = result["physics_dt_s"]
            with (previous / "curobo_nominal_paths.jsonl").open() as log:
                original_parks = [len(entry["positions_rad"])
                                  for entry in map(json.loads, log) if entry["phase"] == "park"]
            reset_steps = sum(max(math.ceil(1.1/dt), n-1) + 1 + math.ceil(36/(240*dt))
                              for n in original_parks)
            reset_time = sum(event["duration_s"] + event["settle_s"] + dt
                             for event in paths if event["phase"] == "park")
            if len(original_parks) != 6 or reset_time > .78 * reset_steps * dt:
                raise ValueError("Return-to-home motion did not meet the speed contract")
            row.update(motion_duration_s=result["motion_duration_s"],
                       baseline_duration_s=baseline["video_frames_per_camera"]/30,
                       reset_duration_s=reset_time, baseline_reset_duration_s=reset_steps*dt,
                       speed_profile=result["speed_profile"])
        slot = row["slot"]
        if slot in rows or any(r["layout_sha256"] == row["layout_sha256"] for r in rows.values()):
            raise ValueError("Duplicate slot or layout")
    except Exception as error:
        write_json(directory / "rejected.json", {"error": str(error)})
        return
    write_json(directory / "acceptance.json", row)
    directory.rename(CLEAN / f"episode_{slot:03d}")
    rows[slot] = row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[7, 6, 0, 1])
    parser.add_argument("--workers-per-gpu", type=int, choices=(1, 2), default=2)
    parser.add_argument("--count", type=int, default=TARGET)
    parser.add_argument("--max-attempts", type=int, default=15)
    parser.add_argument("--min-free-gpu-mib", type=int, default=21000)
    parser.add_argument("--slot-offset", type=int, default=0)
    args = parser.parse_args()
    if (len(set(args.gpus)) != len(args.gpus) or not 1 <= len(args.gpus) <= 4
            or not 0 <= args.slot_offset < args.slot_offset + args.count <= TARGET):
        parser.error("Choose one to four distinct physical GPUs and a valid clean slot range")
    ATTEMPTS.mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "cache/supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if HARD:
        from hard import BATCH_SEED, LIMITS, asdict, pool
        from shared_runtime.hard_lighting import build_hard_lighting_schedule
        plan = dict(clutter_pool=pool(), lighting=build_hard_lighting_schedule(BATCH_SEED),
                    limits=asdict(LIMITS), table_application="native_solid_material", tabletop_z=.765)
        plan_file = REPORTS / "hard_batch_plan.json"
        if plan_file.exists() and read(plan_file) != plan:
            raise ValueError("Frozen Hard collection policy changed")
        write_json(plan_file,plan)
    rows = accepted_rows()
    reconcile(rows)
    slots = range(args.slot_offset, args.slot_offset + args.count)
    retries = defaultdict(int)
    for directory in ATTEMPTS.glob("slot_*"):
        _, slot, _, attempt = directory.name.split("_")
        retries[int(slot)] = max(retries[int(slot)], int(attempt) + 1)
    workers = {}
    cooldown = {}
    stop_requested = False
    def stop(_signal, _frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def progress(phase, **extra):
        write_json(STATE, dict(phase=phase, updated_at=time.time(), accepted=len(rows),
                               target=TARGET, workers={f"{gpu}:{worker_slot}": {"slot":v[0], "pid":v[1].pid,
                               "directory":str(v[2])} for (gpu,worker_slot),v in workers.items()}, **extra))
    def run_on(gpu, worker_slot, slot):
        attempt = retries[slot]
        retries[slot] += 1
        directory = ATTEMPTS / f"slot_{slot:03d}_try_{attempt:02d}"
        directory.mkdir()
        cmd = ["bash", "tools/run_isolated.sh", str(gpu), "tools/collect.py",
               "--slot", str(slot), "--attempt", str(attempt), "--output", str(directory)]
        if FAST:
            baseline = ACCELERATED_CLEAN if HARD else BASELINE_CLEAN
            cmd.extend(("--fast", "--replay", str(baseline / f"episode_{slot:03d}" / "layout.json")))
        if HARD:
            cmd.append("--hard")
        with (directory / "run.log").open("w") as logfile:
            process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=logfile, stderr=subprocess.STDOUT,
                                       env={**os.environ, "ICL041_WORKER_SLOT": str(worker_slot)})
        workers[gpu, worker_slot] = (slot, process, directory, time.monotonic())
    while True:
        rows.update(accepted_rows())
        for (gpu, worker_slot), (slot, process, directory, started) in list(workers.items()):
            code = process.poll()
            if code is None:
                if time.monotonic() - started > 1800 or renderer_lost(directory):
                    process.terminate()
                continue
            del workers[gpu, worker_slot]
            write_json(directory / "exit.json", {"code": code, "gpu": gpu, "worker_slot": worker_slot,
                                                  "duration_s": time.monotonic() - started})
            if code == 0:
                accept(directory, rows)
            else:
                logfile = (directory / "run.log").read_text(errors="replace")[-16000:].lower()
                if any(pattern in logfile for pattern in INFRA_PATTERNS):
                    cooldown[gpu] = time.monotonic() + 180
        pending = [slot for slot in slots if slot not in rows]
        if not pending:
            break
        if stop_requested or (REPORTS / "STOP_CLEAN").exists():
            progress("draining" if workers else "stopped")
            if not workers:
                return 0
        else:
            active_slots = {v[0] for v in workers.values()}
            held_slots = set(read(HOLDS)) if HOLDS.exists() else set()
            waiting = [slot for slot in pending
                       if slot not in active_slots and slot not in held_slots and retries[slot] < args.max_attempts]
            if not waiting and not workers and not (held_slots & set(pending)):
                progress("attempts_exhausted", remaining=pending)
                return 1
            try:
                budgets = capacity() if waiting else {}
            except (OSError, subprocess.SubprocessError):
                budgets = {}
            reserved = manual_gpus()
            ram = available_ram()
            disk_gib = shutil.disk_usage(ROOT).free / 1024**3
            for worker_slot in range(args.workers_per_gpu):
                for gpu in args.gpus:
                    free, utilization = budgets.get(gpu, (0, 100))
                    min_free = args.min_free_gpu_mib if worker_slot == 0 else args.min_free_gpu_mib + 6500
                    min_ram = 25 if worker_slot == 0 else 42
                    max_utilization = 65 if worker_slot == 0 else 45
                    primary_ready = (worker_slot == 0 or
                                     ((gpu, 0) in workers and time.monotonic() - workers[gpu, 0][3] > 75))
                    if (waiting and gpu not in reserved and (gpu, worker_slot) not in workers and primary_ready
                            and ram >= min_ram and disk_gib >= 45 and free >= min_free
                            and utilization <= max_utilization and time.monotonic() >= cooldown.get(gpu, 0)):
                        run_on(gpu, worker_slot, waiting.pop(0))
                        ram -= 14
                        budgets[gpu] = (free - 12000, utilization)
            progress("collecting" if workers else "waiting_resources",
                     remaining=pending, reserved_manual_gpus=sorted(reserved), held_slots=sorted(held_slots))
        time.sleep(5)
    if len(rows) == TARGET:
        ordered = [rows[slot] for slot in range(TARGET)]
        metrics = diversity(ordered)
        index = CLEAN / "DATASET_INDEX.jsonl"
        temp = index.with_suffix(".tmp")
        temp.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in ordered))
        temp.replace(index)
        audit = {"accepted": len(rows), "diversity": metrics, "total_videos": TARGET * 5,
                 "frames_per_camera": sum(row["video_frames_per_camera"] for row in ordered)}
        if HARD:
            from hard import BATCH_SEED, episode_split, hard_lighting_assignment
            split_counts = Counter(row["dataset_split"] for row in ordered)
            assert split_counts == {"train":50,"eval":25}
            assert all(row["lighting_color"] == hard_lighting_assignment(row["slot"],BATCH_SEED)["color_name"]
                       and row["dataset_split"] == episode_split(row["slot"]) for row in ordered)
            audit["hard"] = {
                "split_counts":dict(split_counts),
                "lighting_counts":dict(Counter(row["lighting_color"] for row in ordered)),
                "table_counts":dict(Counter(row["table_color"] for row in ordered)),
                "clutter_count_distribution":dict(Counter(len(row["clutter_ids"]) for row in ordered)),
                "minimum_clutter_coverage":min(row["clutter_coverage"] for row in ordered),
                "maximum_angular_gap_deg":max(row["surround"]["max_angular_gap_deg"] for row in ordered),
                "asset_occurrences":dict(Counter(asset for row in ordered for asset in row["clutter_ids"])),
            }
        elif FAST:
            audit["speed"] = {
                "median_baseline_s": median(row["baseline_duration_s"] for row in ordered),
                "median_fast_s": median(row["video_frames_per_camera"]/30 for row in ordered),
                "median_baseline_reset_s": median(row["baseline_reset_duration_s"] for row in ordered),
                "median_fast_reset_s": median(row["reset_duration_s"] for row in ordered),
                "slowest_fast_s": max(row["video_frames_per_camera"]/30 for row in ordered),
                "matched_baseline_layouts": len(ordered),
            }
        write_json(REPORTS / "clean_final_audit.json", audit)
    progress("complete" if len(rows) == TARGET else "pilot_complete")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
