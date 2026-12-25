"""Resume clean collection with four GPU admission, real exit evidence and atomic publication."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
ATTEMPTS = ROOT / "reports/attempts"
OUTPUT = ROOT / "datasets/clean_final"
STATE = ROOT / "reports/collection.json"
MIN_GPU_MIB = 14_000
HOST_HEADROOM_GIB = 24
HOST_PER_WORKER_GIB = 10
TIMEOUT = 40 * 60
MODALITIES = (
    "video.mp4", "video_left_wrist.mp4", "video_right_wrist.mp4",
    "video_left_front.mp4", "video_right_front.mp4", "depth.parquet",
    "joint.parquet", "ee_pose.parquet", "ee_delta.parquet",
    "source_layout.json", "seed.json", "result.json", "scene_profile.json",
    "commands.jsonl", "video_frames.jsonl", "asset_hashes.json", "exit_code.json",
)


def load(path, fallback=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def check(run):
    result = load(run / "result.json", {})
    seed = load(run / "seed.json", {})
    exit_row = load(run / "exit_code.json", {})
    return (
        isinstance(seed.get("seed"), int) and result.get("mode") == "expert"
        and result.get("success") is True and result.get("strict_success") is True
        and len(result.get("final_frames", [])) >= 8
        and result.get("modalities", {}).get("passed") is True
        and exit_row.get("process_exit_code") == 0 and not exit_row.get("runtime_fatal_errors")
        and all((run / name).is_file() and (run / name).stat().st_size > 0 for name in MODALITIES)
    )


def memory_available():
    with open("/proc/meminfo") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    raise RuntimeError("Cannot read available host RAM")


def worker_rss_gib(pid):
    pending = [pid]
    seen = set()
    rss_kib = 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        proc = Path(f"/proc/{current}")
        try:
            for row in (proc / "status").read_text().splitlines():
                if row.startswith("VmRSS:"):
                    rss_kib += int(row.split()[1])
                    break
            pending.extend(map(int, (proc / f"task/{current}/children").read_text().split()))
        except (OSError, ValueError):
            continue
    return rss_kib / 1024**2


def gpu_memory():
    command = ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]
    return dict(tuple(map(int, row.split(","))) for row in
                subprocess.check_output(command, text=True, timeout=10).splitlines())


def start(gpu, slot, seed):
    attempt = ATTEMPTS / (f"seed_{seed:08d}_gpu{gpu}_slot{slot}_" + str(time.time_ns()))
    attempt.mkdir()
    command = ["bash", str(ROOT / "tools/run.sh"), str(gpu), str(slot), str(ROOT / "tools/scene.py"),
               "--mode", "expert", "--gpu", str(gpu), "--seed", str(seed), "--output", str(attempt)]
    with (attempt / "run.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    launched = time.monotonic()
    save(attempt / "launch.json", {"pid": process.pid, "seed": seed, "gpu": gpu, "slot": slot, "command": command})
    return {"attempt": attempt, "process": process, "start": launched, "seed": seed, "gpu": gpu, "slot": slot}


def finish(job, code):
    fatal = ("PhysX ABORT", "failed to allocate GPU memory", "CUDA_ERROR_DEVICE_LOST",
             "No device could be created")
    log = job["attempt"] / "run.log"
    evidence = []
    with log.open(errors="replace") as stream:
        for row in stream:
            if any(marker in row for marker in fatal):
                evidence.append(row.strip()[:800])
                if len(evidence) == 8:
                    break
    save(job["attempt"] / "exit_code.json", {
        "process_exit_code": code, "elapsed_s": time.monotonic() - job["start"], "runtime_fatal_errors": evidence,
    })


def publish(run, index):
    destination = OUTPUT / f"episode_{index:03d}"
    staging = OUTPUT / f".episode_{index:03d}.partial"
    staging.mkdir(exist_ok=True)
    for path in run.iterdir():
        if path.is_file() and path.suffix in {".json", ".jsonl", ".mp4", ".parquet", ".jpg"}:
            target = staging / path.name
            if not target.exists():
                os.link(path, target)
            elif not os.path.samefile(path, target):
                raise RuntimeError(f"Interrupted publication has different bytes at {target}")
    staging.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--slots-per-gpu", type=int, default=1)
    parser.add_argument("--pilot", action="store_true", help="Measure candidate success on ten distinct layouts")
    args = parser.parse_args()
    gpus = list(dict.fromkeys(args.gpus))
    if not 1 <= len(gpus) <= 4 or args.slots_per_gpu not in (1, 2):
        parser.error("Select up to four GPUs and up to two independent slots per GPU")
    ATTEMPTS.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    lock = (ROOT / "cache/collector.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # A crashed supervisor may leave detached children. Match argv to this task
    # before treating a reused PID as a worker.
    for old_attempt in ATTEMPTS.iterdir():
        row = load(old_attempt / "launch.json", {})
        if not row or (old_attempt / "exit_code.json").exists():
            continue
        try:
            argv = Path(f"/proc/{row['pid']}/cmdline").read_bytes()
            if str(old_attempt).encode() in argv:
                raise RuntimeError(f"Old worker still active for {old_attempt}; leave it to finish before restarting")
        except FileNotFoundError:
            pass
    pilot = load(ROOT / "reports/stability_gate.json", {})
    if not args.pilot and not pilot.get("passed"):
        raise RuntimeError("Clean stability gate has no passing evidence")
    target = 10 if args.pilot else 75
    state_path = ROOT / "reports/pilot_collection.json" if args.pilot else STATE
    quota = Counter(i % 4 for i in range(target))
    accepted = {}
    styles = Counter()
    for entry in ([] if args.pilot else sorted(OUTPUT.glob("episode_*"))):
        if not check(entry):
            raise RuntimeError(f"Published episode fails acceptance: {entry}")
        seed_row = load(entry / "seed.json")
        seed = seed_row["seed"]
        layout_hash = seed_row["source_layout_sha256"]
        if seed in accepted or any(row["layout_sha256"] == layout_hash for row in accepted.values()):
            raise RuntimeError(f"Duplicate episode: {entry}")
        accepted[seed] = {"path": str(entry), "layout_sha256": layout_hash}
        styles[seed % 4] += 1
    accepted_sources = [Path(name) for name in pilot.get("sources", [])]
    manual = sorted((ROOT / "reports").glob("pilot_tabs_*")) if args.pilot else []
    accepted_sources += manual
    for source in accepted_sources + sorted(ATTEMPTS.iterdir()):
        source.resolve().relative_to(ROOT)
        if not check(source):
            continue
        seed_row = load(source / "seed.json")
        seed = seed_row["seed"]
        layout_hash = seed_row["source_layout_sha256"]
        if (seed in accepted or styles[seed % 4] >= quota[seed % 4]
                or any(row["layout_sha256"] == layout_hash for row in accepted.values())):
            continue
        entry = source if args.pilot else publish(source, len(accepted))
        accepted[seed] = {"path": str(entry), "layout_sha256": layout_hash}
        styles[seed % 4] += 1
    used = set(accepted)
    used.update(row["seed"] for entry in ATTEMPTS.iterdir()
                if (row := load(entry / "launch.json", {})))
    used.update(int(path.name.split("_")[2]) for path in manual)
    pending_manual = {path for path in manual if not (path / "exit_code.json").is_file()}
    active = {}
    failures = 0
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def report(status):
        save(state_path, {"status": status, "pid": os.getpid(), "accepted": len(accepted), "target": target,
                     "layouts_per_style": dict(styles), "consecutive_failures": failures,
                     "active": [{k: str(v) if isinstance(v, Path) else v for k, v in j.items()
                                 if k not in ("process", "start")} | {"pid": j["process"].pid}
                                for j in active.values()],
                     "episodes": accepted})

    try:
        while len(accepted) < target or active:
            for source in sorted(pending_manual):
                if not (source / "exit_code.json").is_file():
                    continue
                pending_manual.remove(source)
                if not check(source):
                    continue
                seed_row = load(source / "seed.json")
                seed = seed_row["seed"]
                style = seed % 4
                inflight = sum(job["seed"] % 4 == style for job in active.values())
                if seed not in accepted and styles[style] + inflight < quota[style]:
                    accepted[seed] = {"path": str(source), "layout_sha256": seed_row["source_layout_sha256"]}
                    styles[style] += 1
            for key, job in list(active.items()):
                process = job["process"]
                code = process.poll()
                if code is None and time.monotonic() - job["start"] > TIMEOUT:
                    os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait()
                if code is None:
                    continue
                finish(job, code)
                del active[key]
                if check(job["attempt"]):
                    seed = job["seed"]
                    seed_row = load(job["attempt"] / "seed.json")
                    layout_hash = seed_row["source_layout_sha256"]
                    if not any(row["layout_sha256"] == layout_hash for row in accepted.values()):
                        entry = job["attempt"] if args.pilot else publish(job["attempt"], len(accepted))
                        accepted[seed] = {"path": str(entry), "layout_sha256": layout_hash}
                        styles[seed % 4] += 1
                    failures = 0
                else:
                    failures += 1
            if failures >= 12:
                stop = True
            if stop and not active:
                report("needs_diagnosis" if failures >= 12 else "stopped")
                return 1
            if len(accepted) >= target:
                break
            if not stop:
                try:
                    free = gpu_memory()
                except (OSError, subprocess.SubprocessError):
                    free = {}
                in_flight = Counter(job["seed"] % 4 for job in active.values())
                in_flight.update(int(path.name.split("_")[2]) % 4 for path in pending_manual)
                manual_slots = set()
                for path in pending_manual:
                    worker = load(path / "manual_worker.json", {})
                    if not worker:
                        gpu_info = load(path / "gpu.json", {})
                        if gpu_info:
                            worker = {"gpu": gpu_info["physical_gpu"], "slot": 1}
                    if worker:
                        manual_slots.add((worker["gpu"], worker["slot"]))
                reserved_host = sum(max(0., HOST_PER_WORKER_GIB - worker_rss_gib(job["process"].pid))
                                    for job in active.values())
                for slot in range(args.slots_per_gpu):
                    for gpu in sorted(gpus, key=lambda card: free.get(card, 0), reverse=True):
                        key = (gpu, slot)
                        if (key in active or key in manual_slots or free.get(gpu, 0) < MIN_GPU_MIB
                                or memory_available() < HOST_HEADROOM_GIB + reserved_host + HOST_PER_WORKER_GIB
                                or shutil.disk_usage(ROOT).free < 35 * 1024**3):
                            continue
                        needed = [style for style in quota if styles[style] + in_flight[style] < quota[style]]
                        if not needed:
                            break
                        style = min(needed, key=lambda item: styles[item] + in_flight[item])
                        seed = next(value for value in range(34000 + style, 1000000, 4) if value not in used)
                        active[key] = start(gpu, slot, seed)
                        used.add(seed)
                        reserved_host += HOST_PER_WORKER_GIB
                        in_flight[style] += 1
                        free[gpu] -= MIN_GPU_MIB
            report("collecting" if active else "waiting_resources")
            time.sleep(10)
        if len(accepted) != target or styles != quota:
            report("incomplete")
            return 1
        report("complete")
        return 0
    finally:
        for job in active.values():
            process = job["process"]
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)


if __name__ == "__main__":
    sys.exit(main())
