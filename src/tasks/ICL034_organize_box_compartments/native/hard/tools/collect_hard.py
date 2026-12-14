"""Detached, restartable collection of fixed Hard lighting and clutter slots."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "reports/attempts"
OUTPUT = ROOT.parents[1] / "datasets/hard"
STATE = ROOT / "reports/collection.json"
MAX_RUNTIME = 40 * 60
REQUIRED = ("video.mp4", "video_left_wrist.mp4", "video_right_wrist.mp4", "video_left_front.mp4",
            "video_right_front.mp4", "joint.parquet", "ee_pose.parquet", "ee_delta.parquet", "action.parquet",
            "camera_pose.parquet", "depth.parquet", "source_layout.json", "seed.json", "scene_profile.json",
            "commands.jsonl", "video_frames.jsonl", "physics_trace.jsonl", "asset_hashes.json", "hard_scene.json",
            "hard_scene_overrides.usda", "hard_render_quality.json", "head_semantic_masks.npz",
            "head_semantic_labels.json", "distractor_catalog.json", "table_height_check.json", "result.json", "exit_code.json")


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def check(path, slot):
    r = read(path / "result.json", {})
    e = read(path / "exit_code.json", {})
    seed = read(path / "seed.json", {})
    hard = read(path / "hard_scene.json", {})
    return (e.get("process_exit_code") == 0 and seed.get("hard_slot") == slot
            and r.get("mode") == "replay" and r.get("success") and r.get("hard_quality_passed")
            and r.get("same_terminal_state_as_clean_plan") and r.get("same_command_stream_as_clean_plan")
            and r.get("modalities", {}).get("passed") and hard.get("status") == "applied"
            and all((path / f).is_file() and (path / f).stat().st_size for f in REQUIRED))


def resources():
    free = {}
    try:
        output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                          "--format=csv,noheader,nounits"], timeout=10, text=True)
        free = {int(i): int(n) for i, n in (row.split(",") for row in output.splitlines())}
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    mem = next(line for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    return free, int(mem.split()[1]) / 1024 ** 2


def slot_free(gpu, lane):
    lock = ROOT / f"cache/gpu{gpu}_slot{lane}/active.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def start(gpu, lane, slot, trial):
    seed = 3404000 + slot * 10000 + trial
    out = RUNS / f"slot{slot:03}_try{trial:04}_gpu{gpu}_{lane}"
    out.mkdir()
    cmd = ["bash", str(ROOT / "tools/run.sh"), str(gpu), str(lane), str(ROOT / "tools/scene.py"),
           "--mode", "replay", "--hard-slot", str(slot), "--gpu", str(gpu), "--seed", str(seed),
           "--output", str(out)]
    with (out / "run.log").open("ab") as log:
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write(out / "launch.json", {"pid": process.pid, "gpu": gpu, "lane": lane, "seed": seed, "slot": slot})
    return {"slot": slot, "pid": process.pid, "path": str(out), "process": process, "start": time.monotonic()}


def publish(source, slot):
    dest = OUTPUT / f"episode_{slot:03}"
    temp = dest.with_name("." + dest.name + ".partial")
    temp.mkdir(exist_ok=True)
    for file in source.iterdir():
        if file.is_file() and file.suffix in (".json", ".jsonl", ".jpg", ".mp4", ".parquet", ".usda", ".npz"):
            link = temp / file.name
            if not link.exists():
                os.link(file, link)
            elif not os.path.samefile(file, link):
                raise RuntimeError(f"Partial publication differs: {link}")
    temp.rename(dest)


def collect(cards, pilots):
    RUNS.mkdir(exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = ROOT / "reports/pilot_collection.json" if pilots else STATE
    wanted = set(pilots or range(75))
    accepted = {}
    next_trial = {s: 0 for s in wanted}
    active = {}
    cooldown = {}
    paused = False

    def stop(*_):
        nonlocal paused
        paused = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    for slot in wanted:
        dest = OUTPUT / f"episode_{slot:03}"
        if dest.exists():
            if not check(dest, slot):
                raise ValueError(f"Published Hard episode fails validation: {dest}")
            accepted[slot] = str(dest)
    for folder in sorted(RUNS.glob("slot*")):
        key, attempt, *_ = folder.name.split("_")
        slot = int(key[4:])
        launch = read(folder / "launch.json", {})
        if not (folder / "exit_code.json").exists() and launch:
            proc = Path(f"/proc/{launch['pid']}/cmdline")
            try:
                if str(folder).encode() in proc.read_bytes():
                    raise RuntimeError(f"Prior worker still active: {folder}")
            except FileNotFoundError:
                pass
        if slot not in wanted:
            continue
        next_trial[slot] = max(next_trial[slot], int(attempt[3:]) + 1)
        if slot not in accepted and check(folder, slot):
            if not pilots:
                publish(folder, slot)
            accepted[slot] = str(folder if pilots else OUTPUT / f"episode_{slot:03}")

    def state(name):
        write(report, {"status": name, "pid": os.getpid(), "accepted": len(accepted), "target": len(wanted),
                       "episodes": accepted, "active": [{k: v for k, v in row.items() if k not in ("process", "start")}
                                                         | {"gpu": card, "lane": lane}
                                                         for (card, lane), row in active.items()]})

    while len(accepted) < len(wanted) or active:
        now = time.monotonic()
        for key, job in list(active.items()):
            code = job["process"].poll()
            if code is None and now - job["start"] > MAX_RUNTIME:
                os.killpg(job["pid"], signal.SIGKILL)
                code = job["process"].wait()
            if code is None:
                continue
            path, slot = Path(job["path"]), job["slot"]
            write(path / "exit_code.json", {"process_exit_code": code, "elapsed_s": now - job["start"]})
            del active[key]
            if check(path, slot):
                if not pilots:
                    publish(path, slot)
                accepted[slot] = str(path if pilots else OUTPUT / f"episode_{slot:03}")
            else:
                cooldown[key] = now + (30 if not (path / "result.json").is_file() else 5)
        if paused and not active:
            state("stopped")
            return 1
        if len(accepted) == len(wanted):
            break
        if not paused:
            free, ram = resources()
            in_progress = {job["slot"] for job in active.values()}
            available = []
            for slot in wanted - accepted.keys() - in_progress:
                candidates = read(ROOT / f"reports/preflight/slot{slot:03}.json")
                if not candidates:
                    continue
                future = [row["trial"] for row in candidates["candidates"] if row["trial"] >= next_trial[slot]]
                trial = future[0] if future else next_trial[slot]
                available.append((slot, trial))
            slots = iter(sorted(available, key=lambda row: (next_trial[row[0]], row[0])))
            for lane in range(2):
                for gpu in sorted(cards, key=lambda card: free.get(card, 0), reverse=True):
                    key = (gpu, lane)
                    if (key in active or cooldown.get(key, 0) > now or free.get(gpu, 0) < 13_000 or ram < 35
                            or shutil.disk_usage(ROOT).free < 30 * 1024 ** 3 or not slot_free(gpu, lane)):
                        continue
                    candidate = next(slots, None)
                    if candidate is None:
                        break
                    slot, trial = candidate
                    active[key] = start(gpu, lane, slot, trial)
                    next_trial[slot] = trial + 1
                    free[gpu] -= 13_000
                    ram -= 9
        state("collecting" if active else "waiting_resources")
        time.sleep(8)
    state("complete")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--pilot", type=int, nargs="+")
    args = p.parse_args()
    if not 1 <= len(set(args.gpus)) == len(args.gpus) <= 4 or any(not 0 <= g <= 7 for g in args.gpus):
        p.error("Select at most four unique physical GPUs")
    if args.pilot and any(not 0 <= slot < 75 for slot in args.pilot):
        p.error("Hard pilot slots must be between 0 and 74")
    if not args.pilot and not (ROOT / "reports/stability_gate.json").is_file():
        p.error("Complete Hard smoke and motion pilot verification first")
    with (ROOT / "cache/collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(collect(args.gpus, args.pilot))
