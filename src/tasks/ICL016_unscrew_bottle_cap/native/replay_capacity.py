"""Admit new ICL016 Isaac jobs within the host's RSS and GPU budgets."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "reports/replay_jobs"
WORKER_GIB = 9.5


def headroom(gpu):
    rows = subprocess.check_output(
        ["ps", "-U", str(os.getuid()), "-o", "rss=,comm=,args="], text=True).splitlines()
    user_gib = pending_gib = gpu_pending_mib = 0.
    for line in rows:
        rss, name, args = line.strip().split(maxsplit=2)
        rss_gib = int(rss) / 1048576
        user_gib += rss_gib
        fields = args.split()
        program = next((word for word in fields[1:] if not word.startswith("-")), "")
        if (name.startswith("python") and program in ("replay_capture.py", "physics_sources.py")
                and "--gpu" in fields and rss_gib < 5.):
            pending_gib += WORKER_GIB - rss_gib
            if fields[fields.index("--gpu") + 1] == str(gpu):
                gpu_pending_mib += 8192
    available = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    available_gib = int(available.split()[1]) / 1048576
    gpu_mib = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
                                           "--format=csv,noheader,nounits"], text=True).strip())
    # The host guard enforces a 100 GiB per-user RSS ceiling and a 25 GiB free-memory floor.
    eligible = (user_gib + pending_gib + WORKER_GIB <= 97.
                and available_gib - pending_gib - WORKER_GIB >= 30.
                and gpu_mib - gpu_pending_mib >= 9216)
    return eligible, f"UID RSS {user_gib:.1f} GiB, starts {pending_gib:.1f} GiB, host free {available_gib:.1f} GiB, GPU{gpu} free {gpu_mib} MiB"


def admit(gpu):
    JOBS.mkdir(exist_ok=True)
    path = JOBS / "replay_admission.lock"
    report_at = 0.
    while True:
        with path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            eligible, summary = headroom(gpu)
            lock.seek(0)
            previous = float(lock.read().strip() or 0.)
            if eligible and time.time() - previous >= 20.:
                lock.seek(0)
                lock.truncate()
                lock.write(str(time.time()))
                print(f"Admitted Isaac job: {summary}", flush=True)
                return
        if time.monotonic() >= report_at:
            print(f"Waiting to start Isaac job: {summary}", flush=True)
            report_at = time.monotonic() + 90.
        time.sleep(12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", type=int, required=True)
    admit(parser.parse_known_args()[0].gpu)
