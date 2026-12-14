"""Collect exactly 75 replayable ICL016 clean episodes from human layouts."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
from queue import Queue
from time import sleep, time_ns

from gripper_visual import validate_housing_metadata
from validate_render import validate_render

ROOT = Path(__file__).resolve().parent
QUEUE = ROOT / "layouts/clean_queue.json"
RUN = ROOT / "clean_collection"
EPISODES = RUN / "episodes"
ATTEMPTS = ROOT / "reports/attempts"
STATUS = RUN / "status.json"
ASSET_MANIFEST = ROOT / "assets/manifest.json"
STATE_LOCK = threading.Lock()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def variants():
    result = [(0., 0.)]
    for radius in (.01, .02, .03, .04):
        for degree in range(0, 360, 45):
            result.append((radius * math.cos(math.radians(degree)),
                           radius * math.sin(math.radians(degree))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 3, 4])
    args = parser.parse_args()
    if not 1 <= len(args.gpus) <= 4 or len(set(args.gpus)) != len(args.gpus):
        parser.error("Provide one to four distinct GPU indices")
    layouts = json.loads(QUEUE.read_text())
    expected = {f"session_{index:03d}" for index in range(75)}
    preferred_right = {
        layout["human_reference"]["session_id"]:
            layout["layout"]["Rigid"]["icl016_body"][0]["default_pos"][0] >= 0.
        for layout in layouts
    }
    if len(layouts) != 75 or preferred_right.keys() != expected:
        raise ValueError("Clean queue must contain all 75 unique session layouts")
    EPISODES.mkdir(parents=True, exist_ok=True)
    ATTEMPTS.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    expected_assets = json.loads(ASSET_MANIFEST.read_text())
    completed = set()
    for name in expected:
        saved = EPISODES / name / "episode.json"
        if not saved.is_file():
            continue
        metadata = json.loads(saved.read_text())
        if metadata.get("asset_manifest") != expected_assets:
            raise ValueError(f"{name}: existing episode uses a different asset manifest")
        validate_housing_metadata(metadata)
        completed.add(name)
    previous = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    sessions = previous.get("sessions", {})
    for name, entry in sessions.items():
        if name not in completed and entry.get("status") == "running":
            entry["status"] = "queued_retry"
    pending = Queue()
    for session in sorted(expected - completed, key=lambda name: (name in sessions, name)):
        pending.put(session)
    state = dict(task_id="ICL016", profile="clean", status="running",
                 started_at=datetime.now(timezone.utc).isoformat(), target=75,
                 worker_gpus=args.gpus, passed=len(completed), sessions=sessions,
                 supervisor_pid=os.getpid())
    atomic_json(STATUS, state)
    shift_options = variants()

    def update(session, **changes):
        with STATE_LOCK:
            state["sessions"].setdefault(session, {}).update(changes)
            if changes["status"] == "passed":
                completed.add(session)
            state["passed"] = len(completed)
            atomic_json(STATUS, state)

    def worker(gpu):
        while True:
            session = pending.get()
            if session is None:
                return
            previous_attempt = sessions.get(session, {}).get("attempt", 0)
            attempt = previous_attempt + 1
            variant = previous_attempt % (2 * len(shift_options))
            shift = shift_options[variant // 2]
            right_arm = preferred_right[session] if variant % 2 == 0 else not preferred_right[session]
            target = EPISODES / session
            candidate = ATTEMPTS / f"{session}_gpu{gpu}_try{attempt:03d}_{time_ns()}"
            log = candidate.with_suffix(".log")
            command = [
                "bash", "run_native.sh", "scene.py", "--gpu", str(gpu),
                "--session", session, "--thread-pilot", "--turn-pilot", "--dataset",
                "--output", str(candidate), "--layout-shift", str(shift[0]), str(shift[1]),
            ]
            if right_arm:
                command.append("--right-arm")
            side = "right" if right_arm else "left"
            env = {**os.environ, "ICL016_CACHE_SLOT": f"gpu{gpu}_worker"}
            while shutil.disk_usage(ROOT).free < 3 * 1024**3:
                update(session, status="waiting_for_disk", gpu=gpu, attempt=previous_attempt)
                sleep(30)
            update(session, status="running", gpu=gpu, attempt=attempt,
                   layout_shift_xy_m=list(shift), holding_arm=side, last_log=str(log))
            try:
                with log.open("x") as stream:
                    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                          stderr=subprocess.STDOUT, start_new_session=True) as child:
                        try:
                            returncode = child.wait(timeout=1200)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                            raise
                failure = candidate / "failure.txt"
                if failure.exists():
                    raise ValueError(failure.read_text().splitlines()[-1][:500])
                metadata = json.loads((candidate / "episode.json").read_text())
                if not (returncode == 0 and metadata.get("success") is True
                        and metadata["dataset_validation"].get("passed") is True
                        and metadata["human_reference"]["session_id"] == session
                        and metadata["measured_cap_turn_degrees"] >= 240.
                        and metadata["cap_lift_m"] >= .034):
                    raise ValueError("Episode did not meet physical/data acceptance checks")
                if metadata.get("asset_manifest") != expected_assets:
                    raise ValueError("Episode uses a different asset manifest")
                validate_housing_metadata(metadata)
                metadata["render_validation"] = validate_render(candidate, metadata["camera_videos"])
                metadata["clean_collection"] = dict(
                    human_session_id=session, profile="clean", accepted_attempt=attempt,
                    layout_shift_xy_m=list(shift), holding_arm=side)
                atomic_json(candidate / "episode.json", metadata)
                candidate.rename(target)
                update(session, status="passed", episode=str(target), accepted_attempt=attempt)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                if not (candidate / "episode.json").exists():
                    for path in (*candidate.glob("*.mp4"), candidate / "depth.parquet"):
                        path.unlink(missing_ok=True)
                update(session, status="queued_retry", last_error=str(exc), failed_attempt=attempt)
                pending.put(session)
            finally:
                pending.task_done()

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
        workers = [executor.submit(worker, gpu) for gpu in args.gpus]
        pending.join()
        for _ in workers:
            pending.put(None)
        for future in workers:
            future.result()
    with STATE_LOCK:
        state["status"] = "completed" if len(completed) == 75 else "incomplete"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        state["passed"] = len(completed)
        state["pending_sessions"] = sorted(expected - completed)
        atomic_json(STATUS, state)
    if len(completed) != 75:
        raise RuntimeError(f"Only {len(completed)}/75 clean episodes passed")


if __name__ == "__main__":
    main()
