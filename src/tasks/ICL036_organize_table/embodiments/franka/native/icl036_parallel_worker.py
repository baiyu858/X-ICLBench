#!/usr/bin/env python3
import argparse
import copy
import datetime
import json
import os
import random
import shutil
import socket
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

TASK = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK))
import collect_native75 as collector


def read_json(path):
    return json.loads(Path(path).read_text())


@contextmanager
def manifest_lock(root):
    lock = root / ".manifest_lock"
    while True:
        try:
            lock.mkdir()
            (lock / "owner").write_text(f"{socket.gethostname()} {os.getpid()}\n")
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 120:
                    stale = root / f".manifest_lock.stale.{uuid.uuid4().hex}"
                    os.rename(lock, stale)
                    shutil.rmtree(stale, ignore_errors=True)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(.05)
    try:
        yield
    finally:
        shutil.rmtree(lock, ignore_errors=True)


def save_progress(root, plan):
    accepted = {name: sum(row["split"] == name and row["state"] == "accepted" for row in plan["episodes"]) for name in ("clean", "hard")}
    running = sum(row["state"] == "running" for row in plan["episodes"])
    failed = sum(row["state"] == "failed" for row in plan["episodes"])
    terminal = all(row["state"] in ("accepted", "failed") for row in plan["episodes"])
    state = "complete" if sum(accepted.values()) == 150 else "incomplete" if terminal else "running"
    if any(row["split"] == "clean" and row["state"] == "failed" for row in plan["episodes"]):
        state = "blocked_clean_failed"
    collector.write(root / "status.json", dict(state=state, accepted=accepted, total=150, running=running, failed=failed, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))


def clean_phase_complete(plan):
    clean_rows = [row for row in plan["episodes"] if row["split"] == "clean"]
    return len(clean_rows) == 75 and all(row["state"] == "accepted" for row in clean_rows)


def new_retry(root, row):
    if len(row["attempts"]) >= 12:
        row["state"] = "failed"
        row["failure_reason"] = "12 attempts exhausted"
        return
    previous = row["attempts"][-1]["specification"]
    attempt_no = len(row["attempts"]) + 1
    spec = copy.deepcopy(previous)
    spec["attempt"] = attempt_no
    spec["seed"] = int(previous["seed"]) + 1000003
    spec["retry_parent"] = attempt_no - 1
    spec["layout_settings"]["episode_seed"] = spec["seed"]
    if spec.get("randomization_profile") == "robodojo_organize_table":
        ranges = json.loads((TASK / "configs/robodojo_organize_table_randomization.json").read_text())["items"]
        rng = random.Random(spec["seed"])
        settings = spec["layout_settings"]
        for label, bounds in ranges.items():
            x_range = bounds.get("franka_x_m", bounds["x_m"])
            y_range = bounds.get("franka_y_m", bounds["y_m"])
            settings["positions_xy_m"][label] = [round(rng.uniform(*(x_range if axis == "x" else y_range)), 5) for axis in ("x", "y")]
            settings["initial_object_yaw_deg"][label] = round(rng.uniform(*bounds["yaw_deg"]), 5)
        fixture_ranges = json.loads((TASK / "configs/robodojo_organize_table_randomization.json").read_text())["fixture_ranges_m"]
        offsets = settings.get("fixture_offsets_xy_m", {})
        settings["fixture_positions_xy_m"] = {}
        for label, bounds in fixture_ranges.items():
            if label in ("drawer", "monitor"):
                continue
            offset = offsets.get(label, [0.0, 0.0])
            settings["fixture_positions_xy_m"][label] = [round(rng.uniform(*bounds[axis + "_m"]) + offset[index], 5) for index, axis in enumerate(("x", "y"))]
    spec_path = root / "specs" / f"{row['split']}_{row['episode_id']:03d}_attempt_{attempt_no:02d}.json"
    collector.write(spec_path, spec)
    row["attempts"].append(dict(spec=str(spec_path), specification=spec, state="pending", seed=spec["seed"]))
    row["state"] = "pending"


def move_old_attempt(worker_root, root, key, attempt):
    out = worker_root / "attempts" / f"{key}_attempt_{attempt['specification']['attempt']:02d}"
    closed = worker_root / "closed_failure_jobs"
    for record in closed.glob("*.json"):
        entry = read_json(record)
        if entry.get("output") == str(out) and entry.get("state") == "failed":
            entry["state"] = "archived"
            collector.write(record, entry)
            archived = worker_root / "closed_failure_archive"
            archived.mkdir(exist_ok=True)
            record.rename(archived / f"{record.stem}_{uuid.uuid4().hex}.json")
    if not out.exists():
        return
    collector.retain_failed_head_video(out)
    target = root / "failed_head" / key / f"attempt_{attempt['specification']['attempt']:02d}_{int(time.time())}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out), str(target))


def worker(root, gpu, poll_seconds, speed_factor, max_motion_seconds):
    root = root.resolve()
    claims = root / "claims"
    claims.mkdir(exist_ok=True)
    claim_path = None
    claim_stop = threading.Event()
    while True:
        with manifest_lock(root):
            plan = read_json(root / "plan.json")
            target = None
            hard_open = clean_phase_complete(plan)
            for row_candidate in plan["episodes"]:
                if row_candidate["state"] in ("accepted", "failed"):
                    continue
                if row_candidate["split"] == "hard" and not hard_open:
                    continue
                key_candidate = f"{row_candidate['split']}_{row_candidate['episode_id']:03d}"
                candidate = claims / key_candidate
                try:
                    candidate.mkdir()
                    claim_path = candidate
                    target = row_candidate
                    break
                except FileExistsError:
                    try:
                        if time.time() - candidate.stat().st_mtime > 180:
                            stale = claims / f"{key_candidate}.stale.{uuid.uuid4().hex}"
                            os.rename(candidate, stale)
                            shutil.rmtree(stale, ignore_errors=True)
                            candidate.mkdir()
                            claim_path = candidate
                            target = row_candidate
                            break
                    except FileNotFoundError:
                        continue
            if target is None and not hard_open and any(row["split"] == "clean" and row["state"] == "failed" for row in plan["episodes"]):
                save_progress(root, plan)
                return 1
            if target is None and all(row["state"] in ("accepted", "failed") for row in plan["episodes"]):
                save_progress(root, plan)
                return 0 if all(row["state"] == "accepted" for row in plan["episodes"]) else 1
            if target is not None:
                key = f"{target['split']}_{target['episode_id']:03d}"
                if all(attempt["state"] == "failed" for attempt in target["attempts"]):
                    new_retry(root, target)
                if target["state"] == "failed":
                    shutil.rmtree(claim_path, ignore_errors=True)
                    collector.write(root / "plan.json", plan)
                    save_progress(root, plan)
                    target = None
                    continue
                target["state"] = "running"
                target["worker"] = dict(host=socket.gethostname(), pid=os.getpid(), gpu=gpu, started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
                collector.write(root / "plan.json", plan)
                save_progress(root, plan)
                row = copy.deepcopy(target)
                break
        time.sleep(poll_seconds)

    def heartbeat():
        while not claim_stop.wait(20):
            try:
                os.utime(claim_path, None)
            except OSError:
                return

    (claim_path / "owner.json").write_text(json.dumps(dict(host=socket.gethostname(), pid=os.getpid(), gpu=gpu, started_at=time.time())))
    beat = threading.Thread(target=heartbeat, daemon=True)
    beat.start()
    key = f"{row['split']}_{row['episode_id']:03d}"
    worker_root = root / "workers" / key
    worker_root.mkdir(parents=True, exist_ok=True)
    for name in ("logs", "attempts"):
        (worker_root / name).mkdir(exist_ok=True)
    if (worker_root / "plan.json").exists():
        local_plan = read_json(worker_root / "plan.json")
        local_row = local_plan["episodes"][0]
        if local_row["state"] == "accepted":
            row = local_row
        else:
            for index, local_attempt in enumerate(local_row["attempts"]):
                if index < len(row["attempts"]) and local_attempt["state"] == "failed":
                    row["attempts"][index] = local_attempt
    else:
        local_plan = {k: copy.deepcopy(v) for k, v in plan.items() if k != "episodes"}
        local_plan["episodes"] = [copy.deepcopy(row)]
        collector.write(worker_root / "plan.json", local_plan)
        collector.write(worker_root / "status.json", dict(state="prepared", accepted={"clean": 0, "hard": 0}, total=1))
    if row["state"] != "accepted":
        for attempt in row["attempts"]:
            out = worker_root / "attempts" / f"{key}_attempt_{attempt['specification']['attempt']:02d}"
            if attempt["state"] == "failed" or (attempt["state"] == "pending" and out.exists()):
                move_old_attempt(worker_root, root, key, attempt)
        collector.write(worker_root / "plan.json", {**local_plan, "episodes": [row]})
        os.environ["ICL036_MOTION_SPEED_FACTOR"] = str(speed_factor)
        os.environ["ICL036_MAX_MOTION_SECONDS"] = str(max_motion_seconds)
        try:
            rc = collector.run(worker_root, gpu)
        except Exception as exc:
            with manifest_lock(root):
                current = read_json(root / "plan.json")
                target = next(item for item in current["episodes"] if item["split"] == row["split"] and item["episode_id"] == row["episode_id"])
                target["state"] = "pending"
                target["last_worker_error"] = f"{type(exc).__name__}: {exc}"
                collector.write(root / "plan.json", current)
                save_progress(root, current)
            claim_stop.set()
            shutil.rmtree(claim_path, ignore_errors=True)
            raise
        local_plan = read_json(worker_root / "plan.json")
        row = local_plan["episodes"][0]
        if rc == 75:
            for attempt in row["attempts"]:
                move_old_attempt(worker_root, root, key, attempt)

    with manifest_lock(root):
        plan = read_json(root / "plan.json")
        index = next(i for i, item in enumerate(plan["episodes"]) if item["split"] == row["split"] and item["episode_id"] == row["episode_id"])
        if row["state"] == "accepted":
            plan["episodes"][index] = row
        else:
            merged = row
            merged["state"] = "pending"
            if all(attempt["state"] == "failed" for attempt in merged["attempts"]):
                new_retry(root, merged)
            plan["episodes"][index] = merged
        collector.write(root / "plan.json", plan)
        save_progress(root, plan)
    claim_stop.set()
    shutil.rmtree(claim_path, ignore_errors=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("--speed-factor", type=float, default=1.5)
    parser.add_argument("--max-motion-seconds", type=float, default=45)
    args = parser.parse_args()
    return worker(args.root, args.gpu, args.poll_seconds, args.speed_factor, args.max_motion_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
