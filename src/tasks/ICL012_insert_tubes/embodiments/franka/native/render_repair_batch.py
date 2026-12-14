"""One repair pipeline: fetch metadata, render, validate, NAS verify, cleanup."""
import argparse
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

from client import execute
from guard import atomic, resources
from repair_source import cleanup, fetch
from storage_accounting import materialized

TASK = Path(__file__).resolve().parent.parent
REPORTS = TASK / "reports/render_repair"
COORDINATION = Path("/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination")


def admission():
    """Credit materialized reservations under the shared storage admission lock."""
    with (COORDINATION / "resources/admission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        res = resources()
        pending = 0
        accounts = []
        for path in (COORDINATION / "resources/reservations").glob("*.json"):
            row = json.loads(path.read_text())
            if row.get("task_id") == "ICL012" or row.get("host", row.get("hostname")) != socket.gethostname():
                continue
            if row.get("status") in ("released", "complete", "completed", "stopped"):
                continue
            for storage in row.get("storage", []):
                budget = int(storage.get("remaining_bytes", storage.get("reserved_bytes", 0)))
                if not budget:
                    continue
                stamp = row.get("created_unix", row.get("created_at", 0))
                credit = materialized(storage["path"], stamp)["allocated_bytes"] if isinstance(stamp, (int, float)) and stamp else 0
                unmaterialized = max(0, budget - credit)
                pending += unmaterialized
                accounts.append(dict(task=row.get("task_id"), reserved_bytes=budget, materialized_bytes=credit, pending_bytes=unmaterialized))
        allowed = (res["system"]["free_bytes"] >= 4 * 2**30
                   and res["data"]["free_bytes"] - pending >= 5 * 2**30 + 512 * 2**20
                   and res["fs"]["free_inodes"] >= 5000)
        audit = dict(time=time.time(), allowed=allowed, resources=res, other_pending_bytes=pending, accounts=accounts)
        atomic(REPORTS / "shared_disk_admission_audit.json", audit)
        if allowed:
            path = COORDINATION / "resources/reservations/icl012_pilot.json"
            reservation = json.loads(path.read_text())
            assert reservation["task_id"] == "ICL012"
            reservation.update(phase="serial_render_repair", episode_peak_budget_bytes=512 * 2**20,
                               storage=[dict(path=str(TASK), device=TASK.stat().st_dev,
                                             reserved_bytes=512 * 2**20, remaining_bytes=512 * 2**20)],
                               storage_admission=audit)
            atomic(path, reservation)
        return allowed


def snapshot(phase, case=None, **extra):
    receipts = [json.loads(p.read_text()) for p in (REPORTS / "nas_uploads").glob("*.json")]
    deliveries = [dict(case=r["source_episode"], nas_path=r["nas_path"], verified_unix=r["verified_unix"],
                       local_cleaned=r.get("local_cleanup", {}).get("completed", False))
                  for r in receipts if r["status"] == "verified"]
    state = dict(phase=phase, case=case, nas_verified_count=len(deliveries), remaining_count=150 - len(deliveries),
                 episodes=deliveries, resources=resources(), controller_pid=os.getpid(), updated_at=time.time(), **extra)
    atomic(REPORTS / "progress.json", state)
    return state


def offline(script, *args):
    p = subprocess.run(["bash", str(TASK / "code/usd_python.sh"), str(TASK / "code" / script), *map(str, args)],
                       capture_output=True, text=True, timeout=300)
    if p.returncode:
        raise RuntimeError(script + ": " + (p.stderr + p.stdout)[-5000:])
    return p.stdout


def one(case):
    started = time.monotonic()
    scene = json.loads((TASK / "inputs/franka" / case / "effective_scene.json").read_text())
    split, name = scene["output_relpath"].split("/")
    receipt = REPORTS / "nas_uploads" / (split + "_" + name + ".json")
    if receipt.exists():
        assert json.loads(receipt.read_text())["status"] == "verified"
        cleanup(split, name)
        return
    timing = {}
    local = TASK / split / name
    if not local.is_dir():
        # Recover a completed render rather than repeat GPU work.
        candidates = []
        for result_path in (TASK / "attempts").glob("render_synced_*/result.json"):
            result = json.loads(result_path.read_text())
            if result["source_episode"] == case and result["status"] == "repair_candidate":
                candidates.append(result_path.parent)
        assert len(candidates) <= 1, candidates
        if candidates:
            attempt = candidates[0]
            timing["render_recovered_existing"] = True
        else:
            res = resources()
            assert res["system"]["free_bytes"] >= 4 * 2**30 and res["data"]["free_bytes"] >= 5 * 2**30 + 512 * 2**20 and res["fs"]["free_inodes"] >= 5000, res
            snapshot("fetching_source", case)
            source, fetch_audit = fetch(case)
            timing["source_fetch_s"] = fetch_audit["elapsed_s"]
            atomic(TASK / "runtime/replay_request.json", dict(case=case, source=str(source),
                source_nas=fetch_audit["source_nas"], mode="synchronized_rgb_depth_camera_pose_playback"))
            before = set((TASK / "attempts").glob("render_synced_*"))
            snapshot("rendering", case)
            script = TASK / "code/render_replay_synced.py"
            tick = time.monotonic()
            response = execute(f"exec(compile(Path({str(script)!r}).read_text(), {str(script)!r}, 'exec'), globals())", timeout=1200)
            timing["render_command_s"] = time.monotonic() - tick
            atomic(REPORTS / ("render_receipt_" + split + "_" + name + ".json"), response)
            assert response["status"] == "ok", response
            created = set((TASK / "attempts").glob("render_synced_*")) - before
            assert len(created) == 1, list(created)
            attempt = created.pop()
        snapshot("validating", case, attempt=str(attempt))
        tick = time.monotonic()
        log = offline("finalize_render_repair.py", attempt)
        timing["validation_s"] = time.monotonic() - tick
        (TASK / "logs" / ("repair_validate_" + split + "_" + name + ".log")).write_text(log)
        assert local.is_dir()
    snapshot("uploading_and_verifying", case, timing=timing)
    tick = time.monotonic()
    with (TASK / "logs" / ("repair_upload_" + split + "_" + name + ".log")).open("w") as stream:
        p = subprocess.run([sys.executable, str(TASK / "code/nas_publish_render_repair.py"), split,
                            str(int(name.removeprefix("episode")))], stdout=stream, stderr=subprocess.STDOUT, timeout=7200)
    assert p.returncode == 0, "NAS publication failed: retain sole local payload"
    timing["upload_and_verify_s"] = time.monotonic() - tick
    snapshot("cleaning_verified_local", case)
    tick = time.monotonic()
    cleanup(split, name)
    timing["cleanup_s"] = time.monotonic() - tick
    timing["total_s"] = time.monotonic() - started
    timing["completed_unix"] = time.time()
    (REPORTS / "timing").mkdir(exist_ok=True)
    atomic(REPORTS / "timing" / (split + "_" + name + ".json"), timing)
    snapshot("episode_closed", case, timing=timing)
    print("REPAIR_DELIVERED", case, json.dumps(timing), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="*")
    args = parser.parse_args()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "nas_uploads").mkdir(exist_ok=True)
    with (TASK / "runtime/batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(pid=os.getpid(), start_ticks=Path("/proc/self/stat").read_text().split()[21],
                        status="running", created_unix=time.time())
        atomic(TASK / "runtime/render_repair_controller.json", identity)
        rows = json.loads((TASK / "inputs/franka/manifest.json").read_text())["records"]
        priority = ["clean/episode_072", "clean/episode_000", "hard/episode000"]
        cases = args.cases or priority + [row["case"] for row in rows if row["case"] not in priority]
        assert len(cases) == len(set(cases))
        try:
            for case in cases:
                if (TASK / "runtime/STOP_RENDER_REPAIR_AFTER_EPISODE").exists():
                    snapshot("stopped_at_episode_boundary", case)
                    return
                scene = json.loads((TASK / "inputs/franka" / case / "effective_scene.json").read_text())
                split, name = scene["output_relpath"].split("/")
                needs_new_render = not (TASK / split / name).exists() and not (REPORTS / "nas_uploads" / (split + "_" + name + ".json")).exists()
                while needs_new_render:
                    if admission():
                        break
                    snapshot("waiting_resource_admission", case)
                    time.sleep(30)
                one(case)
            snapshot("complete" if len(cases) == 150 else "selected_cases_complete")
        except BaseException as exc:
            previous = json.loads((REPORTS / "progress.json").read_text())
            snapshot("paused_on_error", previous.get("case"), failed_phase=previous["phase"],
                     error=repr(exc), traceback=traceback.format_exc())
            raise
        finally:
            atomic(TASK / "runtime/render_repair_controller.json", {**identity, "status": "exited", "exited_unix": time.time()})


if __name__ == "__main__":
    main()
