"""Replace the single ICL012 resident after a verified renderer configuration fix."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

TASK = Path(__file__).resolve().parent.parent
RUNTIME = TASK / "runtime"
COORDINATION = Path("/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination")
RESERVATION = COORDINATION / "resources/reservations/icl012_pilot.json"
OWNER = COORDINATION / "claims/ICL012/owner.json"
EXPECTED_OLD_PID = int(sys.argv[1]) if len(sys.argv) > 1 else None


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, payload):
    path = Path(path)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    os.replace(temp, path)


def identity(pid):
    fields = (Path("/proc") / str(pid) / "stat").read_text().split()
    return {"pid": int(pid), "state": fields[2], "start_ticks": fields[21]}


def resident_command(pid):
    return b"/code/resident.py" in (Path("/proc") / str(pid) / "cmdline").read_bytes()


def same_process(pid, start_ticks):
    try:
        current = identity(pid)
        return current["start_ticks"] == str(start_ticks) and current["state"] not in ("Z", "X")
    except (OSError, IndexError):
        return False


def wait_for(predicate, seconds, label):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(1)
    raise TimeoutError(label)


def main():
    client_lock = (RUNTIME / "client.lock").open("a")
    fcntl.flock(client_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (RUNTIME / "command.json").exists():
        raise RuntimeError("Pending resident command; refusing restart")

    ready_path = RUNTIME / "worker.json"
    reservation = read(RESERVATION)
    owner = read(OWNER)
    if reservation.get("task_id") != "ICL012":
        raise RuntimeError("Unexpected ICL012 resource reservation state")
    if owner.get("claim_id") != reservation.get("claim_id"):
        raise RuntimeError("Owner and GPU reservation claims differ")

    restart_record = RUNTIME / "render_resident_restart.json"
    if reservation.get("status") == "running":
        old = read(ready_path)
        old_pid = int(old["pid"])
        old_ticks = str(old["start_ticks"])
        if EXPECTED_OLD_PID is not None and old_pid != EXPECTED_OLD_PID:
            raise RuntimeError(f"Resident changed: expected {EXPECTED_OLD_PID}, found {old_pid}")
        if not same_process(old_pid, old_ticks) or not resident_command(old_pid):
            raise RuntimeError("Resident identity does not match its ready receipt")
        if int(reservation.get("pid") or -1) != old_pid:
            raise RuntimeError("Resource reservation does not own the current resident")
        heartbeat = read(RUNTIME / "heartbeat.json")
        if heartbeat.get("capture"):
            raise RuntimeError("Active capture; refusing restart")

        stopped_marker = RUNTIME / f"worker.json.stopped_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        ready_path.rename(stopped_marker)
        now = time.time()
        reservation.update(
            status="restarting",
            pid=None,
            processes=[],
            restart_reason="Disable Fabric: X5 Franka renderer uses PhysX-to-USD because native CPU articulation visuals are omitted with Fabric.",
            restart_previous_identity={"pid": old_pid, "start_ticks": old_ticks},
            restart_started_at=now,
        )
        atomic(RESERVATION, reservation)
        atomic(restart_record, {
            "phase": "stopping_old_resident",
            "old_identity": {"pid": old_pid, "start_ticks": old_ticks},
            "old_ready_receipt": old,
            "old_ready_marker_archive": str(stopped_marker),
            "heartbeat": heartbeat,
            "reason": reservation["restart_reason"],
            "time": now,
        })

        os.kill(old_pid, signal.SIGTERM)
        try:
            wait_for(lambda: not same_process(old_pid, old_ticks), 10, "Old ICL012 resident did not stop after SIGTERM")
        except TimeoutError:
            os.kill(old_pid, signal.SIGINT)
            wait_for(lambda: not same_process(old_pid, old_ticks), 30, "Old ICL012 resident did not stop after SIGINT")
    elif reservation.get("status") == "restarting":
        restart = read(restart_record)
        old = restart["old_ready_receipt"]
        old_pid = int(restart["old_identity"]["pid"])
        old_ticks = str(restart["old_identity"]["start_ticks"])
        stopped_marker = Path(restart["old_ready_marker_archive"])
        if ready_path.exists() or same_process(old_pid, old_ticks):
            raise RuntimeError("Restart continuation found a live or unarchived old resident")
        if not stopped_marker.is_file():
            raise RuntimeError("Archived old resident receipt is missing")
    else:
        raise RuntimeError("Unexpected ICL012 resource reservation state")

    children = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            fields = (proc / "stat").read_text().split()
            if int(fields[3]) == old_pid and fields[2] not in ("Z", "X"):
                children.append(int(proc.name))
        except (OSError, ValueError, IndexError):
            continue
    if children:
        raise RuntimeError(f"Old resident left live children: {children}")

    env = os.environ.copy()
    env["ICL012_GPU"] = str(reservation["gpu_index"])
    log = (RUNTIME / "worker.log").open("ab", buffering=0)
    process = subprocess.Popen(
        ["bash", str(TASK / "code/start.sh")],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    new_pid = process.pid
    atomic(restart_record, {
        "phase": "starting_new_resident",
        "old_identity": {"pid": old_pid, "start_ticks": old_ticks},
        "new_pid": new_pid,
        "gpu_index": reservation["gpu_index"],
        "time": time.time(),
    })

    def is_ready():
        if process.poll() is not None:
            raise RuntimeError(f"Resident launcher exited with {process.returncode}")
        if not ready_path.exists():
            return False
        receipt = read(ready_path)
        return int(receipt.get("pid", -1)) == new_pid and receipt.get("status") == "ready"

    wait_for(is_ready, 300, "New resident did not publish a ready receipt")
    new_ready = read(ready_path)
    if new_ready.get("poisoned"):
        raise RuntimeError("New resident reports a poisoned GPU context")
    if not same_process(new_pid, new_ready["start_ticks"]) or not resident_command(new_pid):
        raise RuntimeError("New resident identity does not match its ready receipt")

    reservation.update(
        status="running",
        pid=new_pid,
        processes=[{"pid": new_pid, "start_ticks": str(new_ready["start_ticks"])}],
        restarted_at=time.time(),
        render_transport="physx_usd",
    )
    atomic(RESERVATION, reservation)
    owner.update(
        worker_pid=new_pid,
        worker_start_ticks=str(new_ready["start_ticks"]),
        updated_at=time.time(),
        phase="render_replay_qualification",
        note="Single resident restarted with X5-compatible PhysX/USD renderer after visual omission diagnosis.",
    )
    atomic(OWNER, owner)
    receipt = {
        "phase": "ready",
        "old_identity": {"pid": old_pid, "start_ticks": old_ticks},
        "new_identity": new_ready,
        "gpu_index": reservation["gpu_index"],
        "configuration": "physx_usd",
        "time": time.time(),
    }
    atomic(restart_record, receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
