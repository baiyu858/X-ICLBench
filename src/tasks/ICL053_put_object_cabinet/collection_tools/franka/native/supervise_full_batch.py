"""Resume ICL053 collection in order while enforcing the resource gate."""
import json
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from run_guard import TASK, RUNTIME, admission, atomic_json
from resident_client import execute


PHASES = [
    ("clean_full", "clean", None),
    ("hard_pilot", "hard", 1),
    ("hard_full", "hard", None),
]
STATE = RUNTIME / "supervisor_state.json"
LOG = RUNTIME / "supervisor.log"
WORKER_LOG = RUNTIME / "worker_batch.log"
INITIALIZED = RUNTIME / "initialized_worker.json"


def read_state():
    if STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except (OSError, ValueError):
            pass
    return {"phase_index": 0, "status": "starting"}


def worker_pid():
    try:
        pid = int(json.loads((RUNTIME / "worker.json").read_text())["pid"])
        # kill(pid, 0) also succeeds for zombies and recycled PIDs.
        status = Path(f"/proc/{pid}/status").read_text()
        state = next(line.split()[1] for line in status.splitlines()
                     if line.startswith("State:"))
        if state in ("Z", "X"):
            return None
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if str(TASK / "code/resident_worker.py").encode() not in command:
            return None
        return pid
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return None


def ensure_worker(log):
    pid = worker_pid()
    if pid is not None:
        return pid
    pending = RUNTIME / "command.py"
    if pending.exists():
        archived = RUNTIME / f"stale_command_{int(time.time())}.py"
        os.replace(pending, archived)
        print(json.dumps({"archived_unclaimed_command": str(archived)}),
              file=log, flush=True)
    env = os.environ.copy()
    (RUNTIME / "worker.json").unlink(missing_ok=True)
    INITIALIZED.unlink(missing_ok=True)
    log_offset = WORKER_LOG.stat().st_size if WORKER_LOG.exists() else 0
    physical_gpu = int(os.environ.get("ICL053_PHYSICAL_GPU", "0"))
    env.update(CUDA_VISIBLE_DEVICES=str(physical_gpu), ICL053_GPU=str(physical_gpu),
               ICL053_WORKER_LOG_OFFSET=str(log_offset), PYTHONDONTWRITEBYTECODE="1")
    with WORKER_LOG.open("ab") as worker_log:
        process = subprocess.Popen([sys.executable, "-B", str(TASK / "code/worker_launcher.py")],
                                   cwd=TASK, env=env, stdin=subprocess.DEVNULL,
                                   stdout=worker_log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    started = time.monotonic()
    while time.monotonic() - started < 900:
        pid = worker_pid()
        if pid is not None:
            try:
                parent=int(next(line.split()[1] for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('PPid:')))
            except (OSError,ValueError,StopIteration):parent=None
            if pid==process.pid or parent==process.pid:return pid
        if process.poll() is not None:
            raise RuntimeError(f"Resident startup exited with code {process.returncode}")
        time.sleep(2)
    raise TimeoutError("Resident did not become ready within 900 seconds")


def ensure_initialized(pid, log):
    try:
        marker = json.loads(INITIALIZED.read_text())
        if (marker.get("pid") == pid and marker.get("status") == "initialized"
                and marker.get("bootstrap_version") == 3):
            return
    except (OSError, ValueError):
        pass
    source_case='clean/ICL053_episode_001'
    try:
        candidate=json.loads((TASK/'reports/batch_progress.json').read_text()).get('current_source')
        if candidate and (TASK/'inputs/franka'/candidate/'effective_scene.json').is_file():source_case=candidate
    except (OSError,ValueError):pass
    code = (
        f"selected_case={source_case!r}\n"
        "exec(compile((TASK/'code/initialize_pilot.py').read_text(),"
        "str(TASK/'code/initialize_pilot.py'),'exec'),globals())\n"
        "import importlib.util\n"
        "batch_spec=importlib.util.spec_from_file_location('icl053_batch',TASK/'code/batch_runtime.py')\n"
        "batch=importlib.util.module_from_spec(batch_spec);batch_spec.loader.exec_module(batch)\n"
        "spec=importlib.util.spec_from_file_location('icl053_controls',TASK/'code/pilot_control.py')\n"
        "controls=importlib.util.module_from_spec(spec);spec.loader.exec_module(controls)\n"
        "c=controls.PilotControl(globals());c.__class__=controls.PilotControl\n"
        "assert c.env is env and c.fixture is fixture and c.rigid is rigid\n"
        "c.check_physics_health()\n"
        "print('RESIDENT_TASK_INITIALIZED '+json.dumps({'pid':os.getpid(),'active_scenes':1,'capture':c.capture}),flush=True)\n"
    )
    receipt = execute(code, timeout_s=900)
    if receipt.get("status") != "ok" or receipt.get("pid") != pid:
        raise RuntimeError("Resident task initialization failed: " + repr(receipt))
    atomic_json(INITIALIZED, {"pid": pid, "status": "initialized",
                             "bootstrap_version": 3, "initialized": time.time()})
    print(json.dumps({"resident_initialized": pid, "elapsed_s": receipt.get("elapsed_s")}),
          file=log, flush=True)


def main():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    lock = (RUNTIME / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = read_state()
    if state.get("status") == "complete":
        print("All ICL053 episodes are already complete.", flush=True)
        return
    index = min(max(int(state.get("phase_index", 0)), 0), len(PHASES))

    with LOG.open("a", buffering=1) as log:
        while index < len(PHASES):
            name, split, limit = PHASES[index]
            gate = admission()
            while not gate["passed"]:
                state.update(status="waiting_for_resources", phase=name,
                             admission=gate, updated=time.time())
                atomic_json(STATE, state)
                print(json.dumps({"phase": name, "status": state["status"],
                                  "errors": gate["errors"],
                                  "free_inodes": gate["resources"]["fs"]["free_inodes"]}),
                      file=log, flush=True)
                time.sleep(30)
                gate = admission()

            resident_pid = ensure_worker(log)
            ensure_initialized(resident_pid, log)
            command = [sys.executable, "-B", str(TASK / "code/collect_sequential.py"),
                       "--split", split]
            if limit is not None:
                command.extend(("--limit", str(limit)))
            state.update(status="running", phase=name, admission=gate,
                         resident_pid=resident_pid,
                         started=time.time(), updated=time.time())
            atomic_json(STATE, state)
            print(json.dumps({"phase": name, "status": "started",
                              "free_inodes": gate["resources"]["fs"]["free_inodes"]}),
                  file=log, flush=True)
            result = subprocess.run(command, cwd=TASK, stdout=log,
                                    stderr=subprocess.STDOUT, env={
                                        **__import__("os").environ,
                                        "PYTHONDONTWRITEBYTECODE": "1"})
            if result.returncode:
                try:
                    progress = json.loads((TASK / "reports/batch_progress.json").read_text())
                except (OSError, ValueError):
                    progress = {}
                if (progress.get("stage") == "paused_for_repair"
                        and "Admission hold:" in progress.get("error", "")):
                    state.update(status="waiting_for_resources", phase=name,
                                 last_error=progress.get("error"), updated=time.time())
                    atomic_json(STATE, state)
                    continue
                if (progress.get("stage") == "paused_for_repair"
                        and "ProcessLookupError" in progress.get("error", "")):
                    state.update(status="restarting_worker", phase=name,
                                 last_error=progress.get("error"), updated=time.time())
                    atomic_json(STATE, state)
                    restarted_pid = ensure_worker(log)
                    ensure_initialized(restarted_pid, log)
                    continue
                state.update(status="paused_for_repair", phase=name,
                             returncode=result.returncode,
                             batch_progress=progress, updated=time.time())
                atomic_json(STATE, state)
                print(json.dumps({"phase": name, "status": state["status"],
                                  "returncode": result.returncode}), file=log, flush=True)
                raise SystemExit(result.returncode)
            index += 1
            state.update(status="phase_complete", phase=name, phase_index=index,
                         completed=time.time(), updated=time.time())
            atomic_json(STATE, state)

        mapping = json.loads((TASK / "reports/source_output_mapping.json").read_text())
        pending = [row for row in mapping if row.get("status") != "delivered"]
        if pending:
            state.update(status="paused_for_repair", phase="final_audit",
                         undelivered=len(pending), updated=time.time())
            atomic_json(STATE, state)
            raise SystemExit("Collection phases ended with undelivered episodes")
        state.update(status="complete", phase="final_audit", phase_index=len(PHASES),
                     delivered=150, updated=time.time())
        atomic_json(STATE, state)
        print(json.dumps(state), file=log, flush=True)


if __name__ == "__main__":
    main()
