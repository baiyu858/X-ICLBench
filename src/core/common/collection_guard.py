"""Process isolation and resumable supervision for physical data collection."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
TERMINAL = {'completed', 'completed_with_failures', 'stopped_by_user', 'configuration_error'}

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)

def read_result(path):
    try:
        value = _public_loads(Path(path).read_text())
        if not isinstance(value, dict):
            raise ValueError('result must be an object')
        return value
    except (OSError, ValueError) as exc:
        return {'expert_data_eligible': False, 'failure_reasons': [f'missing/invalid result: {type(exc).__name__}: {exc}']}

def stop_group(pid, grace=15):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

def stop_verified_worker(info):
    """Never signal a reused PID or an unrelated process group."""
    pid = info.get('worker_pid') or info.get('pid')
    output = info.get('output') or info.get('directory')
    if not pid or not output:
        return
    try:
        argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\x00')
        if str(output).encode() in argv and os.getpgid(pid) == pid:
            stop_group(pid)
    except (FileNotFoundError, ProcessLookupError):
        pass

def run_worker(command, log_path, timeout, *, env=None, on_start=None, on_tick=None, kill_grace=15):
    """Bound the whole process group, including ffmpeg and physics subprocesses."""
    with Path(log_path).open('w') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            if on_start:
                on_start(child.pid)
            deadline = time.monotonic() + timeout
            while True:
                try:
                    code = child.wait(timeout=min(10, max(0.01, deadline - time.monotonic())))
                    stop_group(child.pid, grace=1)
                    return code
                except subprocess.TimeoutExpired:
                    if on_tick:
                        on_tick()
                    if time.monotonic() >= deadline:
                        stop_group(child.pid, grace=kill_grace)
                        child.wait(timeout=5)
                        return -signal.SIGTERM
        finally:
            if child.poll() is None:
                stop_group(child.pid, grace=kill_grace)
                child.wait(timeout=5)

def install_stop_handler():

    def stopped(signum, frame):
        raise KeyboardInterrupt(f'requested stop ({signum})')
    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)

def wait_resources(output, gpu, minimum_free_mib, save, minimum_disk_gib=20):
    while True:
        if min(shutil.disk_usage(output).free, shutil.disk_usage(Path(__file__).parent).free) < minimum_disk_gib * 1024 ** 3:
            save('waiting_for_disk')
        else:
            try:
                free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=20).strip())
                if not minimum_free_mib or free >= minimum_free_mib:
                    return
                save('waiting_for_gpu')
            except (OSError, ValueError, subprocess.SubprocessError):
                save('waiting_for_gpu_query')
        time.sleep(30)

def outcome(accepted, requested):
    return 'completed' if accepted == requested else 'completed_with_failures'

def supervise(command, state_path, log_path, max_restarts=8, retry_delay=30):
    """Restart unexpected collector exits; intentional stops and exhaustion are final."""
    install_stop_handler()
    control = Path(state_path).parent / 'supervision.json'
    child = None
    restarts = 0
    try:
        while True:
            atomic_json(control, dict(status='running', supervisor_pid=os.getpid(), restarts=restarts, command=command, updated_at=time.time()))
            with Path(log_path).open('a') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while child.poll() is None:
                    atomic_json(control, dict(status='running', supervisor_pid=os.getpid(), collector_pid=child.pid, restarts=restarts, updated_at=time.time(), command=command))
                    time.sleep(5)
            state = read_result(state_path)
            status = state.get('status', state.get('state'))
            if status in TERMINAL or restarts >= max_restarts:
                atomic_json(control, dict(status=status if status in TERMINAL else 'restart_limit_reached', restarts=restarts, exit_code=child.returncode, supervisor_pid=os.getpid(), updated_at=time.time()))
                return
            stop_verified_worker(state.get('current_worker', {}))
            for info in state.get('active', {}).values():
                stop_verified_worker(info)
            restarts += 1
            atomic_json(control, dict(status='restarting', restarts=restarts, exit_code=child.returncode, updated_at=time.time()))
            time.sleep(min(300, retry_delay * restarts))
    except KeyboardInterrupt:
        if child is not None and child.poll() is None:
            stop_group(child.pid)
            child.wait(timeout=5)
        state = read_result(state_path)
        stop_verified_worker(state.get('current_worker', {}))
        for info in state.get('active', {}).values():
            stop_verified_worker(info)
        atomic_json(control, dict(status='stopped_by_user', supervisor_pid=os.getpid(), restarts=restarts, updated_at=time.time()))
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('collector command required')
    supervise(command, args.state, args.log)
