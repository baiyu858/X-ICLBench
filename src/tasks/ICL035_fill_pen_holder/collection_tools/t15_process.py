"""Supervise Kit teardown outside the process running native extensions."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
COMPLETION_ENV = 'ROBODOJO_T15_COMPLETION_FILE'

def run_with_timeout(command, *, env, stdout, timeout):
    """Let the supervisor reap its native child before applying a hard kill."""
    process = subprocess.Popen(command, env=env, stdout=stdout, stderr=subprocess.STDOUT)
    try:
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

def publish_completion(output_dir, exit_code):
    """Called only after recording, export, validation and result.json finish."""
    filename = os.environ.get(COMPLETION_ENV)
    if filename:
        target = Path(filename)
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(output_dir=str(output_dir), exit_code=exit_code)))
        temporary.replace(target)

def stop_worker(process, terminate_timeout):
    """Stop the worker and its subprocesses, including native code ignoring TERM."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=terminate_timeout)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()

def supervise(command, *, shutdown_timeout=30.0, terminate_timeout=5.0):
    """Bound teardown only; never turn an incomplete/failed run into success."""
    with tempfile.TemporaryDirectory(prefix='t15_shutdown_') as temporary:
        completion_file = Path(temporary) / 'completed.json'
        env = os.environ.copy()
        env[COMPLETION_ENV] = str(completion_file)
        process = subprocess.Popen(command, env=env, start_new_session=True)
        completion = None
        ready_at = None
        forced = False

        def interrupted(signum, _frame):
            raise SystemExit(128 + signum)
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            while process.poll() is None:
                if completion is None and completion_file.exists():
                    completion = _public_loads(completion_file.read_text())
                    if type(completion['exit_code']) is not int or completion['exit_code'] not in (0, 1):
                        raise ValueError('Invalid T15 completion status')
                    ready_at = time.monotonic()
                if ready_at is not None and time.monotonic() - ready_at >= shutdown_timeout:
                    forced = True
                    print('[T15 SHUTDOWN] Kit teardown timed out; stopping finalized worker', flush=True)
                    stop_worker(process, terminate_timeout)
                    break
                try:
                    process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    pass
            if completion is None and completion_file.exists():
                completion = _public_loads(completion_file.read_text())
            code = completion['exit_code'] if completion is not None and (forced or process.returncode == 0) else process.returncode
            if completion is not None:
                record = dict(status='forced_after_finalization' if forced else 'exited', worker_pid=process.pid, worker_returncode=process.returncode, exit_code=code, shutdown_timeout_s=shutdown_timeout, elapsed_after_finalization_s=time.monotonic() - ready_at if ready_at is not None else 0.0)
                target = Path(completion['output_dir']) / 'shutdown.json'
                target.write_text(json.dumps(record, indent=2) + '\n')
            return code if code >= 0 else 128 - code
        finally:
            try:
                if process.poll() is None:
                    stop_worker(process, terminate_timeout)
            finally:
                signal.signal(signal.SIGTERM, previous)
