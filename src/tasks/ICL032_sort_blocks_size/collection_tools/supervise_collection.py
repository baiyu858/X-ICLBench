"""Sequential T32 collection; never overlap Isaac instances or discard data."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
TASK = Path(__file__).resolve().parents[1]
REPO = TASK.parents[1]
sys.path.insert(0, str(REPO))
VIDEOS = ('video.mp4', 'video_left_front.mp4', 'video_right_front.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4')

def recoverable_failure(directory):
    """Only known action failures can advance to a new layout automatically."""
    from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import fatal_runtime_error
    report = read_json(Path(directory) / 'runtime_result.json')
    reasons = '\n'.join(report.get('failure_reasons', []))
    if fatal_runtime_error(reasons):
        return False
    if report.get('collection_status') == 'completed' and report.get('success') is False:
        return True
    return any((token in reasons.lower() for token in ('physical grasp failed', 'curobo pose planning failed', 'raised curobo routes failed', 'no collision-aware reachable grasp', 'measured tracking error', 'carried block intersects', 'finger collision')))

def group_members(pgid):
    rows = subprocess.check_output(['ps', '-eo', 'pid=,pgid=,sid=,stat='], text=True, timeout=20)
    return {int(pid) for (pid, group, session, state) in map(str.split, rows.splitlines()) if (int(group) == pgid or int(session) == pgid) and (not state.startswith('Z'))}

def read_json(path):
    return _public_loads(Path(path).read_text())

def validate_episode(directory):
    """Accept a complete task only after video/depth/trajectory alignment checks."""
    import cv2
    from tasks.ICL032_sort_blocks_size.collection_tools.t32_dataset import validate_modalities
    directory = Path(directory)
    report = read_json(directory / 'runtime_result.json')
    if report.get('success') is not True or report.get('collection_status') != 'completed':
        raise ValueError('episode did not complete the full sorting success contract')
    if report.get('success_contract', {}).get('success') is not True:
        raise ValueError('sorting contract did not pass')
    (frames, steps) = (report['video_frames'], report['steps_completed'])
    if frames <= 0 or steps <= 0:
        raise ValueError('empty recording')
    for filename in VIDEOS:
        capture = cv2.VideoCapture(str(directory / filename))
        try:
            if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != frames or abs(capture.get(cv2.CAP_PROP_FPS) - 30) > 0.001:
                raise ValueError(f'{filename}: missing video or wrong frame count')
            for index in (0, frames // 2, frames - 1):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                (ok, frame) = capture.read()
                if not ok or frame is None or frame.shape[:2] != (480, 640):
                    raise ValueError(f'{filename}: unreadable frame {index} or wrong resolution')
        finally:
            capture.release()
    counts = validate_modalities(directory, report)
    return {'directory': str(directory.resolve()), 'seed': read_json(directory / 'source_layout.json')['seed'], **counts}

def stop_owned_child(child):
    """Only signal the process group we created; never use task-wide pkill."""
    for (sig, timeout) in ((signal.SIGTERM, 45), (signal.SIGKILL, 15)):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
    child.wait(timeout=15)
    for (sig, delay) in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 3.0)):
        remaining = group_members(child.pid)
        for pid in remaining:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + delay
        while remaining and time.monotonic() < deadline:
            time.sleep(0.1)
            remaining = group_members(child.pid)
        if not remaining:
            break
    if group_members(child.pid):
        raise RuntimeError('Old T32 process group still alive; replacement forbidden')

def run(args):
    """Own one persistent worker, including across ordinary planning failures."""
    args.output_dir.mkdir(parents=True, exist_ok=False)
    lock = (TASK / 'reports/expert/.t32_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    accepted = [validate_episode(args.initial_success)] if args.initial_success else []
    if getattr(args, 'initial_status', None):
        for entry in read_json(args.initial_status).get('accepted', []):
            checked = validate_episode(Path(entry['directory']))
            if checked['seed'] not in {item['seed'] for item in accepted}:
                accepted.append(checked)
    initial_accepted = accepted.copy()
    active = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}

    def status(state, **extra):
        payload = {'state': state, 'gpu': args.render_gpu, 'target_successes': args.target_successes, 'accepted': accepted, 'success_count': len(accepted), 'supervisor_pid': os.getpid(), 'updated_at': time.time(), **extra}
        temporary = args.output_dir / 'status.tmp'
        temporary.write_text(json.dumps(payload, indent=2) + '\n')
        temporary.replace(args.output_dir / 'status.json')
        print(json.dumps({'state': state, 'success_count': len(accepted), **extra}), flush=True)
    directory = args.output_dir / 'persistent_batch'
    try:
        needed = args.target_successes - len(accepted)
        if needed <= 0:
            status('target_reached')
            return
        if (args.output_dir / 'STOP').exists():
            status('stopped_by_request')
            return
        command = [sys.executable, str(TASK / 'collection_tools/collect_t32_experts.py'), '--run-isaac', '--render-gpu', str(args.render_gpu), '--count', str(needed), '--max-attempts', str(args.max_attempts), '--seed', str(args.seed), '--output-dir', str(directory)]
        if args.robodojo_root:
            command += ['--robodojo-root', str(args.robodojo_root)]
        with (args.output_dir / 'worker.log').open('x') as handle:
            active = subprocess.Popen(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        status('collecting', active_pid=active.pid, batch_directory=str(directory))
        deadline_base = time.time()
        seen_progress = None
        while active.poll() is None:
            if (args.output_dir / 'STOP').exists():
                stop_owned_child(active)
                active = None
                status('stopped_by_request')
                return
            progress = directory / 'progress.json'
            if progress.exists():
                data = read_json(progress)
                deadline_base = max(deadline_base, data.get('attempt_started_at') or deadline_base)
                if data.get('updated_at') != seen_progress:
                    seen_progress = data.get('updated_at')
                    batch = read_json(directory / 'batch_result.json')
                    accepted = initial_accepted + batch.get('accepted', [])
                    status('collecting', active_pid=active.pid, batch_directory=str(directory), worker_state=data.get('state'), attempts=batch.get('attempts', []))
            if time.time() - deadline_base > args.attempt_timeout:
                stop_owned_child(active)
                active = None
                raise RuntimeError('T32 attempt timed out; worker stopped, no replacement launched')
            time.sleep(10)
        code = active.wait()
        if group_members(active.pid):
            stop_owned_child(active)
        active = None
        batch = read_json(directory / 'batch_result.json')
        accepted = initial_accepted.copy()
        for item in batch.get('accepted', []):
            accepted.append(validate_episode(Path(item['directory'])))
        status('target_reached' if len(accepted) >= args.target_successes else 'stopped_with_error', exit_code=code, batch_directory=str(directory), attempts=batch.get('attempts', []), error=batch.get('error'))
    except BaseException as error:
        if active is not None:
            stop_owned_child(active)
        status('stopped_with_error', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        for (sig, handler) in previous.items():
            signal.signal(sig, handler)
        lock.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial-success', type=Path)
    parser.add_argument('--initial-status', type=Path, help='Retain all validated successes from a previous batch')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--launcher', type=Path, help='Deprecated: persistent collector is used directly')
    parser.add_argument('--render-gpu', type=int, default=5)
    parser.add_argument('--robodojo-root', type=Path)
    parser.add_argument('--target-successes', type=int, default=75)
    parser.add_argument('--seed', type=int, default=32028)
    parser.add_argument('--max-attempts', type=int, default=225)
    parser.add_argument('--attempt-timeout', type=int, default=2700)
    run(parser.parse_args())
if __name__ == '__main__':
    main()
