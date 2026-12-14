"""Resume ICL025 Clean or Hard recording on up to four selected NVIDIA GPUs."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from audit import audit_collection, audit_episode, read
from scene import ROOT, write_json

RUN = ROOT / 'clean_collection'
ATTEMPTS = RUN / 'attempts'
EPISODES = RUN / 'episodes'


class DetachedWorker:
    """Monitor a worker inherited from a previous Hard coordinator."""

    def __init__(self, pid, directory):
        self.pid = pid
        self.directory = directory

    def poll(self):
        process = Path('/proc') / str(self.pid)
        try:
            argv = (process / 'cmdline').read_bytes().split(b'\0')
            if str(self.directory).encode() in argv and b'--hard' in argv:
                return None
        except OSError:
            pass
        return 0 if (self.directory / 'episode.json').is_file() else 1

    @property
    def returncode(self):
        return self.poll()

    def wait(self, timeout=None):
        deadline = float('inf') if timeout is None else time.monotonic() + timeout
        while (code := self.poll()) is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.pid, timeout)
            time.sleep(.25)
        return code


def resources():
    try:
        from gpu_memory import gpu_memory_mib
        gpu_mb = gpu_memory_mib()
    except OSError:
        query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                         '--format=csv,noheader,nounits'], text=True, timeout=12)
        gpu_mb = dict(tuple(map(int, line.split(','))) for line in query.splitlines())
    ram_mb = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                      if line.startswith('MemAvailable:'))) // 1024
    return gpu_mb, ram_mb


def candidates(record):
    source_x, source_y = record['objects']['bottle']['table_xy_m']
    cup_x, cup_y = record['objects']['cup']['table_xy_m']
    side = 1 if source_x >= 0. else -1
    cup_side = 1 if cup_x >= 0. else -1
    yield ['--pitch', '18']
    yield ['--pitch', '18', '--screen-pour-corridor', '--grasp-height-offset-m', '.016', '.011']
    yield ['--pitch', '12', '--grasp-height-offset-m', '.014', '.009']
    yield []
    for yaw, pitch in ((8, 18), (-8, 18), (0, 32), (0, 45), (16, 10), (-16, 10), (0, 23), (0, 6)):
        yield ['--yaw', str(yaw * side), '--pitch', str(pitch)]
    for target in (2830, 2920, 3040, 3150):
        yield ['--target-particles', str(target), '--pitch', '18']
    for clearance in (.043, .055, .067):
        yield ['--rim-clearance', str(clearance)]
    for aim in (.004, -.005, .018):
        yield ['--pour-aim-offset-m', str(aim), '--staged-recovery']
    for distance in (.012, .023, .035):
        source_dy = distance if source_y < -.13 else -distance / 2
        cup_dy = distance if cup_y < -.13 else -distance / 2
        yield ['--source-shift', '0', str(source_dy), '--pitch', '18']
        yield ['--cup-shift', '0', str(cup_dy), '--pitch', '18']
        yield ['--source-shift', str(-side * distance / 2), str(source_dy / 2),
               '--cup-shift', str(-cup_side * distance / 2), str(cup_dy / 2)]
    for sign in (-1, 1):
        yield ['--tilt-sign', str(sign), '--yaw', str(8 * side)]


def launch(gpu, slot, requests):
    work = [(session, ATTEMPTS / f'{session}_{number:02d}_{time.time_ns()}', option)
            for session, number, option in requests]
    session, directory, option = work[0]
    log_path = directory.with_suffix('.log')
    bundle_status = None
    if len(work) > 1:
        manifest = directory.with_suffix('.bundle.json')
        write_json(manifest, [{'session': name, 'output': str(path), 'options': options}
                              for name, path, options in work])
        bundle_status = manifest.with_suffix('.status.json')
        command = ['bash', 'tools/run_native.sh', str(gpu), '--bundle', str(manifest)]
    else:
        command = ['bash', 'tools/run_native.sh', str(gpu), session, str(directory), *option]
    with log_path.open('x') as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                   env={**os.environ, 'ICL025_CACHE_SLOT': slot})
    return process, work, log_path, time.monotonic(), bundle_status


def settle_worker(process):
    if isinstance(process, DetachedWorker) and process.poll() is not None:
        return
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.wait()
        else:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def retain_failure_diagnostics(directory):
    # Shared dataset writer can leave large partial media when PhysX rejects a try.
    for item in directory.iterdir():
        if item.suffix in {'.mp4', '.parquet', '.u16'} and item.is_file():
            item.unlink()



def infrastructure_failure(row):
    error_file = Path(row['attempt']) / 'failure.txt'
    if error_file.is_file():
        reason = error_file.read_text(errors='replace').lower()
        return any(term in reason for term in ('out of memory', 'broken pipe',
                                               'failed to allocate', 'calledprocesserror',
                                               'captures_underway.empty()', 'vkallocatememory',
                                               'cuda error 700', 'cuda error 719'))
    if row['exit'] != 0:
        return True
    return False


def supervise(args):
    layout_file = 'human_hard_layouts.json' if args.hard else 'human_layouts.json'
    records = {row['session_id']: row for row in read(ROOT / 'layouts' / layout_file)}
    history_path = RUN / 'history.json'
    history = read(history_path) if history_path.exists() else {}
    active = {}
    confirmed = {}
    status_path = RUN / 'status.json'
    if args.hard and args.recover_active and status_path.is_file():
        for row in read(status_path)['active']:
            directory = Path(row['path'])
            log = Path(row['log'])
            if not directory.is_relative_to(ATTEMPTS) or not log.is_relative_to(ATTEMPTS):
                continue
            process = DetachedWorker(row['pid'], directory)
            if process.poll() is not None or not log.is_file():
                continue
            try:
                argv = (Path('/proc') / str(process.pid) / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
                options = argv[argv.index(str(directory))+1:]
            except (OSError, ValueError):
                continue
            started_ns = int(directory.name.rsplit('_', 1)[-1])
            started = time.monotonic() - max(0., time.time() - started_ns / 1e9)
            active[row['gpu'], row['slot']] = (process, [(row['session_id'], directory, options)], log, started, None)
            print(f"[ICL025] Continuing {row['session_id']} on GPU {row['gpu']}", flush=True)
    if args.hard:
        inherited = {directory for _, work, _, _, _ in active.values() for _, directory, _ in work}
        for directory in sorted(ATTEMPTS.glob('session_*_*')):
            if (directory in inherited or not (directory / 'episode.json').is_file()
                    or (directory / 'failure.txt').is_file()):
                continue
            session = directory.name.rsplit('_', 2)[0]
            if session not in records or (EPISODES / session).exists():
                continue
            try:
                audit_episode(directory, records[session])
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                print(f'[ICL025] {session} recovered attempt rejected: {error}', flush=True)
            else:
                directory.rename(EPISODES / session)
                print(f'[ICL025] {session} recovered from the preceding coordinator', flush=True)
    for name, record in records.items():
        if (EPISODES / name).is_dir():
            confirmed[name] = audit_episode(EPISODES / name, record, inspect_payload=False)
    options = {name: list(candidates(record)) for name, record in records.items()}
    if args.hard:
        for name, motions in options.items():
            options[name] = [
                ['--hard', '--hard-variant', str(variation), *motion]
                for offset in range(len(motions))
                for variation in range(4)
                for motion in [motions[(offset + (variation > 1)) % len(motions)]]
            ]
    prioritized = sorted(records, key=lambda name: name in set(args.last))
    def publish(state, exhausted):
        write_json(status_path, {'status': state, 'accepted': len(confirmed), 'target': 75,
                                 'exhausted': exhausted,
                                 'active': [{'gpu': gpu, 'slot': slot, 'session_id': name,
                                             'path': str(path), 'pid': process.pid, 'log': str(log)}
                                            for (gpu, slot), (process, work, log, _, _) in active.items()
                                            for name, path, _ in work]})

    try:
        while True:
            for key, (process, work, log, start, bundle_status) in list(active.items()):
                if process.poll() is not None:
                    settle_worker(process)
                else:
                    timestamps = [log.stat().st_mtime]
                    for _, path, _ in work:
                        trace = path / 'trajectory.jsonl'
                        if trace.is_file():
                            timestamps.append(trace.stat().st_mtime)
                    stalled = len(timestamps) > 1 and time.time() - max(timestamps) > args.stall_timeout
                    result = work[0][1] / 'episode.json'
                    failure = work[0][1] / 'failure.txt'
                    finished_capture = (bundle_status is None and result.is_file()
                                        and time.time() - result.stat().st_mtime > 40.)
                    finished_failure = (args.hard and bundle_status is None and failure.is_file()
                                        and time.time() - failure.stat().st_mtime > 30.)
                    timeout = args.timeout * (args.bundle_size if bundle_status else 1)
                    if time.monotonic() - start >= timeout or stalled or finished_capture or finished_failure:
                        print(f'[ICL025] {work[0][0]} worker exceeded the capture liveness limit', flush=True)
                        settle_worker(process)
                ready = {}
                if bundle_status is not None and bundle_status.is_file():
                    ready = {row['session']: row['passed'] for row in read(bundle_status)}
                for item in list(work):
                    name, directory, option = item
                    if name not in ready and process.poll() is None:
                        continue
                    code = int(not ready[name]) if name in ready else process.returncode
                    if bundle_status is not None and name not in ready and code == 0:
                        code = 1
                    outcome = {'option': option, 'exit': code, 'log': str(log), 'attempt': str(directory)}
                    closed_capture = ((directory / 'episode.json').is_file()
                                      and not (directory / 'failure.txt').is_file())
                    if code == 0 or closed_capture:
                        try:
                            evidence = audit_episode(directory, records[name], inspect_payload=args.hard or code != 0)
                            directory.rename(EPISODES / name)
                            confirmed[name] = evidence
                        except (ValueError, KeyError, OSError, RuntimeError) as exc:
                            outcome['audit_error'] = str(exc)
                    if name not in confirmed and directory.is_dir():
                        retain_failure_diagnostics(directory)
                    history.setdefault(name, []).append(outcome)
                    write_json(history_path, history)
                    work.remove(item)
                if not work:
                    settle_worker(process)
                    del active[key]

            if len(confirmed) == len(records):
                publish('auditing', [])
                passed = audit_collection(RUN)
                publish('completed' if passed else 'audit_failed', [])
                return 0 if passed else 1
            if args.hard and (RUN / 'DRAIN').exists():
                publish('draining' if active else 'drained', [])
                if not active:
                    return 0
                time.sleep(8.)
                continue

            in_progress = {name for _, work, _, _, _ in active.values() for name, _, _ in work}
            pending = [name for name in prioritized if name not in confirmed and name not in in_progress]
            tried = {
                name: {tuple(row['option']) for row in history.get(name, [])
                       if not infrastructure_failure(row)} for name in pending
            }
            remaining = {name: [option for option in options[name] if tuple(option) not in tried[name]]
                         for name in pending}
            exhausted = [name for name in pending if not remaining[name]]
            queue = sorted((name for name in pending if remaining[name]),
                           key=lambda name: (len(tried[name]), len(history.get(name, []))))
            if not queue and not active:
                publish('candidates_exhausted', exhausted)
                return 2

            available_slots = len(args.gpus) * args.workers_per_gpu - len(active)
            if queue and available_slots:
                try:
                    gpu_free, ram_free = resources()
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    print(f'[ICL025] GPU resource check will retry: {exc}', flush=True)
                    publish('collecting', exhausted)
                    time.sleep(12.)
                    continue
                if shutil.disk_usage(RUN).free >= args.minimum_free_gib * 1024**3:
                    used_gpus = {gpu for gpu, _ in active}
                    gpus = args.gpus
                    if args.use_free_gpus:
                        gpus = sorted(gpu_free, key=lambda gpu:
                                      -(gpu_free[gpu] + (1000 if gpu in args.gpus else 0)))
                    # GPUs are allocated round-robin before additional slots on a GPU.
                    for slot_number in range(args.workers_per_gpu):
                        vram_required = max(args.vram_mib, 22500) if args.hard and slot_number else args.vram_mib
                        for gpu in gpus:
                            tail = '' if slot_number == 0 else f'_{slot_number}'
                            slot = f'{args.cache_prefix}gpu{gpu}{tail}'
                            key = gpu, slot
                            if (not queue or key in active or ram_free < args.ram_mib
                                    or (gpu not in used_gpus and len(used_gpus) >= len(args.gpus))
                                    or gpu_free.get(gpu, 0) < vram_required):
                                continue
                            work = []
                            limit = (args.bundle_size if gpu in args.bundle_gpus and len(queue) > available_slots
                                     else 1)
                            for _ in range(min(len(queue), limit)):
                                name = queue.pop(0)
                                work.append((name, len(history.get(name, [])), remaining[name][0]))
                            active[key] = launch(gpu, slot, work)
                            used_gpus.add(gpu)
                            available_slots -= 1
                            gpu_free[gpu] -= args.vram_mib
                            ram_free -= args.ram_mib
            publish('collecting', exhausted)
            time.sleep(8.)
    finally:
        for process, _, _, _, _ in active.values():
            settle_worker(process)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--recover-active', action='store_true',
                        help='Continue Hard workers from the previous coordinator status file')
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--use-free-gpus', action='store_true',
                        help='Backfill an idle slot from other GPUs while respecting the selected GPU count')
    parser.add_argument('--workers-per-gpu', type=int, default=1)
    parser.add_argument('--bundle-size', type=int, choices=(1, 2), default=1)
    parser.add_argument('--bundle-gpus', type=int, nargs='*', default=[])
    parser.add_argument('--cache-prefix', default='')
    parser.add_argument('--last', nargs='+', default=[])
    parser.add_argument('--vram-mib', type=int, default=15000)
    parser.add_argument('--ram-mib', type=int, default=14000)
    parser.add_argument('--minimum-free-gib', type=float, default=4)
    parser.add_argument('--timeout', type=int, default=1500)
    parser.add_argument('--stall-timeout', type=int, default=600)
    args = parser.parse_args()
    if not 1 <= len(set(args.gpus)) == len(args.gpus) <= 4 or args.workers_per_gpu < 1:
        parser.error('Choose one to four distinct GPUs and at least one worker slot')
    if not set(args.bundle_gpus) <= set(args.gpus):
        parser.error('Bundle GPUs must also be selected with --gpus')
    if args.recover_active and not args.hard:
        parser.error('--recover-active requires --hard')
    if args.hard:
        RUN = ROOT / 'hard_collection'
        ATTEMPTS, EPISODES = RUN / 'attempts', RUN / 'episodes'
    ATTEMPTS.mkdir(parents=True, exist_ok=True)
    EPISODES.mkdir(parents=True, exist_ok=True)
    with (RUN / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(supervise(args))
