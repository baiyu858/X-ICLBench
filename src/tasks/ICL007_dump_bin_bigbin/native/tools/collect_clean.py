"""Resume clean collection with one accepted recording per human session."""
import argparse
import fcntl
import json
from math import hypot
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'clean_collection'
BASE = ['--rim-probe', '--grasp-tab', '--holding-gains', '--grip-stiffness', '10000',
        '--water-mass', '--pour', '--dataset']
INITIAL_ATTEMPTS = 5
PILOT_NEIGHBORS = ('session_027', 'session_063', 'session_065', 'session_054')
GIB = 1024**3


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def validation(directory, record, profile='clean'):
    if (directory / 'failure.txt').exists():
        raise ValueError((directory / 'failure.txt').read_text().splitlines()[-1])
    episode = read(directory / 'episode.json')
    if (episode['session_id'] != record['session_id'] or episode['seed'] != record['seed']
            or episode['profile'] != profile or episode['status'] != 'validated'
            or episode['dataset_validation']['passed'] is not True
            or episode['variant']['completion_ratio'] < .90
            or read(directory / 'rim_progress.json')['max_target_displacement_m'] > .012
            or read(directory / 'pour_probe.json')['passed'] is not True):
        raise ValueError('Episode failed clean acceptance checks')
    files = ['joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet']
    files += [camera['file'] for camera in episode['camera_videos'].values()]
    if any((directory / name).stat().st_size <= 0 for name in files):
        raise ValueError('Missing or empty dataset file')
    if profile == 'hard':
        plan = read(directory / 'hard_scene.json')
        if (episode['human_reference'] != record or plan['status'] != 'applied'
                or not 9 <= len(plan['distractors']) <= 11
                or plan['table']['style'] != record['table_style']
                or episode['hard_runtime_validation']['status'] != 'passed'):
            raise ValueError('Episode failed Hard scene acceptance checks')
    return episode['variant']['completion_ratio']


def available_gpus():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                      '--format=csv,noheader,nounits'], text=True, timeout=15)
    return {index: (memory, utilization) for index, memory, utilization in
            (map(int, line.split(',')) for line in output.splitlines())}


def available_ram():
    with open('/proc/meminfo') as handle:
        return next(int(line.split()[1]) * 1024 for line in handle if line.startswith('MemAvailable:'))


def candidates(record, history):
    side = 1 if record['containers']['source']['table_xy_m'][0] < 0 else -1
    errors = [row.get('error', '') for row in history]
    if record['session_id'] == 'session_050':
        for row in history:
            options = row.get('options', [])
            if ('Target retained' in row.get('error', '') and '--rim-aim' in options
                    and '--aim-inset-mm' not in options):
                for inset in (40, 35, 42, 38, 32, 28):
                    yield [*options, '--aim-inset-mm', str(inset)]
    if record['session_id'] == 'session_050' and len(history) >= 46:
        for angle, pitch, tilt in ((65, 20, 95), (85, 20, 95), (75, 15, 95), (75, 25, 95),
                                  (75, 20, 85), (90, 25, 85), (60, 25, 85), (95, 15, 95)):
            yield ['--source-yaw', str(angle), '--tab-pitch', str(pitch),
                   '--wide-approach', '--near-side-pour', '--screen-pour-ik', '--joint-recovery',
                   '--bowl-clearance', '--rim-aim', '--final-tilt', str(tilt)]
    if len(history) >= 37 and any('no complete cuRobo route' in error for error in errors):
        for angle in (-75, 75, -110, 110):
            yield ['--source-yaw', str(angle * side), '--tab-pitch', '20',
                   '--wide-approach', '--near-side-pour', '--screen-pour-ik',
                   '--joint-recovery', '--bowl-clearance', '--rim-aim']
    if any('no complete cuRobo route' in error for error in errors):
        for pitch, tilt in ((20, 85), (25, 85), (20, 75), (25, 75)):
            yield ['--tab-pitch', str(pitch), '--wide-approach', '--near-side-pour',
                   '--screen-pour-ik', '--joint-recovery', '--bowl-clearance',
                   '--rim-aim', '--final-tilt', str(tilt), '--retreat-before-upright']
    for row in reversed(history):
        options = row.get('options', [])
        if ('transport: motor did not settle' in row.get('error', '') and options
                and '--transport-settle' not in options):
            yield [*options, '--transport-settle']
            break
    for row in reversed(history):
        options = row.get('options', [])
        error = row.get('error', '')
        if ('--screen-pour-ik' in options and '--route-skip' not in options
                and '--smooth-transport' not in options
                and ('transport: source slipped' in error or 'transport: target moved' in error)):
            for skip in ('1', '3'):
                yield [*options, '--route-skip', skip]
            break
    for row in reversed(history):
        options = row.get('options', [])
        if 'upright: target moved' in row.get('error', '') and options:
            if '--clear-after-pour' in options and '--retreat-before-upright' not in options:
                yield [*options, '--retreat-before-upright']
            if '--clear-after-pour' not in options:
                yield [*options, '--clear-after-pour']
    if any('rim grasp' in error for error in errors):
        for angle in (-45, 25, 0):
            yield ['--wide-approach', '--tab-pitch', '20', '--source-yaw', str(angle * side),
                   '--near-side-pour', '--joint-recovery', '--screen-pour-ik', '--bowl-clearance']
    for row in reversed(history):
        if 'source slipped' in row.get('error', '') and '--screen-pour-ik' in row.get('options', []):
            if '--smooth-transport' not in row['options']:
                yield [*row['options'], '--smooth-transport']
            break
    if any('transport:' in error or 'tilt_' in error for error in errors):
        for pitch in (15, 25):
            yield ['--tab-pitch', str(pitch), '--near-side-pour', '--joint-recovery',
                   '--screen-pour-ik', '--bowl-clearance']
    if any('no complete cuRobo route' in error for error in errors):
        source = record['containers']['source']['table_xy_m']
        target = record['containers']['target']['table_xy_m']
        dx, dy = source[0] - target[0], source[1] - target[1]
        distance = hypot(dx, dy)
        if distance > .20:
            for length, pitch in ((.01, 20), (.02, 20), (.02, 25)):
                yield ['--tab-pitch', str(pitch), '--wide-approach', '--near-side-pour',
                       '--screen-pour-ik', '--joint-recovery', '--bowl-clearance',
                       '--target-shift-x', f'{dx * length / distance:.7f}',
                       '--target-shift-y', f'{dy * length / distance:.7f}']
    if any('no complete cuRobo route' in error for error in errors):
        for pitch in (20, 25):
            yield ['--tab-pitch', str(pitch), '--wide-approach', '--near-side-pour',
                   '--screen-pour-ik', '--joint-recovery', '--bowl-clearance', '--rim-aim']
    target_x = record['containers']['target']['table_xy_m'][0]
    if target_x * side > 0 and any('transport:' in error for error in errors):
        for angle in (0, 45 * side, -45 * side):
            yield ['--target-arm', '--tab-pitch', '20', '--source-yaw', str(angle),
                   '--pour-yaw', str(45 * side), '--pour-direction', str(45 if side == 1 else 135)]
    if any('transport:' in error or 'tilt_' in error for error in errors):
        if any('--near-side-pour' in row.get('options', []) for row in history):
            yield ['--tab-pitch', '20', '--pour-yaw', str(-45 * side),
                   '--near-side-pour', '--bowl-clearance', '--joint-recovery']
        for pitch, yaw in ((20, -45), (15, 0), (25, 45)):
            yield ['--tab-pitch', str(pitch), '--pour-yaw', str(side * yaw),
                   '--near-side-pour', '--bowl-clearance']
    yield from original_candidates(record, history)
    if any('enter_bowl:' in error or 'rim grasp' in error for error in errors):
        for pitch in (20, 25, 15):
            direction = 135 if record['containers']['source']['table_xy_m'][0] < 0 else 45
            yaw = -45 if direction == 135 else 45
            yield ['--tab-pitch', str(pitch), '--pour-yaw', str(yaw),
                   '--pour-direction', str(direction), '--axial-entry']
    if any('source slipped' in error for error in errors):
        direction = 135 if record['containers']['source']['table_xy_m'][0] < 0 else 45
        yaw = -45 if direction == 135 else 45
        for pitch in (20, 25):
            yield ['--tab-pitch', str(pitch), '--pour-yaw', str(yaw),
                   '--pour-direction', str(direction), '--grip-stiffness', '14000']
    if any('source slipped' in error or 'transport: target moved' in error for error in errors):
        for pitch, yaw in ((20, -45), (15, -45), (25, -30)):
            yield ['--tab-pitch', str(pitch), '--pour-yaw', str(side * yaw),
                   '--pour-direction', str(135 if side == 1 else 45), '--bowl-clearance']
    if any('transport:' in error for error in errors):
        direction = 135 if record['containers']['source']['table_xy_m'][0] < 0 else 45
        yaw = -45 if direction == 135 else 45
        for pitch in (20, 25, 15):
            yield ['--tab-pitch', str(pitch), '--pour-yaw', str(yaw),
                   '--pour-direction', str(direction), '--joint-recovery']
    if any('transport:' in error or 'rim grasp' in error or 'enter_bowl:' in error
           for error in errors):
        for angle in (-25, 25, -45, 45):
            yield ['--tab-pitch', '20', '--pour-yaw', str(-45 * side),
                   '--pour-direction', str(135 if side == 1 else 45),
                   '--source-yaw', str(angle * side)]


def original_candidates(record, history):
    side = 1 if record['containers']['source']['table_xy_m'][0] < 0 else -1
    def options(pitch, yaw, direction):
        return ['--tab-pitch', str(pitch), '--pour-yaw', str(side * yaw),
                '--pour-direction', str(direction if side == 1 else 180 - direction)]

    for yaw, direction in [(-45, 135), (-30, 120), (-60, 150), (-45, 105), (-45, 165)]:
        yield options(15, yaw, direction)
    if len(history) < INITIAL_ATTEMPTS:
        return
    original = [row.get('error', '') for row in history[:INITIAL_ATTEMPTS]]
    if all(any(stage in error for stage in ('enter_bowl:', 'No reachable cuRobo rim grasp'))
           for error in original):
        for pitch, yaw, direction in [(20, -45, 135), (10, -45, 135),
                                      (25, -30, 120), (5, -60, 150), (30, -45, 135)]:
            yield options(pitch, yaw, direction)
        return
    for pitch, yaw, direction in [(15, -15, 105), (15, -75, 165),
                                  (20, -45, 135), (10, -45, 135)]:
        yield options(pitch, yaw, direction)
    if any('no route at the tested heights' in error or 'planning failed' in error.lower()
           for error in original):
        source = record['containers']['source']['table_xy_m']
        target = record['containers']['target']['table_xy_m']
        distance = ((target[0] - source[0])**2 + (target[1] - source[1])**2)**.5
        if distance > .20:
            for offset in (.01, .02):
                shift = [offset * (s - t) / distance for s, t in zip(source, target)]
                yield options(15, -45, 135) + [
                    '--target-shift-x', f'{shift[0]:.6f}', '--target-shift-y', f'{shift[1]:.6f}']


def hard_candidates(record, history):
    side = 1 if record['containers']['source']['table_xy_m'][0] < 0 else -1
    options = ['--wide-approach', '--screen-pour-ik', '--near-side-pour',
               '--joint-recovery', '--bowl-clearance']
    motion = [
        [*options, '--tab-pitch', str(pitch), '--source-yaw', str(yaw * side),
         '--rim-aim', '--aim-inset-mm', str(inset), '--final-tilt', str(tilt)]
        for yaw, pitch, inset, tilt in (
            (0, 20, 40, 95), (-45, 20, 45, 95), (25, 25, 45, 85),
            (-75, 20, 40, 95), (45, 25, 45, 85), (75, 15, 40, 95))
    ]
    for row in reversed(history):
        error = row.get('error', '')
        if 'Object not completely inside main camera' in error:
            base = row.get('options', [])
            if '--hard-layout-scale' not in base:
                for x_scale, y_scale in ((.58, .84), (.48, .88), (.58, .74), (.44, .76)):
                    yield [*base, '--hard-layout-scale', str(x_scale), str(y_scale)]
        if not any(msg in error for msg in ('Cannot fit', 'Clutter enters', 'Object not completely')):
            continue
        base = row['options']
        if '--clutter-retry' not in base:
            yield [*base, '--clutter-retry', '1']
        break
    if record['session_id'] == 'session_008' and len(history) >= 47:
        base = [*options, '--source-yaw', '-25', '--clutter-retry', '1', '--rim-aim']
        for pitch, inset, tilt, extra in (
                (25, 45, 85, ['--grip-stiffness', '17000']),
                (25, 45, 85, ['--grip-stiffness', '20000', '--hold-mm', '-2']),
                (25, 35, 95, ['--grip-stiffness', '17000', '--clear-after-pour']),
                (20, 40, 95, ['--grip-stiffness', '17000', '--retreat-before-upright']),
                (25, 45, 85, ['--grip-stiffness', '17000', '--hard-layout-scale', '.66', '.84']),
                (20, 45, 95, ['--grip-stiffness', '17000', '--hard-layout-scale', '.64', '.82'])):
            yield [*base, '--tab-pitch', str(pitch), '--aim-inset-mm', str(inset),
                   '--final-tilt', str(tilt), *extra]
    yield from motion
    yield from candidates(record, history)
    for retry in range(1, 5):
        for option in motion:
            yield [*option, '--clutter-retry', str(retry)]


def start(gpu, record, options, attempt, run_dir=RUN, profile='clean'):
    session = record['session_id']
    identifier = f'{session}_{attempt:02d}_{time.time_ns()}'
    directory = run_dir / 'attempts' / identifier
    slot = f'{profile}_gpu{gpu}'
    tmp = ROOT / 'cache' / slot / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    command = [
        'bwrap', '--ro-bind', '/', '/', '--bind', str(ROOT), str(ROOT),
        '--bind', str(tmp), '/tmp', '--bind', str(tmp), '/var/tmp',
        '--dev-bind', '/dev', '/dev', '--proc', '/proc', '--chdir', str(ROOT),
        '--', 'bash', 'tools/run_scene_smoke.sh', '--gpu', str(gpu),
        '--session', session, '--result-dir', str(directory), *BASE,
        *(['--hard'] if profile == 'hard' else []), *options,
    ]
    with directory.with_suffix('.log').open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   env={**os.environ, 'ICL007_CACHE_SLOT': slot,
                                        'PYTHONUNBUFFERED': '1'})
    return process, directory, time.monotonic()


def stop(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        rows = subprocess.check_output(['ps', '-eo', 'pid=,sid=,stat='], text=True)
        for pid, session, state in map(str.split, rows.splitlines()):
            if int(session) != process.pid or state.startswith('Z'):
                continue
            try:
                os.kill(int(pid), sig)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=20 if sig == signal.SIGTERM else 15)
        except subprocess.TimeoutExpired:
            if sig == signal.SIGKILL:
                raise
        else:
            if sig == signal.SIGTERM:
                time.sleep(.3)


def run(gpus, verified, profile='clean'):
    run_dir = ROOT / f'{profile}_collection'
    run_dir.mkdir(exist_ok=True)
    (run_dir / 'attempts').mkdir(exist_ok=True)
    (run_dir / 'episodes').mkdir(exist_ok=True)
    lock = (run_dir / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        supervise(gpus, verified, run_dir, profile)
    finally:
        lock.close()


def supervise(gpus, verified, run_dir=RUN, profile='clean'):
    reference = 'human_hard_layouts.json' if profile == 'hard' else 'human_layouts.json'
    records = {record['session_id']: record for record in read(ROOT / 'layouts' / reference)['records']}
    if len(records) != 75:
        raise ValueError('Expected 75 unique human sessions')
    for directory in verified:
        directory = directory.resolve()
        if not directory.is_relative_to(ROOT):
            raise ValueError('Verified episode outside the task directory')
        session = read(directory / 'episode.json')['session_id']
        validation(directory, records[session], profile)
        destination = run_dir / 'episodes' / session
        if not destination.exists():
            destination.symlink_to(directory, target_is_directory=True)
    accepted = {entry.name: validation(entry, records[entry.name], profile)
                for entry in (run_dir / 'episodes').iterdir()}
    if profile == 'clean' and len(accepted) < 2:
        raise ValueError('Need two different complete PhysX and dataset pilots')
    attempts_file = run_dir / 'history.json'
    history = read(attempts_file) if attempts_file.exists() else {}
    active = {}
    active_options = {}

    def next_options(session):
        results = history.get(session, [])
        record = records[session]
        legacy = list(original_candidates(record, results))
        tried = {tuple(row.get('options') or legacy[index])
                 for index, row in enumerate(results)
                 if row.get('options') or index < len(legacy)}
        tried.update(tuple(active_options[gpu]) for gpu, batch in active.items()
                     if batch[0] == session and gpu in active_options)
        generate = hard_candidates if profile == 'hard' else candidates
        if profile == 'hard':
            return next((options for options in generate(record, results)
                         if tuple(options) not in tried), None)
        return next((options for options in generate(record, results)
                     if tuple(options) not in tried), None)

    def status(state):
        progress = dict(state=state, updated_at=time.time(), pid=os.getpid(), target=75,
                        accepted_count=len(accepted), accepted=accepted,
                        active={gpu: {'pid': batch[1].pid, 'session': batch[0],
                                      'directory': str(batch[2])} for gpu, batch in active.items()},
                        exhausted=[session for session, results in history.items()
                                   if session not in accepted and next_options(session) is None])
        write(run_dir / 'status.json', progress)
        print(json.dumps(progress), flush=True)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        while not (run_dir / 'STOP').exists():
            for gpu, (session, process, directory, started) in list(active.items()):
                if process.poll() is None and time.monotonic() - started < 1200:
                    continue
                if process.poll() is None:
                    stop(process)
                if session in accepted:
                    active_options.pop(gpu)
                    del active[gpu]
                    continue
                outcome = {'directory': str(directory), 'exit_code': process.returncode,
                           'options': active_options.pop(gpu)}
                try:
                    ratio = validation(directory, records[session], profile)
                except (ValueError, OSError, KeyError) as error:
                    outcome['error'] = str(error)
                else:
                    directory.rename(run_dir / 'episodes' / session)
                    accepted[session] = ratio
                history.setdefault(session, []).append(outcome)
                write(attempts_file, history)
                del active[gpu]
            for gpu, (session, process, _, _) in list(active.items()):
                if session in accepted:
                    stop(process)
                    del active[gpu]
                    active_options.pop(gpu)
            last_session = next(iter(records.keys() - accepted.keys())) if len(accepted) == 74 else None
            running = {batch[0] for batch in active.values()}
            pending = sorted((session for session in records if session not in accepted
                              and session not in running and next_options(session) is not None),
                             key=lambda session: (len(history.get(session, [])),
                                                  session not in PILOT_NEIGHBORS, session))
            if last_session and next_options(last_session) is not None:
                pending = [last_session] * len(gpus)
            if not pending and not active:
                status('completed' if len(accepted) == 75 else 'layouts_require_review')
                return
            resources = available_gpus()
            memory_budget = available_ram()
            disk_budget = shutil.disk_usage(ROOT).free
            for gpu in sorted(set(gpus) - active.keys(),
                              key=lambda card: (resources[card][1], -resources[card][0])):
                free_mib, utilization = resources[gpu]
                if not pending or memory_budget < 27 * GIB or disk_budget < 3 * GIB:
                    break
                if free_mib < 16384 or utilization > 70:
                    continue
                session = pending.pop(0)
                attempt = len(history.get(session, []))
                options = next_options(session)
                if options is None:
                    continue
                active[gpu] = (session, *start(gpu, records[session], options, attempt, run_dir, profile))
                active_options[gpu] = options
                memory_budget -= 12 * GIB
                disk_budget -= GIB
            status('collecting' if active else 'waiting_for_resources')
            time.sleep(15)
        status('stopped')
    except KeyboardInterrupt:
        status('interrupted')
    except BaseException:
        status('failed')
        raise
    finally:
        for _, process, _, _ in active.values():
            stop(process)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--verified', type=Path, nargs='*', default=[])
    parser.add_argument('--profile', choices=('clean', 'hard'), default='clean')
    args = parser.parse_args()
    if not 1 <= len(set(args.gpus)) <= 4 or set(args.gpus) - available_gpus().keys():
        parser.error('Choose up to four available physical GPU indices')
    run(args.gpus, args.verified, args.profile)
