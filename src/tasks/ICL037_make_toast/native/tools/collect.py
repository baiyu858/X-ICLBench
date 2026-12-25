"""Resource-gated, resumable Clean collection with an independent replay gate."""
import argparse
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

from revision import DATASET_REVISION

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/collection'
DATASET = ROOT / 'datasets/clean'
TARGET_PER_FAMILY = 15
FAMILIES = range(5)
VIDEOS = ('video.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4',
          'video_left_front.mp4', 'video_right_front.mp4')
PARQUETS = ('joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet')
RESOURCE_LOCK = threading.Lock()
RUNNING_WORKERS = {}


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as output:
        json.dump(value, output, indent=2)
        output.write('\n')
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def inspect():
    rows = []
    hashes = set()
    for accepted in sorted(DATASET.glob('episode_*/acceptance.json')):
        row = read(accepted)
        if row.get('dataset_revision') != DATASET_REVISION:
            raise ValueError(f'Mixed dataset revision in {accepted}')
        if row['layout_sha256'] in hashes:
            raise ValueError(f'Duplicate layout data in {accepted}')
        hashes.add(row['layout_sha256'])
        rows.append(row)
    return rows


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def free_ram_gib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1024**2
    raise RuntimeError('MemAvailable is unavailable')


def gpu_free(gpu):
    out = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                   '--format=csv,noheader,nounits'], text=True, timeout=12)
    return int(out.strip())


@contextmanager
def admission(gpu, reports=REPORTS):
    granted = False
    min_available_ram_gib = float(os.environ.get('ICL037_MIN_RAM_GIB', '36'))
    while not (reports / 'STOP').exists():
        with RESOURCE_LOCK:
            available = free_ram_gib()
            disk_free = shutil.disk_usage(ROOT).free
            now = time.monotonic()
            # MemAvailable already accounts for the resident footprint of
            # established workers. Reserve additional RAM during Kit startup.
            booting = sum(now - started < 150 for started in RUNNING_WORKERS.values())
            if available >= min_available_ram_gib + 10 * (booting + 1) and disk_free >= 45 * 1024**3:
                try:
                    granted = gpu not in RUNNING_WORKERS and gpu_free(gpu) >= 16500
                except (OSError, ValueError, subprocess.SubprocessError):
                    granted = False
            if granted:
                RUNNING_WORKERS[gpu] = now
                break
        time.sleep(20)
    try:
        yield granted
    finally:
        if granted:
            with RESOURCE_LOCK:
                del RUNNING_WORKERS[gpu]


def worker(gpu, family, seed, trial, *, replay=None, capture=False, extra=()):
    args = ['bash', str(ROOT / 'tools/run.sh'), '--gpu', str(gpu), '--family', str(family),
            '--seed', str(seed), '--output', str(trial)]
    if replay:
        args.extend(['--replay', str(replay)])
    if capture:
        args.append('--capture')
    args.extend(extra)
    runtime_env = dict(os.environ, ICL037_SLOT=f'gpu{gpu}_slot0')
    if capture and replay:
        runtime_env['ICL037_DEFER_ENCODING'] = '1'
    with trial.with_suffix('.log').open('wb') as log:
        process = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env=runtime_env, start_new_session=True)
        try:
            code = process.wait(timeout=320 if '--smoke' in extra else int(os.environ.get('ICL037_WORKER_TIMEOUT_SEC', '7200')))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                code = process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
    if not (trial / 'result.json').is_file():
        return code, {}
    return code, read(trial / 'result.json')


def accept(gpu, family, seed, captured, replay, capture_code, result, replay_code, reproduced):
    captured_ok = (capture_code == 0 and result.get('complete_task') and result.get('success')
                   and result.get('dataset_revision') == DATASET_REVISION
                   and result.get('toaster_variant') == 2 and result.get('motion_segments')
                   and result.get('dataset_validation', {}).get('passed'))
    accepted = (captured_ok and replay_code == 0 and reproduced.get('success')
                and reproduced.get('dataset_revision') == DATASET_REVISION
                and reproduced.get('replay') and reproduced.get('replayed_start_confirmed')
                and result['layout_sha256'] == reproduced['layout_sha256'])
    summary = {'family': family, 'seed': seed, 'gpu': gpu, 'capture_exit': capture_code,
               'replay_exit': replay_code, 'accepted': bool(accepted), 'capture_error': result.get('error'),
               'replay_error': reproduced.get('error'), 'dataset_revision': DATASET_REVISION}
    if accepted:
        names = (*VIDEOS, *PARQUETS, 'layout.json', 'scene.json', 'result.json', 'commands.jsonl',
                 'video_frames.jsonl')
        if not all((captured / name).is_file() and (captured / name).stat().st_size for name in names):
            raise RuntimeError(f'Incomplete passed episode: {captured}')
        shutil.copy2(replay / 'result.json', captured / 'replay.json')
        shutil.copy2(ROOT / 'configs/asset_provenance.json', captured / 'asset_provenance.json')
        shutil.copy2(ROOT / 'assets/usd/Articulation/toaster/00002/appearance.json', captured / 'toaster_appearance.json')
        names += ('replay.json', 'asset_provenance.json', 'toaster_appearance.json')
        if (captured / 'planning.json').is_file():
            names += ('planning.json',)
        summary.update(layout_sha256=result['layout_sha256'], replay_deviation_m=reproduced['replay_deviation_m'],
                       motion_duration_s=result['motion_duration_s'],
                       maximum_segment_excursion_rad=max(s['max_excursion_rad'] for s in result['motion_segments']),
                       sha256={name: digest(captured / name) for name in names})
        save(captured / 'acceptance.json', summary)
    return summary


def render_plan(gpu, family, seed, planned, captured, *, reports=REPORTS, extra=(), encode=True):
    for retry in range(2):
        with admission(gpu, reports) as granted:
            if not granted:
                return None, {}
            code, result = worker(gpu, family, seed, captured, replay=planned, capture=True, extra=extra)
        if result or retry:
            break
        interrupted = captured.with_name(f'{captured.name}_interrupted_{time.time_ns()}')
        if captured.exists():
            captured.replace(interrupted)
        captured.with_suffix('.log').replace(interrupted.with_suffix('.log'))
    if result.get('success') and (code == 0
                                  or (reports != REPORTS and result.get('capture_pending_encoding'))):
        if encode:
            return finish_capture(planned, captured)
        copy_replay_inputs(planned, captured)
        return 0, result
    return code, result


def copy_replay_inputs(planned, captured):
    for source, target in (('commands.jsonl', 'commands.jsonl'), ('result.json', 'planning.json')):
        temporary = (captured/target).with_suffix('.copied.tmp')
        shutil.copy2(planned/source, temporary)
        temporary.replace(captured/target)


def finish_capture(planned, captured):
    result = read(captured/'result.json')
    code = 0
    if result.get('capture_pending_encoding'):
        shared = '/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo'
        encoding_env = dict(os.environ, PYTHONPATH=shared, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2')
        args = ['/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python', '-B', str(ROOT / 'tools/recover_recording.py'),
                '--finalize', str(captured), str(planned)]
        with captured.with_suffix('.encode.log').open('ab') as log:
            for retry in range(2):
                try:
                    code = subprocess.run(args, cwd=ROOT, env=encoding_env, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                          timeout=int(os.environ.get('ICL037_ENCODING_TIMEOUT_SEC', '900'))).returncode
                except subprocess.TimeoutExpired:
                    code = 124
                if code == 0:
                    break
                time.sleep(2)
        result = read(captured / 'result.json')
        if code:
            result.update(success=False, error=f'Offline encoding exited {code}; see {captured.with_suffix(".encode.log").name}')
    if code == 0 and result.get('success'):
        copy_replay_inputs(planned, captured)
    return code, result


def attempt(gpu, family, seed, *, qualification=False):
    directory = REPORTS / 'qualification' if qualification else REPORTS
    parent = directory / f'family{family}' / f'seed{seed}'
    planned, captured = parent / 'planned', parent / 'capture'
    with admission(gpu) as granted:
        if not granted:
            return None
        parent.mkdir(parents=True, exist_ok=False)
        plan_code, plan = worker(gpu, family, seed, planned)
    capture_code, result = None, {}
    if plan_code == 0 and plan.get('success') and plan.get('complete_task'):
        capture_code, result = render_plan(gpu, family, seed, planned, captured)
    summary = accept(gpu, family, seed, captured, captured, capture_code, result, capture_code, result)
    summary.update(plan_exit=plan_code, plan_error=plan.get('error'))
    save(parent / 'attempt.json', summary)
    return captured if summary['accepted'] else None


def status(rows, phase, inflight):
    count = Counter(row['family'] for row in rows)
    save(REPORTS / 'status.json', {'phase': phase, 'pid': os.getpid(), 'validated': len(rows),
                                  'target': 75, 'counts': {family: count[family] for family in FAMILIES},
                                  'inflight': inflight})


def qualified():
    proof = read(REPORTS / 'pilot_gate.json')
    rows = proof.get('qualification', [])
    if len({row['layout_sha256'] for row in rows}) < 10 or {row['family'] for row in rows} != set(FAMILIES):
        raise ValueError('Qualification needs ten complete recordings across all layout families')
    if any(not row['capture_passed'] or not row['replay_passed'] for row in rows):
        raise ValueError('Qualification contains a failed capture or replay')


def layout_spread(rows):
    placements = {name: [] for name in ('bread_shelf', 'toaster', 'plate')}
    groups = dict(bread_shelf='Geometry', toaster='Articulation', plate='Rigid')
    for row in rows:
        episode_id = row.get('episode_id', f"episode_{row['seed']:06d}")
        layout = read(DATASET / episode_id / 'layout.json')
        for name, group in groups.items():
            obj, = layout[group][name]
            x, y, _ = obj['default_pos']
            w, qx, qy, qz = obj['default_ori']
            yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy**2 + qz**2)))
            placements[name].append((x, y, yaw))
    return {name: {axis: [min(values), max(values)] for axis, values in
                   zip(('x_m', 'y_m', 'yaw_deg'), zip(*points))}
            for name, points in placements.items()}


def promote(captured, rows, inventory):
    row = read(captured / 'acceptance.json')
    if row['layout_sha256'] in inventory:
        return
    episode_id = f"episode_{row['seed']:06d}"
    if (DATASET / episode_id).exists():
        episode_id += f"_family{row['family']}"
    target = DATASET / episode_id
    if target.exists():
        raise ValueError(f'A different episode already uses the same seed and family: {target.name}')
    row['episode_id'] = episode_id
    save(captured / 'acceptance.json', row)
    captured.replace(target)
    inventory.add(row['layout_sha256'])
    rows.append(row)


def adopt(gpu, source, *, record=False):
    source = source.resolve()
    if not source.is_relative_to(ROOT / 'reports'):
        raise ValueError('Only episodes under the task reports directory can be adopted')
    result = read(source / 'result.json')
    family, seed = result['family'], result['seed']
    rows = inspect()
    inventory = {row['layout_sha256'] for row in rows}
    if result['layout_sha256'] in inventory:
        return
    if family not in FAMILIES or any(row['family'] == family and row['seed'] == seed for row in rows):
        raise ValueError('Recording family or seed conflicts with the dataset')
    recovery_dir = REPORTS / 'adoption' / f'family{family}' / f'seed{seed}'
    recovery_dir.mkdir(parents=True, exist_ok=True)
    if not result.get('success') or not result.get('complete_task'):
        raise ValueError('The source has no completed physical rollout')
    status(rows, 'recording_verified_plan' if record else 'replaying_capture',
           [{'gpu': gpu, 'family': family, 'seed': seed}])
    if record:
        replay = captured = recovery_dir / f'capture_{time.time_ns()}'
        code, reproduced = render_plan(gpu, family, seed, source, captured)
        proof = accept(gpu, family, seed, captured, replay, code, reproduced, code, reproduced)
    else:
        captured = source
        replay = recovery_dir / f'replay_{time.time_ns()}'
        replay_code, reproduced = None, {}
        if result.get('dataset_validation', {}).get('passed'):
            with admission(gpu) as granted:
                if granted:
                    replay_code, reproduced = worker(gpu, family, seed, replay, replay=captured)
        proof = accept(gpu, family, seed, captured, replay, 0, result, replay_code, reproduced)
    save(replay.with_suffix('.json'), proof)
    if not proof['accepted']:
        raise RuntimeError('Recording did not pass capture and independent replay validation')
    promote(captured, rows, inventory)
    status(rows, 'episode_adopted', [])


def qualify(gpus, max_attempts):
    rows = inspect()
    inventory = {row['layout_sha256'] for row in rows}
    for proof in sorted((REPORTS / 'qualification').glob('family*/seed*/capture/acceptance.json')):
        path = proof.parent
        promote(path, rows, inventory)
    collect(gpus, rows, inventory, target=2, qualification=True, max_attempts=max_attempts)
    if any(sum(row['family'] == family for row in rows) < 2 for family in FAMILIES):
        status(rows, 'qualification_incomplete', [])
        return
    save(REPORTS / 'pilot_gate.json', {'qualification': [
        dict(row, capture_passed=True, replay_passed=True) for row in rows]})
    status(rows, 'qualified', [])


def supervise(gpus):
    qualified()
    rows = inspect()
    inventory = {row['layout_sha256'] for row in rows}
    for proof in sorted(REPORTS.glob('family*/seed*/capture/acceptance.json')):
        promote(proof.parent, rows, inventory)
    collect(gpus, rows, inventory, target=TARGET_PER_FAMILY)
    phase = 'complete' if len(rows) == 75 else 'paused'
    if phase == 'complete':
        save(DATASET / 'manifest.json', {'task': 'ICL037', 'profile': 'clean', 'validated': len(rows),
                                         'dataset_revision': DATASET_REVISION,
                                         'layout_spread': layout_spread(rows),
                                         'episodes': sorted(rows, key=lambda row: row['seed'])})
    status(rows, phase, [])


def collect(gpus, rows, inventory, *, target, qualification=False, max_attempts=None):
    from concurrent.futures import FIRST_COMPLETED, wait

    stage = REPORTS / 'qualification' if qualification else REPORTS
    seeds = {int(path.name.removeprefix('seed')) for path in stage.glob('family*/seed*')}
    next_seed = 1 + max({37019 if qualification else 37099, *seeds, *(row['seed'] for row in rows)})
    active = {}
    free = list(gpus)
    attempted = 0
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        while True:
            stopped = (REPORTS / 'STOP').exists()
            counts = Counter(row['family'] for row in rows)
            counts.update(item['family'] for item in active.values())
            for gpu in list(free):
                if stopped or (max_attempts is not None and attempted >= max_attempts):
                    break
                family = min(FAMILIES, key=lambda key: counts[key])
                if counts[family] >= target:
                    break
                seed = next_seed
                next_seed += 1
                future = pool.submit(attempt, gpu, family, seed, qualification=qualification)
                active[future] = {'gpu': gpu, 'family': family, 'seed': seed}
                counts[family] += 1
                free.remove(gpu)
                attempted += 1
            phase = 'qualifying' if qualification else 'collecting'
            status(rows, 'draining' if stopped else phase, list(active.values()))
            if not active:
                break
            completed, _ = wait(tuple(active), return_when=FIRST_COMPLETED)
            for task in completed:
                item = active.pop(task)
                free.append(item['gpu'])
                captured = task.result()
                if captured is None:
                    continue
                promote(captured, rows, inventory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', required=True, type=int, nargs='+')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--qualify', action='store_true')
    modes.add_argument('--qualify-and-collect', action='store_true',
                       help='Continue to production when qualification is verified')
    parser.add_argument('--include-plan', type=Path, action='append', default=[],
                        help='Record this completed physics rollout before qualification')
    parser.add_argument('--max-attempts', type=int, help='Optional bound for a qualification batch')
    modes.add_argument('--adopt', type=Path, help='Independently replay and accept an existing complete capture')
    modes.add_argument('--render-plan', type=Path, help='Record and validate an existing complete physics rollout')
    args = parser.parse_args()
    if not 1 <= len(args.gpu) <= 4 or len(set(args.gpu)) != len(args.gpu) or min(args.gpu) < 0:
        parser.error('Select one to four different physical GPU indices')
    if args.include_plan and not args.qualify_and_collect:
        parser.error('--include-plan requires --qualify-and-collect')
    REPORTS.mkdir(parents=True, exist_ok=True)
    DATASET.mkdir(parents=True, exist_ok=True)
    with (REPORTS / 'supervisor.lock').open('a') as lock:
        mode = fcntl.LOCK_EX if args.qualify_and_collect else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(lock, mode)
        if args.render_plan:
            adopt(args.gpu[0], args.render_plan, record=True)
        elif args.adopt:
            adopt(args.gpu[0], args.adopt)
        elif args.qualify_and_collect:
            for source in args.include_plan:
                if (REPORTS / 'STOP').exists():
                    return
                try:
                    adopt(args.gpu[0], source, record=True)
                except RuntimeError as error:
                    print(f'Could not accept {source}: {error}', flush=True)
            if not (REPORTS / 'pilot_gate.json').is_file():
                qualify(args.gpu, args.max_attempts)
            if (REPORTS / 'pilot_gate.json').is_file() and not (REPORTS / 'STOP').exists():
                supervise(args.gpu)
        elif args.qualify:
            qualify(args.gpu, args.max_attempts)
        else:
            supervise(args.gpu)


if __name__ == '__main__':
    main()
