"""Collect and atomically archive verified ICL022 Hard episodes on up to four GPUs."""
from xiclbench.paths import expand_path
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import suppress
import fcntl
import hashlib
import math
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from collect_clean import ROOT, TransientWorkerError, avoid_initial_pan_overlap, existing_task_worker, gpu_memory, host_memory, now, read, run_worker, write
from validate_clean import check, planned_front_contact
REPORT = ROOT / 'reports/hard_batch'
ATTEMPTS = REPORT / 'attempts'
ARCHIVE = Path(expand_path('${XICLBENCH_DATA_ROOT}/sim/ICL022_sweep_blocks_into_dustpan/hard'))
MANIFEST = ROOT / 'layouts/hard/source_index.json'
POOL_PATH = ROOT / 'inputs/hard/clutter_pool.json'
GIB = 1024 ** 3
GRASPS = (('-.041', ('80', '67', '90', '55'), ('80', '68', '55')), ('-.029', ('73', '80', '67', '55'), ('68', '80', '55')), ('-.046', ('67', '80', '55', '90'), ('55', '68', '80')), ('-.020', ('80', '73', '67', '55'), ('72', '62', '82')), ('-.049', ('47', '55', '62', '67', '73'), ('62', '72', '55', '82')), ('-.036', ('62', '73', '78', '54'), ('68', '55', '80')), ('-.055', ('55', '65', '77', '85'), ('76', '60', '53')), ('-.025', ('60', '72', '79', '88'), ('66', '57', '87')), ('-.061', ('45', '57', '72', '83'), ('57', '66', '82')))

def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def physics_is_usable(path, row):
    if not (path / 'result.json').is_file() or not (path / 'control_250hz.jsonl').is_file():
        return False
    result = read(path / 'result.json')
    if not all((result.get(field) for field in ('success', 'result_complete', 'strict_success'))) or result.get('suite') != 'hard' or result.get('source_id') != row['source_id'] or (not planned_front_contact(result)) or (file_hash(path / 'source_layout.json') != row['layout_sha256']):
        return False
    if (path / 'object_state_30hz.jsonl').is_file():
        from audit_sweep_motion import audit
        if audit(path)['requires_recollection']:
            return False
    return True

def plan_options(row, variant, prior):
    grip, pitches, pan_pitches = GRASPS[variant % len(GRASPS)]
    args = ['--asset-profile', 'beveled', '--grip-at-x', grip, '--grasp-pitches', *pitches, '--pan-grasp-pitches', *pan_pitches]
    if variant % 2:
        args.append('--near-sweep-first')
    if variant >= 12 and variant % 2 == 0:
        args.append('--skip-review-adjustment')
    if variant < 3 or not prior:
        return args
    evidence = None
    error = ''
    for path in reversed(prior):
        message = read(path).get('error', '').lower()
        if any((word in message for word in ('unreachable', 'curobo', 'staging position', 'sweep route', 'grasp_pan: tracking', 'steady_pan_approach: tracking', 'dustpan holding attempt', 'no plan remains in the measured bristle band', 'overlapping workspace'))):
            evidence, error = (path, message)
            break
    if not evidence:
        return args
    layout = read(ROOT / row['layout'])
    roles = read(ROOT / 'layouts/hard/action_roles.json')[f"{row['index']:03}"]
    poses = layout['poses']
    target = None
    if any((token in error for token in ('grasp', 'dustpan holding attempt', 'steady_pan_approach', 'overlapping workspace'))):
        target = 'broom_shovel' if any((k in error for k in ('pan', 'dustpan'))) else 'broom'
        arm = roles['pan_arm' if target == 'broom_shovel' else 'brush_arm']
    else:
        arm = roles['brush_arm']
        for name in ('cube_red', 'cube_yellow', 'cube_teal'):
            if name in error:
                target = name
                break
    side = 2 * arm - 1
    if target:
        x, y = poses[target]['position_m']
        if target.startswith('cube_'):
            pan = poses['broom_shovel']['position_m']
            if variant >= 9:
                direction = ((-x * 0.28, -0.018), (side * 0.028, -0.018), (side * 0.039, 0.008), (-x * 0.44, -0.037), (side * 0.02, 0.028), (-side * 0.022, -0.018))[variant % 6]
                dx, dy = direction
            elif math.dist((x, y), pan) < 0.13:
                dx = (x - pan[0]) * 0.44
                dy = (y - pan[1]) * 0.44
            else:
                dx = side * (0.018 if variant < 6 else 0.034)
                dy = -0.014 if variant < 6 else -0.025
            limit = 0.056
            ratio = min(1.0, limit / max(math.hypot(dx, dy), 1e-05))
            shift = avoid_initial_pan_overlap(poses, target, dx * ratio, dy * ratio)
            if shift is None:
                return args
            dx, dy = shift
        else:
            dx = side * (0.026 if variant < 6 else 0.049)
            dy = -0.016 if y > -0.2 else 0.012
            if variant >= 9:
                dx, dy = ((side * 0.031, -0.035), (-x * 0.24, -0.044), (side * 0.046, 0.023), (side * 0.061, -0.018), (-side * 0.024, -0.025), (side * 0.025, 0.029))[variant % 6]
                limit = 0.071 if target == 'broom_shovel' else 0.056
                ratio = min(1.0, limit / max(math.hypot(dx, dy), 1e-05))
                dx, dy = (dx * ratio, dy * ratio)
            if variant >= 6:
                yaw = poses[target]['yaw_rad']
                shift = min((-8, 8), key=lambda d: side * math.cos(yaw + math.radians(d)))
                args += ['--layout-pan-yaw-deg' if target == 'broom_shovel' else '--layout-broom-yaw-deg', str(shift)]
        args += ['--layout-object', target]
    else:
        dx = side * 0.013
        dy = -0.021 if variant % 3 else -0.044
    return args + ['--layout-shift-m', f'{dx:.5f}', f'{dy:.5f}', '--prior-unreachable', str(evidence)]

def launch(gpu, slot, row, directory, extra):
    command = ['bash', str(ROOT / 'tools/run_isolated.sh'), str(gpu), 'tools/human_sweep_expert.py', '--gpu', str(gpu), '--hard', '--layout-id', str(row['index']), '--output', str(directory), *extra]
    code = run_worker(command, slot, directory.with_suffix('.log'), (directory,), 2100)
    if code:
        path = directory / 'result.json'
        detail = read(path).get('error') if path.is_file() else None
        if not detail:
            raise TransientWorkerError(f'Worker failed before a completed rollout, exit {code}')
        if any((token in detail for token in ('an illegal memory access', 'device-side assert triggered', 'CUDA out of memory', 'Failed to allocate'))):
            raise TransientWorkerError(detail)
        raise RuntimeError(detail)

def verify_scene(capture, row):
    result = read(capture / 'result.json')
    source = read(capture / 'source_layout.json')
    scene = read(capture / 'hard_scene.json')
    pool = read(POOL_PATH)
    split = 'train' if row['index'] < 50 else 'eval'
    assets = [item['asset']['id'] for item in scene['distractors']]
    applied = scene['applied_table']
    if result.get('suite') != 'hard' or scene['status'] != 'applied' or scene['source_id'] != source['source_id'] or (scene['source_id'] != row['source_id']) or (scene['plan_sha256'] != result['hard_scene']['plan_sha256']) or (scene['overrides_sha256'] != file_hash(capture / scene['overrides_file'])) or (scene['table']['kind'] != 'solid') or (scene['table']['texture_file'] is not None) or (scene['table']['base_color_rgb'] != source['table_rgb_srgb']) or (applied['mapped_meshes'] != 0) or (len(set(assets)) != len(assets)) or (not 9 <= len(assets) <= 11) or (not set(assets) <= set(pool['pools'][split])) or (scene['config']['clutter_pool_sha256'] != pool['pool_sha256']):
        raise ValueError('Shared Hard scene, native table, or source evidence failed validation')
    return dict(split=split, hard_scene_sha256=file_hash(capture / 'hard_scene.json'), plan_sha256=scene['plan_sha256'], hard_distractors=assets, table_rgb_srgb=scene['table']['base_color_rgb'], lighting=scene['lighting_generalization'], source_head_clip=source['source_clip'], source_clip_sha256=source['clip_sha256'])

def archived(row):
    target = ARCHIVE / f"episode_{row['index']:03}"
    if not target.is_dir():
        return None
    record = read(target / 'acceptance.json')
    if record['source_id'] != row['source_id'] or record['source_layout_sha256'] != row['layout_sha256'] or (not record['video_decoded']) or (file_hash(target / 'result.json') != record['result_sha256']) or (file_hash(target / 'hard_scene.json') != record['hard_scene_sha256']):
        raise ValueError(f'Existing NAS episode does not match the accepted source: {target}')
    return record

def publish(capture, row, physics, evidence):
    key = f"episode_{row['index']:03}"
    destination = ARCHIVE / key
    if destination.exists():
        return archived(row)
    write(capture / 'acceptance.json', evidence)
    hashes = {path.name: file_hash(path) for path in sorted(capture.iterdir()) if path.is_file()}
    write(capture / 'file_sha256.json', hashes)
    temporary = ARCHIVE / f'.{key}.icl022.partial'
    temporary.mkdir(exist_ok=True)
    for name, expected in {**hashes, 'file_sha256.json': file_hash(capture / 'file_sha256.json')}.items():
        path = temporary / name
        if not path.is_file() or file_hash(path) != expected:
            shutil.copy2(capture / name, path)
        if file_hash(path) != expected:
            raise RuntimeError(f'NAS copy differs for {name}: {temporary}')
    if {path.name for path in temporary.iterdir()} != {*hashes, 'file_sha256.json'}:
        raise RuntimeError(f'Unexpected files in NAS staging directory: {temporary}')
    temporary.rename(destination)
    archived(row)
    shutil.rmtree(capture)
    return evidence

def annotate(attempt, error, **fields):
    write(attempt / 'attempt.json', dict(error=error, time=now(), **fields))

def verify_live_capture(gpu, slot, row, capture, directory):
    physical = directory / 'live_physics'
    physical.mkdir()
    for name in ('result.json', 'layout.json', 'source_layout.json', 'control_250hz.jsonl'):
        shutil.copy2(capture / name, physical / name)
    verified = directory / 'live_replay_verified'
    launch(gpu, slot, row, verified, ['--replay', str(physical)])
    report = verified / 'result.json'
    write(capture / 'live_replay_verification.json', dict(result=str(report.relative_to(ROOT)), result_sha256=file_hash(report), controls_sha256=file_hash(physical / 'control_250hz.jsonl')))
    return physical

def execute(gpu, slot, row, variant):
    locks = REPORT / 'layout_locks'
    locks.mkdir(exist_ok=True)
    with (locks / f"{row['index']:03}.lock").open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return archived(row) or execute_locked(gpu, slot, row, variant)

def execute_locked(gpu, slot, row, variant):
    key = f"{row['index']:03}"
    history = sorted(ATTEMPTS.glob(f'{key}_*'))
    replay_failures = {}
    for attempt in history:
        status = attempt / 'attempt.json'
        if status.is_file():
            record = read(status)
            if record.get('reject_motion') or ('Dustpan grip was lost' in record.get('error', '') and (attempt / 'capture/result.json').is_file()):
                trajectory_key = record['physics']
                replay_failures[trajectory_key] = replay_failures.get(trajectory_key, 0) + 1
    directory = ATTEMPTS / f'{key}_{time.time_ns()}'
    directory.mkdir(parents=True)
    prior = [d / 'physics/result.json' for d in history if (d / 'physics/result.json').is_file()]
    physics = next((p.parent for p in reversed(prior) if replay_failures.get(str(p.parent), 0) < 2 and physics_is_usable(p.parent, row)), None)
    try:
        for old in reversed(history):
            ready = old / 'capture'
            if not (ready / 'acceptance.json').is_file():
                continue
            evidence = read(ready / 'acceptance.json')
            if evidence['source_id'] == row['source_id'] and evidence['source_layout_sha256'] == row['layout_sha256']:
                return publish(ready, row, physics, evidence)
        capture = directory / 'capture'
        use_live = physics is None and variant >= 9 and (sum(replay_failures.values()) >= 2) and (variant % 3 == 0)
        if use_live:
            launch(gpu, slot, row, capture, ['--record', *plan_options(row, variant, prior)])
            physics = verify_live_capture(gpu, slot, row, capture, directory)
        else:
            if physics is None:
                physics = directory / 'physics'
                launch(gpu, slot, row, physics, plan_options(row, variant, prior))
                if not physics_is_usable(physics, row):
                    raise ValueError('Physical sweep failed the front-contact or motion audit')
            options = ['--record', '--replay', str(physics)]
            if not replay_failures.get(str(physics)):
                options.append('--restore-replay-state')
            launch(gpu, slot, row, capture, options)
        evidence = check(capture, row)
        evidence.update(verify_scene(capture, row), gpu=gpu, slot=slot, archive=f'episode_{key}', physics_result=str((physics / 'result.json').relative_to(ROOT)))
        return publish(capture, row, physics, evidence)
    except (TransientWorkerError, RuntimeError, ValueError, OSError) as exc:
        text = str(exc)
        reject_motion = any((k in text for k in ('ineffective sweep', 'uncommitted dustpan', 'Replayed pan', 'Dustpan grip was lost', 'front-contact or motion audit', 'Stable containment')))
        annotate(directory, text, gpu=gpu, slot=slot, variant=variant, physics=str(physics), reject_motion=reject_motion, transient=isinstance(exc, TransientWorkerError))
        capture = directory / 'capture'
        if capture.is_dir() and (not (capture / 'acceptance.json').is_file()):
            for path in capture.iterdir():
                if path.suffix in ('.mp4', '.parquet', '.jsonl'):
                    path.unlink()
        raise

def update_status(rows, accepted, failures, active, phase):
    index = dict(task='ICL022', suite='hard', expected=75, accepted=len(accepted), updated=now(), episodes=sorted(accepted.values(), key=lambda row: row['index']))
    write(REPORT / 'index.json', index)
    write(REPORT / 'status.json', dict(phase=phase, expected=75, source_layouts=len(rows), accepted=len(accepted), active=active, failed=failures, updated=now()))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', nargs='+', type=int, default=[0, 2, 5, 6])
    parser.add_argument('--slots-per-gpu', type=int, choices=(1, 2), default=2)
    parser.add_argument('--max-attempts', type=int, default=9)
    parser.add_argument('--only', nargs='+', type=int)
    args = parser.parse_args()
    if not 1 <= len(set(args.gpus)) == len(args.gpus) <= 4 or any((not 0 <= gpu < 8 for gpu in args.gpus)):
        parser.error('Use one to four distinct physical GPUs')
    with (REPORT / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)

def run(args):
    rows = {row['index']: row for row in read(MANIFEST)['episodes']}
    wanted = set(rows) if args.only is None else set(args.only)
    if not wanted <= set(rows):
        raise ValueError(f'Missing source layouts {sorted(wanted - set(rows))}')
    present = {path.name for path in ARCHIVE.iterdir()}
    accepted = {idx: archived(row) for idx, row in rows.items() if f'episode_{idx:03}' in present}
    if len({record['source_id'] for record in accepted.values()}) != len(accepted):
        raise ValueError('NAS episodes must be one-to-one with their human sources')
    failures = {}
    attempts = {idx: sum((1 for path in ATTEMPTS.glob(f'{idx:03}_*/attempt.json') if not read(path).get('transient'))) for idx in wanted}
    queue = deque(sorted(wanted - accepted.keys(), key=lambda idx: (attempts[idx], idx)))
    workers = {}
    warmed = {}
    slots = [(gpu, slot) for slot in range(args.slots_per_gpu) for gpu in args.gpus]
    drain = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: drain.set())
    signal.signal(signal.SIGINT, lambda *_: drain.set())
    accept_count = None
    with ThreadPoolExecutor(len(slots)) as pool:
        while queue and (not drain.is_set()) or workers:
            if workers:
                done, _ = wait(workers, timeout=8, return_when=FIRST_COMPLETED)
                for future in done:
                    gpu, slot, idx = workers.pop(future)
                    try:
                        accepted[idx] = future.result()
                        failures.pop(str(idx), None)
                        print(f'{now()} archived {idx:03}, {len(accepted)}/75', flush=True)
                    except (TransientWorkerError, RuntimeError, ValueError, OSError) as exc:
                        failures[str(idx)] = str(exc)
                        if not isinstance(exc, TransientWorkerError):
                            attempts[idx] += 1
                        if attempts[idx] < args.max_attempts:
                            queue.append(idx)
                        print(f'{now()} {idx:03} GPU {gpu}/{slot}, attempt {attempts[idx]}: {exc}', flush=True)
            if queue and (not drain.is_set()):
                try:
                    memory = gpu_memory()
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f'{now()} GPU telemetry unavailable: {exc}', flush=True)
                    memory = {}
                for gpu, slot in slots:
                    if not queue:
                        break
                    if any(((gpu, slot) == job[:2] for job in workers.values())) or existing_task_worker(gpu, slot):
                        continue
                    if time.monotonic() - warmed.get(gpu, 0) < 48 or memory.get(gpu, 0) < 19500:
                        continue
                    if host_memory() < max(31, 19 + 7 * len(workers)) or shutil.disk_usage(ROOT).free < (1.1 + 0.64 * len(workers)) * GIB:
                        continue
                    idx = queue.popleft()
                    future = pool.submit(execute, gpu, slot, rows[idx], attempts[idx])
                    workers[future] = (gpu, slot, idx)
                    warmed[gpu] = time.monotonic()
                    print(f'{now()} GPU {gpu}/{slot} collecting {idx:03}, variant {attempts[idx]}', flush=True)
            active = [dict(gpu=gpu, slot=slot, index=idx) for gpu, slot, idx in workers.values()]
            update_status(rows, accepted, failures, active, 'running')
            if accept_count != len(accepted):
                write(ARCHIVE / 'index.json', read(REPORT / 'index.json'))
                accept_count = len(accepted)
            if queue and (not workers) and (not drain.is_set()):
                time.sleep(12)
    phase = 'complete' if len(accepted) == 75 else 'pending'
    update_status(rows, accepted, failures, [], phase)
    write(ARCHIVE / 'index.json', read(REPORT / 'index.json'))
    return 0 if wanted <= accepted.keys() else 1
if __name__ == '__main__':
    raise SystemExit(main())
