"""Collect and independently audit 75 Hard replays from the reviewed ICL016 layouts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time

from collect_replays import EXPECTED
from install_replay import EPISODES, ROOT, read, sha, write


RUN = ROOT / 'hard_collection_revised_20261215'
OUTPUT = RUN / 'episodes'
LOGS = RUN / 'logs'
PROFILE = 'icl016_shared_hard_v8_xiclbench_source_pure_rgb'


@contextmanager
def lease(path, *, block=False):
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def complete(session):
    folder = OUTPUT / session
    if not (folder / 'replay_audit.json').is_file():
        return False
    audit = read(folder / 'replay_audit.json')
    scene = audit.get('hard_scene_validation', {})
    clearance = scene.get('full_trace_arm_clearance_m')
    sides = scene.get('lateral_table_counts', [])
    return (audit.get('session') == session and audit.get('passed') is True
            and scene.get('profile') == PROFILE
            and isinstance(clearance, (int, float)) and clearance >= 0
            and len(sides) == 2 and min(sides) >= 2)


def refresh():
    with lease(RUN / 'status.lock', block=True):
        done = [session for session in EXPECTED if complete(session)]
        write(RUN / 'status.json', dict(
            task_id='ICL016', profile='hard', pipeline=PROFILE, passed=len(done),
            target=len(EXPECTED), status='completed' if len(done) == len(EXPECTED) else 'running',
            pending_sessions=[session for session in EXPECTED if session not in done],
            updated_at=datetime.now(timezone.utc).isoformat()))
        return done


def requeue_unbalanced():
    archive = RUN / 'balance_revision'
    archive.mkdir(exist_ok=True)
    for session in EXPECTED:
        with lease(LOGS / f'{session}.lock') as claimed:
            if not claimed or not complete(session):
                continue
            directory = OUTPUT / session
            plan = read(directory / 'hard_scene.json')
            centers = [(row['normalized_image_bounds'][0] + row['normalized_image_bounds'][2]) / 2
                       for row in plan['head_view_validation']['distractors']]
            if min(sum(x < .45 for x in centers), sum(x > .55 for x in centers)) >= 2:
                continue
            directory.rename(archive / f'{session}_{time.time_ns()}')
            print(f'Queued {session} for balanced table coverage', flush=True)
    refresh()


def render(session, gpu, slot):
    output = OUTPUT / session
    work = sorted(OUTPUT.glob(f'.{session}.writing_*'), key=lambda d: d.stat().st_mtime)
    # An interrupted run is recoverable only if all five streams have finished.
    work = [item for item in work
            if all((item / name).is_file() for name in ('video_frames.jsonl', 'render_acquisition.json'))]
    command = ['bash', 'run_native.sh', 'replay_capture.py', '--hard', '--gpu', str(gpu),
               '--source', str(EPISODES / session), '--output', str(output)]
    if work:
        recover = work[-1]
        if 'hard_scene_sha256' in read(recover / 'render_acquisition.json'):
            command.extend(['--recover', str(recover)])
    log = LOGS / f'{session}_{slot}_{time.time_ns()}.log'
    with log.open('x') as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, ICL016_CACHE_SLOT=slot), start_new_session=True)
        try:
            process.wait(timeout=24 * 60 * 60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if not complete(session):
            if '--recover' in command and recover.exists():
                (RUN / 'interrupted').mkdir(exist_ok=True)
                recover.rename(RUN / 'interrupted' / recover.name)
            raise RuntimeError(f'{session} capture exited {process.returncode}. See {log}')


def worker(gpu, slot):
    with lease(LOGS / f'{slot}.lock') as acquired:
        if not acquired:
            raise RuntimeError(f'Worker {slot} already active')
        retry_after = {}
        while len(refresh()) < len(EXPECTED):
            for session in EXPECTED:
                if complete(session) or time.monotonic() < retry_after.get(session, 0):
                    continue
                with lease(LOGS / f'{session}.lock') as claimed:
                    if not claimed or complete(session):
                        continue
                    if shutil.disk_usage(RUN).free < 2 * 1024**3:
                        break
                    print(f'Start {session} on GPU{gpu}', flush=True)
                    try:
                        render(session, gpu, slot)
                    except (OSError, ValueError, RuntimeError) as exc:
                        print(exc, flush=True)
                        retry_after[session] = time.monotonic() + 180
                    break
            else:
                time.sleep(8)
                continue
            time.sleep(1)


def audit_session(session):
    import pyarrow.parquet as pq
    from audit_clean import audit
    from hard_profile import audit_full_arm_clearance, lateral_coverage, validate_scene
    import numpy as np

    directory = OUTPUT / session
    ep = read(directory / 'episode.json')
    source = EPISODES / session
    clean = read(source / 'episode.json')
    if any(ep[field] != clean[field] for field in ('seed', 'layout', 'human_reference', 'layout_shift_xy_m')):
        raise ValueError(f'{session} no longer matches its ICL016 source layout')
    replay = ep['recorded_state_replay']
    if (replay['source'] != str(source.relative_to(ROOT))
            or sha(source / 'trajectory.jsonl') != replay['physics_trajectory_sha256']
            or sha(directory / 'trajectory.jsonl') != replay['physics_trajectory_sha256']
            or sha(source / 'video_frames.jsonl') != replay['frame_index_sha256']):
        raise ValueError(f'{session} measured motion or frame index changed')
    with (source / 'video_frames.jsonl').open() as original, (directory / 'video_frames.jsonl').open() as hard:
        for clean_row, hard_row in zip(map(json.loads, original), map(json.loads, hard), strict=True):
            if any(clean_row[key] != hard_row[key] for key in ('frame', 'step', 'time_s')):
                raise ValueError(f'{session} camera timing changed')
    for name in ('joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet'):
        if not pq.read_table(directory / name).equals(pq.read_table(source / name)):
            raise ValueError(f'{session} {name} differs from the verified PhysX source')
    result = audit(directory, session)
    result['hard_scene_validation'] = validate_scene(directory, ep)
    plan = ep['hard_scene']
    rectangles = np.asarray([row['normalized_image_bounds']
                             for row in plan['head_view_validation']['distractors']])
    sides = lateral_coverage(rectangles)
    if min(sides) < 2 or plan.get('lateral_table_counts', sides) != sides:
        raise ValueError(f'{session} has too few distractors on one side of the visible table: {sides}')
    result['hard_scene_validation']['lateral_table_counts'] = sides
    result['hard_scene_validation']['full_trace_arm_clearance_m'] = audit_full_arm_clearance(
        directory, plan['distractors'], plan['placement']['tabletop_z'])
    return result


def audit_batch():
    if set(p.name for p in OUTPUT.iterdir() if p.is_dir() and not p.name.startswith('.')) != set(EXPECTED):
        raise ValueError('Hard episode inventory is incomplete')
    report = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {session: pool.submit(audit_session, session) for session in EXPECTED}
        for session, job in jobs.items():
            try:
                report.append(job.result())
            except Exception as exc:
                report.append(dict(session=session, passed=False, error=str(exc)))
            if len(report) % 10 == 0 or len(report) == len(EXPECTED):
                print(f'Checked {len(report)}/{len(EXPECTED)} Hard episodes', flush=True)
    passed = [row for row in report if row['passed']]
    scenes = [row['hard_scene_validation'] for row in passed]
    summary = dict(expected=len(EXPECTED), passed=len(passed), profile=PROFILE,
                   cameras=sum(row['camera_count'] for row in passed),
                   synchronized_frames=sum(row['video_frames']['cam_head'] for row in passed),
                   depth_rows=sum(row['depth_total_rows'] for row in passed),
                   physics_states=sum(row['physics_samples'] for row in passed),
                   table_colors=dict(Counter(scene['table_style'] for scene in scenes)),
                   lighting=dict(Counter(scene['light'] for scene in scenes)),
                   splits=dict(Counter(scene['split'] for scene in scenes)),
                   clutter_counts=dict(Counter(scene['distractors'] for scene in scenes)),
                   audited_at=datetime.now(timezone.utc).isoformat(), episodes=report)
    write(RUN / 'delivery_audit.json', summary)
    print(f'{len(passed)}/{len(EXPECTED)} Hard episodes passed')
    return len(passed) == len(EXPECTED)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--gpu', type=int, choices=(0, 2, 6, 7))
    command.add_argument('--status', action='store_true')
    command.add_argument('--audit', action='store_true')
    command.add_argument('--requeue-unbalanced', action='store_true')
    parser.add_argument('--slot')
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.status:
        print(f'{len(refresh())}/{len(EXPECTED)} Hard episodes installed')
    elif args.audit:
        raise SystemExit(not audit_batch())
    elif args.requeue_unbalanced:
        requeue_unbalanced()
    else:
        slot = args.slot or f'gpu{args.gpu}_worker'
        if not slot.replace('_', '').isalnum():
            parser.error('Invalid cache slot name')
        worker(args.gpu, slot)
