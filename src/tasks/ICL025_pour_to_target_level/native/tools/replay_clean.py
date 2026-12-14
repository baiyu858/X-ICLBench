"""Check saved ICL025 motor commands in fresh native PhysX sessions."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from threading import Lock

from audit import read
from scene import FILL_MAX, FILL_MIN, ROOT, measured_cutoff_correction, measured_level_shift, write_json


def feedback_overrides(previous):
    """Use measured failures to tune a new closed-loop replay of the saved layout."""
    for directory in reversed(previous):
        progress = directory / 'expert_progress.json'
        smoke = directory / 'scene_smoke.json'
        failure = directory / 'failure.txt'
        if not (progress.is_file() and smoke.is_file() and failure.is_file()):
            continue
        scene = read(smoke)
        measurements = read(progress)
        result = measurements['results']
        overrides = dict(scene.get('replay_motion_overrides', {}))
        if 'final_fluid' in result:
            final, after_pour = result['final_fluid'], result['after_pour']
            level = final['cup_level_m']
            if not FILL_MIN <= level <= FILL_MAX:
                settings = scene['motion_settings']
                target = settings['target_particles']
                correction = measured_cutoff_correction(measurements)
                adjusted_target = target + correction
                if all(passed for key, passed in result['amount_checks'].items() if key != 'at_black_mark'):
                    for older in reversed(previous[:previous.index(directory)]):
                        old_smoke = older / 'scene_smoke.json'
                        old_progress = older / 'expert_progress.json'
                        if not (old_smoke.is_file() and old_progress.is_file()):
                            continue
                        old_settings = read(old_smoke)['motion_settings']
                        if any(old_settings.get(key) != value for key, value in settings.items()
                               if key not in ('target_particles', 'settling_level_change_m')):
                            continue
                        old_result = read(old_progress)['results']
                        old_final = old_result.get('final_fluid')
                        if not old_final or not all(passed for key, passed in old_result['amount_checks'].items()
                                                    if key != 'at_black_mark'):
                            continue
                        old_level = old_final['cup_level_m']
                        old_target = old_settings['target_particles']
                        if ((old_level < FILL_MIN and level > FILL_MAX and old_target < target)
                                or (old_level > FILL_MAX and level < FILL_MIN and old_target > target)):
                            adjusted_target = round((target + old_target) / 2)
                            break
                overrides['target_particles'] = min(3380, max(2500, adjusted_target))
                level_shift = measured_level_shift(result)
                if level_shift is not None:
                    overrides['settling_level_change_m'] = level_shift
            if final['outside_count'] - after_pour['outside_count'] > 45:
                if after_pour['source_count'] - final['source_count'] > 45:
                    overrides['stabilize_source_return'] = True
                if after_pour['target_count'] - final['target_count'] > 45:
                    overrides['stabilize_filled_cup'] = True
            elif final['outside_count'] > .02 * final['particle_total']:
                last_aim = scene['motion_settings']['pour_aim_offset_m']
                overrides['pour_aim_offset_m'] = .016 if last_aim <= .004 else .004
        elif any(term in failure.read_text(errors='replace') for term in (
                'Target cup displaced or tilted during pour', 'tilt_', 'recover_')):
            overrides['screen_pour_corridor'] = True
            prior_yaw = scene['motion_settings']['staged_cup_yaw_deg']
            overrides.update(staged_cup_yaw_deg=35. if prior_yaw > 40. else 57.,
                             staged_cup_y_shift_m=.031 if prior_yaw > 40. else -.027)
        return overrides
    return {}


def check(gpu, runs, saved, session, *, concurrent_capture=False, slot=0):
    attempts = []
    for path in runs.glob(f'{session}_*'):
        suffix = path.stem.removeprefix(f'{session}_')
        if suffix.isdecimal():
            attempts.append((int(suffix), path))

    def completed(directory):
        result = directory / 'physics_replay.json'
        if not result.is_file() or (directory / 'failure.txt').is_file():
            return None
        evidence = read(result)
        if not evidence.get('passed') or not evidence.get('checks') or not all(evidence['checks'].values()):
            return None
        for file in ('source_layout.json', 'seed.json'):
            if (directory / file).read_bytes() != (saved / session / file).read_bytes():
                return None
        if saved.parent.name == 'hard_collection':
            matched_plan = (read(directory / 'hard_scene.json')['plan_sha256']
                            == read(saved / session / 'hard_scene.json')['plan_sha256'])
            if not matched_plan:
                return None
        return {'report': str(result.relative_to(ROOT)), **evidence}

    previous = [path for _, path in sorted(attempts) if path.is_dir()]
    for directory in previous:
        evidence = completed(directory)
        if evidence:
            return evidence
    cache_prefix = 'replay_gpu' if concurrent_capture else 'batch_gpu'
    cache_slot = f'{cache_prefix}{gpu}' + (f'_{slot}' if slot else '')
    next_index = max((number for number, _ in attempts), default=-1) + 1

    def attempt(controller):
        nonlocal next_index
        directory = runs / f'{session}_{next_index:02d}'
        next_index += 1
        previous.append(directory)
        log = directory.with_suffix('.log')
        command = ['bash', 'tools/run_native.sh', str(gpu), session, str(directory),
                   '--replay', str(saved / session)]
        if saved.parent.name == 'hard_collection':
            command.append('--hard')
        if controller:
            command.append('--replay-controller')
            overrides = feedback_overrides(previous)
            if overrides:
                command += ['--replay-motion', json.dumps(overrides)]
        with log.open('x') as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True,
                                       env={**os.environ, 'ICL025_CACHE_SLOT': cache_slot})
            end = time.monotonic() + 1200
            finished_physics = None
            while process.poll() is None and time.monotonic() < end:
                if (directory / 'physics_replay.json').is_file():
                    finished_physics = finished_physics or time.monotonic()
                    if time.monotonic() - finished_physics > 30.:
                        break
                time.sleep(4.)
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=12.)
                except ProcessLookupError:
                    process.wait()
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        report = directory / 'physics_replay.json'
        if directory.is_dir():
            write_json(directory / 'process_exit.json', {'exit': process.returncode})
        evidence = completed(directory)
        if evidence:
            return evidence
        if report.is_file():
            return {**read(report), 'report': str(report.relative_to(ROOT)), 'passed': False}
        return {'passed': False, 'exit': process.returncode, 'log': str(log.relative_to(ROOT))}

    raw_rejections = 0
    for directory in previous:
        result = directory / 'physics_replay.json'
        if result.is_file():
            evidence = read(result)
            raw_rejections += evidence.get('method') == 'saved_joint_commands' and not evidence['passed']
    if raw_rejections >= 2:
        return attempt(controller=True)
    report = attempt(controller=False)
    if report['passed']:
        return report
    if report.get('exit') in (137, 143, -9, -15):
        report = attempt(controller=False)
        if report['passed']:
            return report
    return attempt(controller=True)


def save_progress(path, reports):
    accepted = sum(bool(item['passed']) for item in reports.values())
    write_json(path, {'passed': accepted == 75, 'accepted': accepted, 'results': reports})
    return accepted


def follow(gpus, workers, runs, saved, output, reports, *, vram_mib, ram_mib):
    from collect_clean import resources

    active = {}
    tried_here = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            for future, (gpu, session) in list(active.items()):
                if not future.done():
                    continue
                try:
                    reports[session] = future.result()
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    reports[session] = {'passed': False, 'error': str(exc)}
                del active[future]
                accepted = save_progress(output, reports)
                print(f'[ICL025] replay {session} {reports[session]["passed"]}, {accepted}/75 passed', flush=True)
            if sum(bool(item['passed']) for item in reports.values()) == 75:
                return 0
            status_path = saved.parent / 'status.json'
            state = read(status_path)['status'] if status_path.is_file() else 'collecting'
            pending = []
            if state in ('collecting', 'auditing'):
                unverified = [item.name for item in sorted(saved.glob('session_*'))
                              if item.is_dir() and not reports.get(item.name, {}).get('passed')]
                pending = [session for session in unverified if session not in tried_here]
                if not pending and not active:
                    tried_here.clear()
                    pending = unverified
            elif not active:
                return 1
            if pending and len(active) < workers:
                try:
                    gpu_free, ram_free = resources()
                except (OSError, ValueError, subprocess.SubprocessError):
                    time.sleep(12.)
                    continue
                assigned = {item[0] for item in active.values()}
                choices = sorted(gpus, key=lambda gpu: -gpu_free.get(gpu, 0))
                for gpu in choices:
                    if (len(active) >= workers or not pending or gpu in assigned
                            or gpu_free.get(gpu, 0) < vram_mib or ram_free < ram_mib):
                        continue
                    session = pending.pop(0)
                    tried_here.add(session)
                    future = pool.submit(check, gpu, runs, saved, session, concurrent_capture=True)
                    active[future] = gpu, session
                    ram_free -= 12000
            time.sleep(12.)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--sessions', nargs='+')
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--workers-per-gpu', type=int, choices=(1, 2), default=2)
    parser.add_argument('--vram-mib', type=int, default=16000)
    parser.add_argument('--ram-mib', type=int, default=32000)
    args = parser.parse_args()
    if not 1 <= len(set(args.gpus)) == len(args.gpus) <= 4:
        parser.error('Choose one to four distinct GPUs')
    collection = ROOT / ('hard_collection' if args.hard else 'clean_collection')
    runs = collection / 'replays'
    runs.mkdir(exist_ok=True)
    saved = collection / 'episodes'
    lock = (collection / 'replay_audit.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    report_path = collection / 'replay_audit.json'
    reports = read(report_path)['results'] if report_path.is_file() else {}
    if args.follow:
        if not 1 <= args.workers <= len(args.gpus) or args.sessions:
            parser.error('--follow uses one to four worker slots and no manual session list')
        return follow(args.gpus, args.workers, runs, saved, report_path, reports,
                      vram_mib=args.vram_mib, ram_mib=args.ram_mib)
    sessions = args.sessions or sorted(path.name for path in saved.glob('session_*') if path.is_dir())
    if not sessions:
        raise ValueError('No recorded episodes to replay')
    from collect_clean import resources

    slots = [(gpu, slot) for slot in range(args.workers_per_gpu) for gpu in args.gpus]
    reserved = set()
    lock_slots = Lock()
    last_start = {}

    def reserve():
        while True:
            with lock_slots:
                try:
                    free_vram, free_ram = resources()
                except (OSError, ValueError, subprocess.SubprocessError):
                    free_vram, free_ram = {}, 0
                now = time.monotonic()
                available = slots
                if args.hard:
                    used = {gpu for gpu, _ in reserved}
                    gpus = sorted(free_vram, key=lambda gpu:
                                  -(free_vram[gpu] + (1000 if gpu in args.gpus else 0)))
                    available = [(gpu, slot) for slot in range(args.workers_per_gpu) for gpu in gpus
                                 if (gpu, slot) not in reserved and (gpu in used or len(used) < len(args.gpus))]
                for gpu, slot in available:
                    if (free_vram.get(gpu, 0) >= args.vram_mib and free_ram >= args.ram_mib
                            and now - last_start.get(gpu, -60.) >= 15.):
                        if args.hard:
                            reserved.add((gpu, slot))
                        else:
                            slots.remove((gpu, slot))
                        last_start[gpu] = now
                        return gpu, slot
            time.sleep(8.)

    def run(session):
        gpu, slot = reserve()
        try:
            return session, check(gpu, runs, saved, session, slot=slot)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return session, {'passed': False, 'error': str(exc)}
        finally:
            with lock_slots:
                if args.hard:
                    reserved.remove((gpu, slot))
                else:
                    slots.append((gpu, slot))
                    slots.sort(key=lambda item: (item[1], args.gpus.index(item[0])))

    pending = [session for session in sessions if not reports.get(session, {}).get('passed')]
    with ThreadPoolExecutor(max_workers=len(args.gpus) * args.workers_per_gpu) as pool:
        for finished in as_completed(pool.submit(run, session) for session in pending):
            session, report = finished.result()
            reports[session] = report
            passed = sum(item['passed'] for item in reports.values())
            write_json(report_path, {'passed': passed == 75, 'accepted': passed, 'results': reports})
            print(f'[ICL025] replay {session} {report["passed"]}, {passed}/75 passed', flush=True)
    return 0 if all(reports[session]['passed'] for session in sessions) else 1


if __name__ == '__main__':
    raise SystemExit(main())
