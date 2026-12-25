"""Resume clean collection with one accepted recording per human session."""
import argparse
from decimal import Decimal
import fcntl
import json
from math import hypot
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'clean_collection'
BASE = ['--rim-probe', '--grasp-tab', '--holding-gains', '--grip-stiffness', '10000',
        '--water-mass', '--pour', '--dataset']
INITIAL_ATTEMPTS = 5
REPLAY_SOURCE_FLAGS = ('--clutter-replay-source', '--retimed-replay-source',
                       '--hard-motion-source', '--motion-source')
DRAFT_FLAGS = ('--hard-motion-draft', '--motion-draft')
MOTION_SOURCES = tuple(ROOT / 'tools' / name for name in ('scene_smoke.py', 'rim_probe.py', 'pour_probe.py'))
CLUTTER_RETRY_ERRORS = ('Clutter enters', 'Cannot fit', 'Four-sided placement',
                        'Compact clutter meshes overlap', 'four distinct objects',
                        'visible clutter objects')


def command_replay(options):
    return any(flag in options for flag in REPLAY_SOURCE_FLAGS)


def motion_source_version():
    return tuple(path.stat().st_mtime_ns for path in MOTION_SOURCES)


PILOT_NEIGHBORS = ('session_027', 'session_063', 'session_065', 'session_054')
GIB = 1024**3
RECOVERY_REVISION = 'placement_and_lip_aim_1217'
REVISED_FAILURES = ('Cannot fit', 'Four-sided placement', 'Hard clutter requires four distinct',
                    'No reachable cuRobo rim grasp', 'no complete cuRobo route',
                    'transport: motor did not settle')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def option_signature(options):
    """Group flag values so reordered arguments count as one candidate."""
    groups = {}
    for token in options:
        if token.startswith('--'):
            values = groups[token] = []
        else:
            values.append(token)
    return tuple((flag, tuple(groups[flag])) for flag in sorted(groups))


def clean_motion_signature(options):
    return option_signature(option for option in options if option != '--motion-draft')


def archived_fast30_options(directory, options):
    """Reuse the recorded grasp and pour pose of a validated slower episode."""
    episode = read(directory / 'episode.json')
    settings = episode['motion_settings']
    flags = dict(option_signature(options))
    flags['--execution-profile'] = ('fast30',)
    for key in ('source_shift_x', 'source_shift_y', 'target_shift_x', 'target_shift_y', 'source_yaw',
                'rim_pitch', 'rim_roll', 'rim_angle_offset', 'rim_radial_mm', 'rim_depth_mm',
                'hold_mm', 'aim_inset_mm', 'final_tilt', 'grip_stiffness'):
        if settings.get(key) is not None:
            flags['--' + key.replace('_', '-')] = (str(settings[key]),)
    if episode['profile'] == 'hard':
        flags['--hard-layout-scale'] = tuple(map(str, settings['hard_layout_scale']))
    if settings['target_arm']:
        flags['--target-arm'] = ()
    else:
        flags.pop('--target-arm', None)
    witness = read(directory / 'pour_probe.json')
    pour = next((row for row in witness.get('route_search', []) if row.get('planned')), None)
    if pour and pour.get('aim_inset_mm', settings.get('aim_inset_mm')) is not None:
        flags['--preferred-pour'] = tuple(map(str, (
            pour['yaw_deg'], pour['direction_deg'], 1000 * pour['height_m'],
            pour.get('aim_inset_mm', settings.get('aim_inset_mm')), 1000 * pour['approach_offset_m'],
        )))
    return [token for flag, values in flags.items() for token in (flag, *values)]


def valid_layout_adjustment(episode, expected, profile):
    source_shift = episode.get('source_shift_xy_m', [0., 0.])
    target_shift = episode.get('target_shift_xy_m', [0., 0.])
    if source_shift != expected['source_shift_xy_m'] or target_shift != expected['target_shift_xy_m']:
        return False
    largest_shift = max(hypot(*source_shift), hypot(*target_shift))
    if largest_shift <= .020001:
        return True
    if profile != 'clean' or largest_shift > .040001:
        return False
    path = (ROOT / 'reports/fast30/placement_repair_1217'
            / f"ik_wider_clean_{episode['session_id']}.json")
    if not path.is_file():
        return False
    return any(source_shift == source and target_shift == target
               for _, _, source, target in read(path)['adjusted'])


def validation(directory, record, profile='clean', handleless=False, *, evidence=None):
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
    if handleless:
        from scene_layout import authored_scene

        settings = episode['motion_settings']
        if any(settings.get(key) for key in ('grasp_tab', 'cup_source', 'rim_bowl')):
            raise ValueError('Handleless batch requires both native bowls')
        layout_keys = ('target_shift_x', 'target_shift_y', 'source_shift_x', 'source_shift_y',
                       'source_yaw', 'hard_layout_scale')
        expected = authored_scene(record['session_id'], hard=profile == 'hard',
                                  **{key: settings[key] for key in layout_keys if key in settings})
        if any(episode[key] != expected[key] for key in ('asset_sha256', 'native_layout')):
            raise ValueError('Native bowl assets or layout differ from the recorded episode')
        if not valid_layout_adjustment(episode, expected, profile):
            raise ValueError('Invalid recorded reachability adjustment')
        if os.environ.get('ICL007_BATCH_TAG') in ('fast30', 'fast30_compact') and (
                settings.get('bowl_contact_numerics')
                or settings.get('grip_stiffness') != 23000.
                or not settings.get('holding_gains') or not settings.get('water_mass')):
            raise ValueError('Handleless recapture requires the common bowl contact and grip settings')
    files = ['joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet']
    cameras = {'video.mp4', 'video_left_front.mp4', 'video_right_front.mp4',
               'video_left_wrist.mp4', 'video_right_wrist.mp4'}
    camera_files = [camera['file'] for camera in episode['camera_videos'].values()]
    if len(camera_files) != len(cameras) or set(camera_files) != cameras:
        raise ValueError('Episode does not have all five camera videos')
    files.extend(camera_files)
    if any((directory / name).stat().st_size <= 0 for name in files):
        raise ValueError('Missing or empty dataset file')
    if handleless and os.environ.get('ICL007_EXECUTION_PROFILE') == 'fast30':
        from shared_runtime.fast30 import validate_budget
        budget = validate_budget(episode)
        videos = episode['camera_videos']
        if len(videos) != 5 or any(
                not isinstance(row.get('frames'), int) or row['frames'] > 900
                or row['frames'] != episode['video_frames']
                for row in videos.values()):
            raise ValueError('fast30 requires five videos with matching frame counts <= 900')
        if not episode.get('within_motion_budget'):
            raise ValueError('fast30 execution budget was not passed')
    if profile == 'hard':
        plan = read(directory / 'hard_scene.json')
        if os.environ.get('ICL007_BATCH_TAG') in ('fast30_clutter', 'fast30_surround', 'fast30_compact'):
            from hard_profile import validate_hard_profile

            validate_hard_profile(episode, plan, record)
        if os.environ.get('ICL007_BATCH_TAG') in ('fast30_surround', 'fast30_compact'):
            from clutter_surround import recorded_coverage

            coverage = recorded_coverage(directory, plan)
            if evidence is not None:
                evidence['clutter_head_frame'] = coverage
        from hard_profile import TABLE_STYLE_MAP

        expected_table_style = TABLE_STYLE_MAP.get(record['table_style'], record['table_style'])
        if (episode['human_reference'] != record or plan['status'] != 'applied'
                or not 9 <= len(plan['distractors']) <= 11
                or plan['table']['style'] != expected_table_style
                or episode['hard_runtime_validation']['status'] != 'passed'):
            raise ValueError('Episode failed Hard scene acceptance checks')
    return episode['variant']['completion_ratio']


class GpuQuery:
    def __init__(self):
        self.process = None

    def read(self):
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError('Previous nvidia-smi query is still exiting')
        command = ['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                   '--format=csv,noheader,nounits']
        # A driver wait can keep the child alive after SIGKILL. File output
        # lets the scheduler return without waiting to drain a pipe.
        with tempfile.TemporaryFile(mode='w+t', dir=ROOT / 'cache') as output:
            self.process = subprocess.Popen(command, stdout=output)
            try:
                exit_code = self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                raise
            if exit_code:
                raise subprocess.CalledProcessError(exit_code, command)
            output.seek(0)
            return {index: (memory, utilization) for index, memory, utilization in
                    (map(int, line.split(',')) for line in output)}


GPU_ERRORS = ('ERROR_DEVICE_LOST', 'A GPU crash occurred', 'Failed to create stream on device cuda',
              'invalid device attached to the default window', 'torch.OutOfMemoryError: CUDA out of memory')


def is_gpu_failure(row):
    if (row.get('error', '').startswith('Kit GPU failure (')
            or any(marker in row.get('error', '') for marker in GPU_ERRORS)):
        return True
    # Older attempts were recorded as missing episode.json after Kit crashed.
    if 'episode.json' not in row.get('error', '') or not row.get('directory'):
        return False
    path = Path(row['directory']).with_suffix('.log')
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 262144))
            tail = stream.read()
    except OSError:
        return False
    return any(marker.encode() in tail for marker in GPU_ERRORS)


def available_ram():
    with open('/proc/meminfo') as handle:
        return next(int(line.split()[1]) * 1024 for line in handle if line.startswith('MemAvailable:'))


def startup_interrupted(row):
    """An empty Kit attempt does not provide a motion or layout measurement."""
    if is_gpu_failure(row):
        return True
    if 'episode.json' not in row.get('error', '') or not row.get('directory'):
        return False
    directory = Path(row['directory'])
    if row.get('exit_code') == 2 and not directory.exists():
        try:
            with directory.with_suffix('.log').open('rb') as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
                log = stream.read()
                stale_parser = any(b'unrecognized arguments: ' + option in log
                                   for option in (b'--upright-transport', b'--rim-height-mm',
                                                  b'--lift-level-fraction'))
        except OSError:
            stale_parser = False
        if stale_parser:
            return True
    if not directory.is_dir() or any((directory / file).exists() for file in (
            'scene_smoke.json', 'failure.txt', 'trajectory.jsonl', 'rim_progress.json',
            'pour_probe.json', 'video_frames.jsonl')):
        return False
    return row.get('exit_code') in (0, -9, -15, 137, 139, 143)


def archived_replay_options(spec, profile, session, results):
    specs = spec if isinstance(spec, list) else [spec]
    for entry in specs:
        preserved = isinstance(entry, dict) and entry.get('preserve_grasp') is True
        tag = entry.get('archive') if isinstance(entry, dict) else entry
        if tag not in ('', '_nas_original_v1'):
            continue
        archive = ROOT / f'{profile}_handleless_collection{tag}' / 'episodes' / session
        if not (archive / 'episode.json').is_file():
            continue
        base = ['--retimed-replay-source', str(archive)]
        if preserved:
            base.append('--preserve-replay-grasp')
        for variant in range(4 if profile == 'hard' else 1):
            options = [*base, '--clutter-placement-variant', str(variant)] if variant else base
            trials = [row for row in results if row.get('options') == options]
            retryable = (len(trials) == 1 and (startup_interrupted(trials[0])
                         or "has no attribute 'preserve_replay_grasp'" in trials[0].get('error', '')))
            if not trials or retryable:
                yield options
                break
            if not any(reason in trials[-1].get('error', '') for reason in (
                    'Cannot fit', 'Four-sided placement', 'Hard clutter requires four distinct',
                    'Clutter enters', 'Compact clutter meshes overlap', 'coverage on all four sides',
                    'visible clutter objects')):
                break


def offline_clean_options(document, *, max_shift=.020001):
    seen_grasps = set()
    for _, values, source_shift, target_shift in document['adjusted']:
        arm, angle, pitch, roll, yaw, direction, height, inset, approach = values
        grasp = (arm, angle, pitch, roll)
        if grasp in seen_grasps or max(hypot(*source_shift), hypot(*target_shift)) > max_shift:
            continue
        seen_grasps.add(grasp)
        screen_inset = max(25, min(round(abs(inset)), 55)) * (-1 if inset < 0 else 1)
        yield [
            '--execution-profile', 'fast30', '--screen-pour-ik', '--near-side-pour',
            '--joint-recovery', '--smooth-transport', '--clear-after-pour', '--wide-approach',
            '--rim-radial-mm', '3', '--rim-depth-mm', '4', '--hold-mm', '-8',
            '--rim-pitch', str(pitch), '--rim-roll', str(roll),
            '--rim-angle-offset', str(angle + 90), '--preferred-arm', str(arm),
            '--preferred-pour', *map(str, (yaw, direction, height, inset, approach)),
            '--aim-inset-mm', str(screen_inset), '--final-tilt', '85',
            '--source-shift-x', format(Decimal(str(source_shift[0])), 'f'),
            '--source-shift-y', format(Decimal(str(source_shift[1])), 'f'),
            '--target-shift-x', format(Decimal(str(target_shift[0])), 'f'),
            '--target-shift-y', format(Decimal(str(target_shift[1])), 'f'),
        ]
        if len(seen_grasps) == 8:
            return


def hard_motion_options(results):
    """Reuse a measured Hard motion draft when clutter repeatedly blocks capture."""
    for row in reversed(results):
        if not row.get('motion_draft'):
            continue
        directory = Path(row['directory'])
        if not (directory / 'motion_draft.json').is_file():
            continue
        base = ['--hard-motion-source', str(directory)]
        # A measured draft removes arm-motion uncertainty. Keep searching
        # additional deterministic clutter placements after the first four
        # variants because a valid four-sided arrangement can still fail the
        # runtime swept-bound guard for a particular layout.
        for variant in range(12):
            options = [*base, '--clutter-placement-variant', str(variant)] if variant else base
            trials = [r for r in results if r.get('options') == options]
            if not trials or (len(trials) == 1 and startup_interrupted(trials[0])):
                yield options
                return
            error = trials[-1].get('error', '')
            if not any(term in error for term in CLUTTER_RETRY_ERRORS):
                break
    motion_failures = [row for row in results
                       if row.get('options') and not command_replay(row['options'])
                       and 'Clutter enters' in row.get('error', '')]
    attempted_drafts = {}
    for row in results:
        if '--hard-motion-draft' in row.get('options', []):
            attempted_drafts.setdefault(option_signature(row['options']), []).append(row)
    if len(motion_failures) < 3:
        return
    # Prefer the last attempt that actually began moving.
    for row in reversed(motion_failures):
        path = Path(row['directory']) / 'trajectory.jsonl'
        options = [*row['options'], '--hard-motion-draft']
        trials = attempted_drafts.get(option_signature(options), [])
        retry = len(trials) == 1 and startup_interrupted(trials[0])
        if (retry or (not trials and len(attempted_drafts) < 3)) and path.is_file() and path.stat().st_size:
            yield options
            return


def clean_motion_capture(results):
    """Capture a passed draft, or rerun its original plan if replay diverges."""
    for row in reversed(results):
        if not row.get('motion_draft'):
            continue
        directory = Path(row['directory'])
        try:
            draft = read(directory / 'motion_draft.json')
        except (OSError, ValueError):
            continue
        from shared_runtime.fast30 import EXECUTION_LIMIT_SECONDS

        extended = draft['recorded_motion_duration_s'] > EXECUTION_LIMIT_SECONDS
        replay = ['--motion-source', str(directory)]
        variants = (replay, [*replay, '--preserve-replay-grasp']) if extended else (replay,)
        for options in variants:
            signature = option_signature(options)
            trials = [prior for prior in results if option_signature(prior.get('options', [])) == signature]
            if not trials or (len(trials) == 1 and startup_interrupted(trials[0])):
                yield options
        if extended:
            continue
        original = [flag for flag in row['options']
                    if flag not in ('--motion-draft', '--extend-motion-draft')]
        signature = option_signature(original)
        if not any(option_signature(prior.get('options', [])) == signature for prior in results):
            yield original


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
    # A physically validated motion draft has the exact reachable joint
    # routes for this human layout. Replaying it is therefore the first
    # candidate after a difficult four-sided clutter configuration.
    yield from hard_motion_options(history)
    for row in reversed(history):
        error = row.get('error', '')
        if ('Object not completely inside main camera' in error
                or 'Cannot fit four-sided clutter' in error
                or 'Cannot fit a visually distributed clutter set' in error):
            base = row.get('options', [])
            if '--hard-layout-scale' not in base:
                for x_scale, y_scale in ((.58, .84), (.48, .88), (.58, .74), (.44, .76),
                                         (.52, .68), (.42, .72), (.36, .64)):
                    yield [*base, '--hard-layout-scale', str(x_scale), str(y_scale)]
        if not any(msg in error for msg in ('Cannot fit', 'Clutter enters', 'Object not completely')):
            continue
        base = row['options']
        if '--clutter-retry' not in base:
            yield [*base, '--clutter-retry', '1']
        break
    if record['session_id'] == 'session_008' and len(history) >= 47:
        base = ['--rim-pitch', '20', '--rim-roll', '-25', '--rim-radial-mm', '3',
                '--rim-depth-mm', '4', '--holding-gains', '--grip-stiffness', '10000',
                '--hold-mm', '-5', '--wide-approach', '--screen-pour-ik', '--near-side-pour',
                '--joint-recovery', '--bowl-clearance', '--rim-aim', '--clutter-retry', '1']
        for inset, tilt, extra in (
                (45, 85, []), (40, 95, ['--retreat-before-upright']),
                (35, 85, ['--clear-after-pour']),
                (45, 95, ['--transport-settle']),
                (40, 85, ['--smooth-transport'])):
            yield [*base, '--aim-inset-mm', str(inset), '--final-tilt', str(tilt), *extra]
    yield from motion
    yield from candidates(record, history)
    for retry in range(1, 5):
        for option in motion:
            yield [*option, '--clutter-retry', str(retry)]


def handleless_candidates(record, profile, history=()):
    base = ['--screen-pour-ik', '--near-side-pour', '--joint-recovery', '--smooth-transport',
            '--clear-after-pour', '--wide-approach']
    if os.environ.get('ICL007_EXECUTION_PROFILE') == 'fast30':
        base.append('--execution-profile')
        base.append('fast30')
    prior_retry = 0
    if profile == 'hard':
        path = ROOT / 'hard_collection' / 'episodes' / record['session_id'] / 'episode.json'
        if path.is_file():
            settings = read(path)['motion_settings']
            scale = settings.get('hard_layout_scale', (.72, .88))
            base += ['--hard-layout-scale', *map(str, scale)]
            prior_retry = settings.get('clutter_retry', 0)
            if prior_retry:
                base += ['--clutter-retry', str(prior_retry)]
    if os.environ.get('ICL007_SCHEDULER_V2'):
        # Prefer previously successful actions only as initial settings for a new
        # native run. The two batches never share recordings or episode files.
        for row in reversed(history):
            if (row.get('options') and not command_replay(row['options'])
                    and any(msg in row.get('error', '') for msg in
                            ('Cannot fit', 'Clutter enters', 'Object not completely'))):
                opt = row['options'].copy()
                if '--clutter-retry' in opt:
                    at = opt.index('--clutter-retry')
                    del opt[at:at+2]
                for retry in range(1, 6):
                    yield [*opt, '--clutter-retry', str(retry)]
                break
        for row in reversed(history):
            if row.get('options') and 'no complete cuRobo route' in row.get('error', ''):
                opt = row['options'].copy()
                if '--target-arm' in opt:
                    opt.remove('--target-arm')
                else:
                    opt.append('--target-arm')
                yield opt
                break
    containers = record['containers']
    cross_table = (containers['source']['table_xy_m'][0]
                   * containers['target']['table_xy_m'][0] < 0)
    for row in reversed(history):
        prior = row.get('options', [])
        error = row.get('error', '')
        if not prior:
            continue
        if 'return_loaded:' in error and '--retrace-transport' not in prior:
            yield [*prior, '--retrace-transport']
        if 'target moved' in error and '--bowl-clearance' not in prior:
            yield [*prior, '--bowl-clearance']
        if ('source slipped' in error or 'no complete cuRobo route' in error) and (
                '--screen-pour-ik' in prior and '--route-skip' not in prior):
            yield [*prior, '--route-skip', '3']
        if 'Target retained' in error and '--aim-inset-mm' in prior:
            index = prior.index('--aim-inset-mm') + 1
            previous_inset = int(prior[index])
            for inset in (25, -25, -previous_inset):
                yield [*prior[:index], str(inset), *prior[index + 1:]]
            break
    for pitch, roll, azimuth, depth, hold, inset, tilt in (
            (20, -25, 0, 4, -8, 40, 85), (20, -25, 45, 4, -8, 40, 85),
            (20, -25, -45, 4, -8, 40, 85), (20, 25, 0, 4, -8, 40, 85),
            (25, -25, 0, 8, -10, 40, 85), (20, -25, 0, 4, -8, 35, 95),
            (20, -25, 0, 4, -8, 40, 75), (20, -25, 90, 4, -8, 40, 85)):
        options = [*base, '--rim-pitch', str(pitch), '--rim-roll', str(roll),
                   '--rim-angle-offset', str(azimuth), '--rim-radial-mm', '3',
                   '--rim-depth-mm', str(depth), '--hold-mm', str(hold),
                   '--aim-inset-mm', str(inset), '--final-tilt', str(tilt)]
        if cross_table:
            yield [*options, '--target-arm']
        yield options
        mirrored_aim = options.copy()
        mirrored_aim[mirrored_aim.index('--aim-inset-mm') + 1] = str(-inset)
        yield mirrored_aim
        if profile == 'hard':
            yield [*options, '--clutter-retry', str(1 if prior_retry == 0 else 0)]
    if any('No reachable cuRobo rim grasp' in row.get('error', '') for row in history):
        source_x = containers['source']['table_xy_m'][0]
        shift_x = -.02 if source_x > 0. else .02
        for sx, sy in ((shift_x, 0.), (.7 * shift_x, -.014), (0., -.02)):
            yield [*base, '--source-shift-x', f'{sx:.4f}', '--source-shift-y', f'{sy:.4f}',
                   '--rim-pitch', '20', '--rim-roll', '-25', '--rim-radial-mm', '3',
                   '--rim-angle-offset', '45', '--rim-depth-mm', '4', '--hold-mm', '-8',
                   '--aim-inset-mm', '-40', '--final-tilt', '95', '--pour-yaw', '60']
    yield [*base, '--rim-pitch', '20', '--rim-roll', '-25', '--rim-radial-mm', '3',
           '--rim-angle-offset', '45', '--rim-depth-mm', '4', '--hold-mm', '-8',
           '--aim-inset-mm', '35', '--final-tilt', '95', '--pour-yaw', '60']


def collection_dir(profile, handleless):
    suffix = '_handleless_collection' if handleless else '_collection'
    batch_tag = os.environ.get('ICL007_BATCH_TAG', '').strip()
    if batch_tag:
        if not batch_tag.replace('_', '').isalnum():
            raise ValueError('ICL007_BATCH_TAG may contain only letters, digits, and underscores')
        suffix += f'_{batch_tag}'
    return ROOT / f'{profile}{suffix}'


def capture_args(gpu, session, directory, options, profile, handleless):
    base = (['--rim-probe', '--holding-gains', '--water-mass', '--pour', '--dataset']
            if handleless else BASE)
    if command_replay(options):
        base = ['--water-mass']
    if any(flag in options for flag in DRAFT_FLAGS):
        base = [*base, '--draft-trajectory-only']
    return ['--gpu', str(gpu), '--session', session, '--result-dir', str(directory),
            *base, *(['--hard'] if profile == 'hard' else []), *options]


def start(gpu, record, options, attempt, run_dir=RUN, profile='clean', handleless=False, *, worker=0):
    session = record['session_id']
    identifier = f'{session}_{attempt:02d}_{time.time_ns()}'
    directory = run_dir / 'attempts' / identifier
    slot = f'handleless_gpu{gpu}' if handleless else f'{profile}_gpu{gpu}'
    if worker:
        slot = f'{slot}_worker{worker + 1}'
    tmp = ROOT / 'cache' / slot / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    native_asset_cache = Path(os.environ.get('XICLBENCH_NATIVE_ASSET_CACHE', ROOT / 'cache/official_native_assets'))
    official_assets = Path(os.environ.get('ROBODOJO_ASSET_ROOT', Path(os.environ.get('ROBODOJO_ROOT', ROOT / 'third_party/RoboDojo')) / 'Assets'))
    asset_mounts = []
    for relative in ('Material/material_0122', 'Room/Simple_Room_nolight',
                     'Robots/x5', 'Background', 'Material/material_0564'):
        if (native_asset_cache / f'{relative}.ready').is_file():
            asset_mounts.extend(['--ro-bind', str(native_asset_cache / relative),
                                 str(official_assets / relative)])
    for module in ('env', 'utils'):
        if (native_asset_cache / f'native_{module}_sources.ready').is_file():
            asset_mounts.extend([
                '--ro-bind', str(native_asset_cache / f'native_{module}_sources'),
                str(Path(os.environ.get('ROBODOJO_ROOT', ROOT / 'third_party/RoboDojo')) / module),
            ])
    command = [
        'bwrap', '--die-with-parent', '--ro-bind', '/', '/', '--bind', str(ROOT), str(ROOT),
        *asset_mounts,
        '--bind', str(tmp), '/tmp', '--bind', str(tmp), '/var/tmp',
        '--dev-bind', '/dev', '/dev', '--proc', '/proc', '--chdir', str(ROOT),
        '--', 'bash', 'tools/run_scene_smoke.sh',
        *capture_args(gpu, session, directory, options, profile, handleless),
    ]
    env = {**os.environ, 'ICL007_CACHE_SLOT': slot, 'PYTHONUNBUFFERED': '1'}
    if (profile == 'clean' and '--motion-draft' in options
            and (ROOT / 'reports/fast30/reuse_clean_drafts').is_file()):
        env['ICL007_KEEP_KIT'] = '1'
        env['ICL007_KEEP_ONLY_DRAFTS'] = '1'
    with directory.with_suffix('.log').open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    process.first_attempt = directory
    process.motion_source_version = motion_source_version()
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


def run(gpus, verified, profile='clean', handleless=False):
    run_dir = collection_dir(profile, handleless)
    run_dir.mkdir(exist_ok=True)
    (run_dir / 'attempts').mkdir(exist_ok=True)
    (run_dir / 'episodes').mkdir(exist_ok=True)
    lock = (run_dir / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        supervise(gpus, verified, run_dir, profile, handleless)
    finally:
        lock.close()


def supervise(gpus, verified, run_dir=RUN, profile='clean', handleless=False):
    reference = 'human_hard_layouts.json' if profile == 'hard' else 'human_layouts.json'
    records = {record['session_id']: record for record in read(ROOT / 'layouts' / reference)['records']}
    if len(records) != 75:
        raise ValueError('Expected 75 unique human sessions')
    for directory in verified:
        directory = directory.resolve()
        if not directory.is_relative_to(ROOT):
            raise ValueError('Verified episode outside the task directory')
        session = read(directory / 'episode.json')['session_id']
        validation(directory, records[session], profile, handleless)
        destination = run_dir / 'episodes' / session
        if not destination.exists():
            destination.symlink_to(directory, target_is_directory=True)
    accepted = {entry.name: validation(entry, records[entry.name], profile, handleless)
                for entry in (run_dir / 'episodes').iterdir()}
    if profile == 'clean' and not handleless and len(accepted) < 2:
        raise ValueError('Need two different complete PhysX and dataset pilots')
    attempts_file = run_dir / 'history.json'
    history = read(attempts_file) if attempts_file.exists() else {}
    if profile == 'hard' and os.environ.get('ICL007_BATCH_TAG') == 'fast30_compact':
        from audit_clean import audit_episode

        for session in sorted(records.keys() - accepted.keys()):
            for row in reversed(history.get(session, [])):
                if row.get('error') != 'Hard distractors differ from the shared placement and task pool':
                    continue
                directory = Path(row['directory']).resolve()
                if directory.parent != run_dir / 'attempts' or not directory.is_dir():
                    continue
                try:
                    report = audit_episode(directory, records[session], profile, handleless)
                except (ValueError, KeyError, OSError) as error:
                    print(f'{session}: archived candidate still fails audit: {error}', flush=True)
                    continue
                if report['passed']:
                    destination = run_dir / 'episodes' / session
                    directory.rename(destination)
                    row['recovered_to'] = str(destination)
                    accepted[session] = report['completion']
                    write(attempts_file, history)
                    print(f'{session}: recovered fully audited Hard capture', flush=True)
                    break
    priors = {}
    if handleless and os.environ.get('ICL007_SCHEDULER_V2'):
        sources = (ROOT / f'{profile}_handleless_collection_nas_original_v1/history.json',
                   ROOT / f'{profile}_handleless_collection/history.json')
        for old in sources:
            if not old.exists():
                continue
            for name, rows in read(old).items():
                if name in priors or not rows or 'error' in rows[-1] or not rows[-1].get('options'):
                    continue
                directory = old.parent / 'episodes' / name
                options = rows[-1]['options']
                if os.environ.get('ICL007_EXECUTION_PROFILE') == 'fast30':
                    if not ((directory / 'episode.json').is_file() and (directory / 'pour_probe.json').is_file()):
                        continue
                    options = archived_fast30_options(directory, options)
                priors[name] = options
    if os.environ.get('ICL007_EXECUTION_PROFILE') == 'fast30':
        for name, options in priors.items():
            if '--execution-profile' not in options:
                priors[name] = [*options, '--execution-profile', 'fast30']
    warm = {}
    active = {}
    active_options = {}

    batch_tag = os.environ.get('ICL007_BATCH_TAG')
    resize_batch = profile == 'hard' and batch_tag in ('fast30_clutter', 'fast30_surround', 'fast30_compact')
    replay_tags = ('fast30_surround', 'fast30_clutter', 'fast30') if batch_tag == 'fast30_compact' else ('fast30',)
    replay_roots = [ROOT / f'hard_handleless_collection_{tag}' / 'episodes' for tag in replay_tags]
    replay_sources = {session: next((base / session for base in replay_roots
                                     if (base / session / 'episode.json').is_file()), None)
                      for session in records} if resize_batch else {}

    retimed_manifest = ROOT / 'reports/fast30/retimed_replay_sources.json'
    recovery_manifest = ROOT / 'reports/fast30/late_motion_recovery.json'
    replay_specs = {}
    recovery_specs = {}
    clean_ik = {}
    if profile == 'clean' and batch_tag == 'fast30':
        ik_dir = ROOT / 'reports/fast30/placement_repair_1217/ik'
        clean_ik = {session: list(offline_clean_options(read(path)))
                    for session in records
                    if (path := ik_dir / f'clean_{session}.json').is_file()}
        for session in records:
            path = ik_dir.parent / f'ik_wider_clean_{session}.json'
            if path.is_file():
                clean_ik.setdefault(session, []).extend(
                    offline_clean_options(read(path), max_shift=.040001))

    screen_clean = handleless and profile == 'clean' and batch_tag == 'fast30'
    trial_signature = clean_motion_signature if screen_clean else option_signature

    def standard_contact(options):
        if not handleless or batch_tag not in ('fast30', 'fast30_compact'):
            return True
        flags = dict(option_signature(options))
        return ('--bowl-contact-numerics' not in flags
                and flags.get('--grip-stiffness', ('23000',)) in (('23000',), ('23000.0',)))

    def available_cards(resources):
        cards = set(gpus)
        if screen_clean:
            clean_override = ROOT / 'reports/fast30/clean_backup_card'
            try:
                preferred, fallback = map(int, clean_override.read_text().split())
            except (OSError, ValueError):
                pass
            else:
                if (preferred in cards and 0 <= fallback < 8 and fallback not in {*cards, 5, 7}
                        and not any(gpu == preferred for gpu, _ in active)):
                    cards.remove(preferred)
                    cards.add(fallback)
            hard_status_path = ROOT / 'hard_handleless_collection_fast30_compact' / 'status.json'
            try:
                hard_status = read(hard_status_path)
            except (OSError, ValueError):
                hard_status = {}
            if (hard_status.get('state') == 'completed' and hard_status.get('accepted_count') == 75
                    and not hard_status.get('active')):
                cards.update((5, 7))
            # Keep the physical-card limit even while an auxiliary worker
            # finishes on a card that has become too busy for a new launch.
            occupied = {gpu for gpu, _ in active}
            available = {gpu for gpu, (memory, utilization) in resources.items()
                         if memory >= 16384 and utilization <= 70}
            healthy = (cards & available) | occupied
            preferred = sorted(healthy - occupied, key=lambda gpu: (resources[gpu][1], -resources[gpu][0]))
            selected = occupied | set(preferred[:max(0, len(cards) - len(occupied))])
            # GPU 0 repeatedly lost its Kit device in this batch. The remaining
            # cards may fill idle seats when the preferred cards have no headroom.
            backups = (available & {1, 2, 3, 4, 6}) - selected
            ranked = sorted(backups, key=lambda gpu: (resources[gpu][1], -resources[gpu][0]))
            selected.update(ranked[:max(0, len(cards) - len(selected))])
            return selected
        return cards

    def next_candidate(session):
        results = history.get(session, [])
        record = records[session]
        running_signatures = {trial_signature(active_options[slot]) for slot, batch in active.items()
                              if batch[0] == session and slot in active_options}
        for replay in archived_replay_options(replay_specs.get(session), profile, session, results):
            if replay not in active_options.values():
                return replay
        recovery = recovery_specs.get(session, {})
        for options in recovery.get('priority_options', ()):
            if not standard_contact(options):
                continue
            signature = trial_signature(options)
            trials = [r for r in results if trial_signature(r.get('options', [])) == signature]
            if ((not trials or (len(trials) == 1 and startup_interrupted(trials[0])))
                    and signature not in running_signatures):
                return options
        draft = None
        if batch_tag == 'fast30_compact':
            draft = next((options for options in hard_motion_options(results)
                          if options not in active_options.values()), None)
            if draft and command_replay(draft):
                return draft
        for options in (recovery.get('options'), *recovery.get('alternatives', ())):
            if not options or not standard_contact(options):
                continue
            signature = trial_signature(options)
            trials = [r for r in results if trial_signature(r.get('options', [])) == signature]
            if ((not trials or (len(trials) == 1 and startup_interrupted(trials[0])))
                    and signature not in running_signatures):
                return options
        if draft:
            return draft
        source = replay_sources.get(session)
        if source is not None:
            replay = ['--clutter-replay-source', str(source)]
            previous = [row for row in results if '--clutter-replay-source' in row.get('options', [])]
            variant = len(previous)
            error = previous[-1].get('error', '') if previous else ''
            retry_replay = any(term in error for term in (
                    'No such file or directory', 'Clutter enters', 'Cannot fit', 'Four-sided placement',
                    'Compact clutter meshes overlap',
                    'coverage on all four sides', 'four distinct objects', 'rebase_task_table_texture'))
            if 'Replay liquid transfer or reset failed' in error:
                witness = Path(previous[-1]['directory']) / 'pour_probe.json'
                if witness.is_file():
                    measured = read(witness)
                    retry_replay = measured['completion_ratio'] >= .88 and measured['home_error_rad'] <= .08
            if not previous or (variant < 12 and retry_replay):
                if variant:
                    replay.extend(['--clutter-placement-variant', str(variant)])
                if replay not in active_options.values():
                    return replay
        legacy = list(original_candidates(record, results))
        tried = {trial_signature(row.get('options') or legacy[index])
                 for index, row in enumerate(results)
                 if row.get('options') or index < len(legacy)}
        # Kit startup errors do not disqualify a valid motion configuration.
        if results and len(results) < 8 and any(key in results[-1].get('error','')
                for key in ('No such file or directory', 'No module named', 'libswresample')):
            tried.discard(trial_signature(results[-1].get('options', [])))
        if (os.environ.get('ICL007_EXECUTION_PROFILE') == 'fast30' and results
                and 'AttributeError' in results[-1].get('error', '')
                and 'frame_count' in results[-1].get('error', '')):
            tried.discard(trial_signature(results[-1].get('options', [])))
        tried.update(running_signatures)
        if handleless:
            # Kit/Vulkan failures do not measure whether the motion is feasible.
            # Retry each such option once after preserving its first failure.
            if results and results[-1].get('options'):
                prior = results[-1]['options']
                signature = option_signature(prior)
                matching = [row for row in results
                            if row.get('options') and option_signature(row['options']) == signature]
                if len(matching) == 1 and startup_interrupted(matching[0]):
                    if not any(signature == option_signature(options) for options in active_options.values()):
                        return prior
            if (session in priors and standard_contact(priors[session])
                    and trial_signature(priors[session]) not in tried):
                return list(priors[session])
            if batch_tag in ('fast30', 'fast30_compact') and results:
                # Revisit one failed candidate after changing how its specific
                # failure is handled. Keep all old attempts for the audit.
                prior = results[-1]
                options = prior.get('options', [])
                if (options and standard_contact(options) and not command_replay(options)
                        and any(marker in prior.get('error', '') for marker in REVISED_FAILURES)
                        and not any(row.get('recovery_revision') == RECOVERY_REVISION for row in results)):
                    return options
            for options in clean_ik.get(session, ()):
                if trial_signature(options) not in tried:
                    return options
            return next((options for options in handleless_candidates(record, profile, results)
                         if standard_contact(options) and trial_signature(options) not in tried), None)
        generate = hard_candidates if profile == 'hard' else candidates
        if profile == 'hard':
            return next((options for options in generate(record, results)
                         if option_signature(options) not in tried), None)
        return next((options for options in generate(record, results)
                     if option_signature(options) not in tried), None)

    def next_options(session):
        capture_plan = None
        if screen_clean:
            for options in clean_motion_capture(history.get(session, [])):
                if options not in active_options.values():
                    if command_replay(options):
                        return options
                    if capture_plan is None:
                        capture_plan = options
        options = next_candidate(session)
        measured_repair = options and trial_signature(options) in {
            trial_signature(candidate)
            for candidate in recovery_specs.get(session, {}).get('measured_reach_options', ())
        }
        if capture_plan and not command_replay(options or ()) and not measured_repair:
            return capture_plan
        if (screen_clean and options and not command_replay(options)
                and '--motion-draft' not in options):
            return [*options, '--motion-draft']
        return options

    def status(state):
        progress = dict(state=state, updated_at=time.time(), pid=os.getpid(), target=75,
                        accepted_count=len(accepted), accepted=accepted,
                        active={f'{gpu}:{worker + 1}' if worker else str(gpu): {
                                    'gpu': gpu, 'pid': batch[1].pid, 'session': batch[0],
                                    'directory': str(batch[2])}
                                for (gpu, worker), batch in active.items()},
                        exhausted=[session for session, results in history.items()
                                   if session not in accepted and next_options(session) is None])
        write(run_dir / 'status.json', progress)
        print(json.dumps(progress), flush=True)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    attempt_timeout = int(os.environ.get('ICL007_ATTEMPT_TIMEOUT_S', '7200')) if handleless else 1200
    gpu_query = GpuQuery()
    try:
        while not (run_dir / 'STOP').exists():
            if batch_tag in ('fast30', 'fast30_compact'):
                try:
                    replay_specs = read(retimed_manifest).get(profile, {})
                except (OSError, ValueError):
                    pass
                try:
                    recovery_specs = read(recovery_manifest).get(profile, {})
                except (OSError, ValueError):
                    pass
            for slot, (session, process, directory, started) in list(active.items()):
                ready = directory.with_suffix('.ready')
                if process.poll() is None:
                    if ready.exists():
                        warm[slot] = (process, directory)
                    else:
                        elapsed = time.monotonic() - started
                        if elapsed < attempt_timeout:
                            if directory == process.first_attempt or elapsed < 300:
                                continue
                            log = directory.with_suffix('.log')
                            updates = [p.stat().st_mtime for p in (log, *directory.glob('*')) if p.is_file()]
                            if updates and time.time() - max(updates) < 300:
                                continue
                            print(f'{session}: reused motion-draft process stopped writing for five minutes',
                                  flush=True)
                        stop(process)
                if session in accepted:
                    active_options.pop(slot)
                    del active[slot]
                    continue
                outcome = {'directory': str(directory), 'exit_code': process.returncode,
                           'options': active_options.pop(slot),
                           'recovery_revision': RECOVERY_REVISION}
                try:
                    if (any(flag in outcome['options'] for flag in DRAFT_FLAGS)
                            and (directory / 'motion_draft.json').is_file()):
                        from retimed_replay import validate_motion_draft

                        draft = read(directory / 'motion_draft.json')
                        validate_motion_draft(draft, session, profile)
                        outcome['motion_draft'] = True
                    else:
                        ratio = validation(directory, records[session], profile, handleless)
                except (ValueError, OSError, KeyError) as error:
                    outcome['error'] = str(error)
                    if is_gpu_failure(outcome):
                        outcome['error'] = f'Kit GPU failure ({outcome["error"]})'
                else:
                    if not outcome.get('motion_draft'):
                        directory.rename(run_dir / 'episodes' / session)
                        accepted[session] = ratio
                history.setdefault(session, []).append(outcome)
                write(attempts_file, history)
                del active[slot]
            for slot, (session, process, _, _) in list(active.items()):
                if session in accepted:
                    stop(process)
                    del active[slot]
                    active_options.pop(slot)
            running = {batch[0] for batch in active.values()}
            candidates_by_session = {session: next_options(session) for session in records
                                     if session not in accepted and session not in running}
            if screen_clean and len(records) - len(accepted) <= 4:
                # Use idle cards on the final layouts while keeping one
                # full recording per human session.
                per_session_limit = 4 if len(records) - len(accepted) == 1 else 2
                for session in running:
                    session_options = [active_options[slot] for slot, batch in active.items()
                                       if batch[0] == session]
                    if len(session_options) >= per_session_limit:
                        continue
                    options = next_options(session)
                    if options and ('--motion-draft' in options or
                                    all('--motion-draft' in trial for trial in session_options)):
                        candidates_by_session[session] = options
            measured_candidates = {
                session for session, options in candidates_by_session.items()
                if screen_clean and options and any(
                    trial_signature(options) == trial_signature(witness)
                    for witness in recovery_specs.get(session, {}).get('measured_reach_options', ())[:1])
            }
            pending = sorted((session for session, options in candidates_by_session.items() if options),
                             key=lambda session: (
                                 not command_replay(candidates_by_session[session]),
                                 '--retimed-replay-source' not in candidates_by_session[session],
                                 session in running,
                                 session not in measured_candidates,
                                 (sum('--motion-draft' in row.get('options', [])
                                      for row in history.get(session, [])) // 2 if screen_clean else 0),
                                 '--preferred-arm' not in candidates_by_session[session],
                                 candidates_by_session[session][-2:] != ['--clutter-placement-variant', '1'],
                                 not any(flag in candidates_by_session[session] for flag in (
                                     '--reverse-pour-exit', '--reuse-tilt-plan', '--lift-height-mm')),
                                 session not in priors or option_signature(candidates_by_session[session])
                                 != option_signature(priors[session]),
                                 len(history.get(session, [])), session not in PILOT_NEIGHBORS, session))
            for slot, (process, previous) in list(warm.items()):
                del warm[slot]
                gpu, _ = slot
                request = previous.with_suffix('.next')
                if process.poll() is not None:
                    continue
                if (not pending or available_ram() < 12*GIB or
                        process.motion_source_version != motion_source_version() or
                        (ROOT/'reports/restart_1216/single').is_file() or
                        (batch_tag is not None and
                         (ROOT / 'reports/fast30' / f'dispatch_hold_{batch_tag}').is_file()) or
                        time.time()-previous.with_suffix('.ready').stat().st_mtime > 170):
                    write(request, [])
                    continue
                session = pending[0]
                options = next_options(session)
                if options is None or (screen_clean and '--motion-draft' not in options):
                    write(request, [])
                    continue
                pending.pop(0)
                attempt = len(history.get(session, []))
                directory = run_dir/'attempts'/f'{session}_{attempt:02d}_{time.time_ns()}'
                directory.with_suffix('.log').touch(exist_ok=False)
                argv = capture_args(gpu, session, directory, options, profile, handleless)
                active[slot] = (session, process, directory, time.monotonic())
                active_options[slot] = options
                write(request, argv)
            if not pending and not active:
                status('completed' if len(accepted) == 75 else 'layouts_require_review')
                return
            try:
                resources = gpu_query.read()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                print(f'GPU resource query unavailable: {error}', flush=True)
                resources = {}
            memory_budget = available_ram()
            # Both splits reserve RAM for newly launched jobs while Kit loads.
            launch_lock = (ROOT / "cache/icl007_dispatch.lock").open("a")
            fcntl.flock(launch_lock, fcntl.LOCK_EX)
            stamp = ROOT / "cache/icl007_dispatch.time"
            launch_gap = 30 if memory_budget >= 48 * GIB else 65
            if stamp.exists() and time.time() - stamp.stat().st_mtime < launch_gap:
                memory_budget = 0
            if active and memory_budget < 27 * GIB:
                memory_budget = 0
            disk_budget = shutil.disk_usage(ROOT).free
            cards = sorted(available_cards(resources) & resources.keys(),
                           key=lambda card: (resources[card][1], -resources[card][0]))
            slots = [(gpu, 0) for gpu in cards if not any(card == gpu for card, _ in active)]
            if (screen_clean and not any(worker for _, worker in active)
                    and memory_budget >= 60 * GIB and os.getloadavg()[0] < len(os.sched_getaffinity(0)) * .65):
                slots.extend((gpu, 1) for gpu in cards if (gpu, 0) in active)
            for gpu, worker in slots:
                free_mib, utilization = resources[gpu]
                if not pending or memory_budget < 16 * GIB or disk_budget < 3 * GIB:
                    break
                if free_mib < (28672 if worker else 16384) or utilization > (55 if worker else 70):
                    continue
                session = pending[0]
                attempt = len(history.get(session, []))
                options = next_options(session)
                if options is None:
                    pending.pop(0)
                    continue
                if worker and '--motion-draft' not in options:
                    continue
                pending.pop(0)
                slot = gpu, worker
                active[slot] = (session, *start(gpu, records[session], options, attempt,
                                               run_dir, profile, handleless, worker=worker))
                active_options[slot] = options
                stamp.touch()
                memory_budget = 0
                disk_budget -= GIB
            launch_lock.close()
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
    parser.add_argument('--handleless', action='store_true')
    args = parser.parse_args()
    if not 1 <= len(set(args.gpus)) <= 4 or any(
            gpu < 0 or not Path(f'/dev/nvidia{gpu}').exists() for gpu in args.gpus):
        parser.error('Choose up to four available physical GPU indices')
    run(args.gpus, args.verified, args.profile, args.handleless)
