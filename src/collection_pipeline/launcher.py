"""Collect fresh local episodes with native task success checks."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .dependency_check import check_runtime
from .franka import run_franka
from .resource_paths import configure, repository_root
from core.common.task_config import CONFIG_NAMES, TaskConfig


def task_configs():
    base = repository_root() / 'src/tasks'
    configs = {}
    for path in base.glob('*/configs/collection.json'):
        task_dir = path.parent.parent
        # New-format packages are validated through the shared loader. Older
        # public task packages remain readable during the repository migration.
        if all((path.parent / name).is_file() for name in CONFIG_NAMES):
            TaskConfig.load(task_dir)
        config = json.loads(path.read_text())
        if config.get('parameters', {}).get('collection_enabled') is False:
            continue
        configs[task_dir.name] = config
    return configs


def resolve_task(name, configs):
    """Resolve canonical names and short IDs, including legacy command aliases."""
    normalized = name.lower()
    if normalized.startswith('t') and normalized[1:].isdecimal():
        number = int(normalized[1:])
        if 1 <= number <= 14 or number in {15, 20, 32}:
            normalized = f'icl{35 if number == 15 else number:03d}'
    matches = [
        task for task, cfg in configs.items()
        if normalized in {task.lower(), task.split('_')[0].lower(),
                          cfg.get('legacy_name', '').lower()}
    ]
    if len(matches) != 1:
        raise ValueError('Unknown task: ' + name + '; use --list')
    return matches[0]


def native_arguments(task, split, gpu, seed, episode, batch_seed, output, extra=()):
    configure(task)
    common = ['--render-gpu', str(gpu), '--seed', str(seed), '--output-dir', str(output)]
    runtime = os.environ['ROBODOJO_ROOT']
    if task == 'ICL001_pick_place_block':
        # The native collector uses template 0; the seeded task sampler and
        # the fixed Hard slot supply the actual episode geometry.
        layout = 0
        values = [runtime, '--device', f'cuda:{gpu}', '--headless', '--phase', 'place',
                  '--execution-mode', 'motion-plan', '--seed', str(seed), '--layout-id', str(layout),
                  '--record', str(output / 'video.mp4'), '--record-all-cameras']
        if split == 'hard':
            values += ['--hard', '--hard-episode-index', str(episode), '--hard-batch-seed', str(batch_seed)]
        return values + list(extra)
    if task == 'ICL020_press_button_sequence':
        common = ['--gpu', str(gpu), '--seed', str(seed), '--output-dir', str(output)]
        if split == 'hard':
            common += ['--hard', '--hard-episode-index', str(episode), '--hard-batch-seed', str(batch_seed)]
        return common + list(extra)
    if task not in {'ICL005_beat_block_hammer', 'ICL038_retrieve_use_return_tool'}:
        common += ['--robodojo-root', runtime]
    if task == 'ICL038_retrieve_use_return_tool' and split == 'clean':
        common += ['--layout-jitter']
    if task == 'ICL057_play_Xylophone':
        common += ['--mode', 'expert']
    if task == 'ICL002_hanging_mug' and split == 'hard':
        common += ['--generated-hard', '--hard-episode-index', str(episode),
                   '--hard-batch-seed', str(batch_seed), '--task-time-limit-s', '30',
                   '--measured-carry-preflight']
        return common + list(extra)
    if task == 'ICL059_push_T':
        common += ['--split', split, '--layout-episode', str(episode)]
        if split == 'hard':
            common += ['--hard-batch-seed', str(batch_seed)]
        return common + list(extra)
    if task == 'ICL062_stack_bowls':
        common += ['--motion-profile', 'fast', '--joint-speed', '1.5', '--ee-speed', '0.3']
    if task == 'ICL012_insert_tubes':
        common += ['--record-video', '--execution-profile', 'fast30']
    if task == 'ICL011_plug_in_charger':
        common += ['--execution-profile', 'fast30']
    if task == 'ICL013_insert_key_turn':
        common += ['--layout-source', 'generated', '--record-video',
                   '--execution-profile', 'fast30']
    if task == 'ICL035_fill_pen_holder':
        common += ['--motion-time-scale', '0.75']
    if task == 'ICL032_sort_blocks_size':
        common += ['--run-isaac', '--unisolated', '--count', '1', '--max-attempts', '1']
    if split == 'hard':
        common += ['--hard']
        if task == 'ICL005_beat_block_hammer':
            common += ['--episode-index', str(episode), '--batch-seed', str(batch_seed)]
        elif task == 'ICL060_put_bottles_into_dustbin':
            common += ['--layout-index', str(episode), '--hard-batch-seed', str(batch_seed)]
        else:
            common += ['--hard-episode-index', str(episode), '--hard-batch-seed', str(batch_seed)]
    return common + list(extra)


def accepted_episode(directory, returncode):
    if returncode != 0:
        return False
    path = Path(directory) / 'result.json'
    if not path.is_file():
        return False
    result = json.loads(path.read_text())
    return (result.get('success') is True and not result.get('failure_reasons')
            and result.get('expert_data_eligible') is not False
            and not any(result.get(key) for key in ['audit_only', 'planning_only', 'scene_check', 'control_check']))


def stop_worker(process):
    """Reap only the native process group started by this collector."""
    import signal
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main(argv=None, task=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default=task)
    parser.add_argument('--robot', choices=['x5', 'franka'], default='x5')
    parser.add_argument('--franka-layout', type=Path, help='Explicit layout JSON for a Franka pilot')
    parser.add_argument('--franka-config', type=Path, help='Franka hardware YAML with locally resolved assets')
    parser.add_argument('--franka-preflight', action='store_true', help='Prepare a Franka pilot without starting physics')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--check', action='store_true', help='Check runtime dependencies; do not launch physics')
    parser.add_argument('--dry-run', action='store_true', help='Print native commands without starting workers')
    parser.add_argument('--split', choices=['clean', 'hard'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-seed', type=int, default=42)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--start-episode', type=int, default=0)
    parser.add_argument('--attempts', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=3600)
    parser.add_argument('--output', type=Path)
    parser.add_argument('native_arguments', nargs=argparse.REMAINDER, help='Native options after --')
    args = parser.parse_args(argv)
    if args.robot == 'franka':
        return run_franka(args, parser, resolve_task, stop_worker)
    if args.franka_layout or args.franka_config or args.franka_preflight:
        parser.error('Franka pilot options require --robot franka')
    configs = task_configs()
    if args.list:
        for name, config in sorted(configs.items()):
            print(name, ','.join(config['splits']))
        return 0
    if not args.task:
        parser.error('--task is required; use --list')
    try:
        name = resolve_task(args.task, configs)
    except ValueError as exc:
        parser.error(str(exc))
    config = configs[name]
    split = args.split or config['splits'][0]
    if split not in config['splits']:
        parser.error(f'{name} supports: ' + ', '.join(config['splits']))
    if (args.gpu < 0 or args.seed < 0 or args.batch_seed < 0 or args.start_episode < 0
        or args.episodes < 1 or args.start_episode + args.episodes > 75 or args.attempts < 1 or args.timeout <= 0):
        parser.error('GPU/seeds must be nonnegative; episodes must fit slots 0..74; limits must be positive')
    configure(name)
    if args.check:
        report = check_runtime(name, split=split)
        print(json.dumps(report, indent=2))
        return 0 if report['ready'] else 2
    output = (args.output or repository_root() / 'outputs' / name / split).expanduser().absolute()
    extra = args.native_arguments[1:] if args.native_arguments[:1] == ['--'] else args.native_arguments
    if any(value.split('=', 1)[0] in {'--output-dir', '--record'} for value in extra):
        parser.error('Configure output with --output; native output overrides are not supported')
    entry = config['hard_entry'] if split == 'hard' else config['entry']
    env = os.environ.copy()
    env['PYTHONPATH'] = str(repository_root() / 'src')
    env['PYTHONUNBUFFERED'] = '1'
    env['T1_PHYSICAL_GPU'] = str(args.gpu)
    commands = []
    for slot in range(args.start_episode, args.start_episode + args.episodes):
        destination = output / f'episode_{slot:03d}'
        arguments = native_arguments(name, split, args.gpu, args.seed + slot, slot, args.batch_seed, destination, extra)
        commands.append([sys.executable, '-m', 'collection_pipeline.task_worker', '--task', name, '--entry', entry, '--', *arguments])
    if args.dry_run:
        print(json.dumps({'task': name, 'split': split, 'commands': commands}, indent=2))
        return 0
    report = check_runtime(name, split=split)
    if not report['ready']:
        parser.error('Runtime is incomplete:\n' + '\n'.join(report['issues']))
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output / '.collection.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another collector holds this output directory')
    for offset, command in enumerate(commands):
        slot = args.start_episode + offset
        destination = output / f'episode_{slot:03d}'
        if destination.exists():
            parser.error('Refusing to overwrite existing episode: ' + str(destination))
        completed = False
        first_attempt = 0
        attempts_root = output / '.attempts'
        while (attempts_root / f'episode_{slot:03d}_attempt_{first_attempt:02d}').exists() or \
              (attempts_root / f'episode_{slot:03d}_attempt_{first_attempt:02d}.log').exists():
            first_attempt += 1
        for attempt in range(args.attempts):
            attempt += first_attempt
            stage = output / '.attempts' / f'episode_{slot:03d}_attempt_{attempt:02d}'
            if stage.exists():
                parser.error('Refusing to overwrite existing attempt: ' + str(stage))
            stage.parent.mkdir(parents=True, exist_ok=True)
            arguments = native_arguments(name, split, args.gpu, args.seed + slot + attempt * 100003,
                                         slot, args.batch_seed, destination, extra)
            command = [sys.executable, '-m', 'collection_pipeline.task_worker', '--task', name, '--entry', entry, '--', *arguments]
            print(shlex.join(command), flush=True)
            log = stage.with_suffix('.log')
            with log.open('wb') as stream:
                process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    stop_worker(process)
                    code = 124
                except BaseException:
                    stop_worker(process)
                    raise
            if accepted_episode(destination, code):
                completed = True
                print('Collected:', destination, flush=True)
                break
            if destination.exists():
                destination.rename(stage)
            print(f'Attempt failed; inspect {log}', file=sys.stderr, flush=True)
        if not completed:
            return 1
    return 0
