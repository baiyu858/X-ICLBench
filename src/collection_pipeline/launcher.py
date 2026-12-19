"""Collect fresh local episodes with native task success checks."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .dependency_check import check_runtime
from .resource_paths import configure, repository_root
from .task import native_arguments, task_for


def task_configs():
    base = repository_root() / 'src/tasks'
    return {p.parent.parent.name: json.loads(p.read_text()) for p in base.glob('*/configs/collection.json')}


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


def successful_result(directory, returncode):
    if returncode != 0:
        return None
    path = Path(directory) / 'result.json'
    try:
        result = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if (isinstance(result, dict) and result.get('success') is True
            and not result.get('failure_reasons') and result.get('expert_data_eligible') is not False
            and not any(result.get(key) for key in ('audit_only', 'planning_only', 'scene_check', 'control_check'))):
        return result
    return None


def accepted_episode(directory, returncode):
    return successful_result(directory, returncode) is not None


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
    task = task_for(name, config)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(repository_root() / 'src')
    env['PYTHONUNBUFFERED'] = '1'
    env['T1_PHYSICAL_GPU'] = str(args.gpu)
    slots = range(args.start_episode, args.start_episode + args.episodes)
    if args.dry_run:
        commands = [
            task.command(split, args.gpu, args.seed + slot, slot, args.batch_seed,
                         output / f'episode_{slot:03d}', extra)
            for slot in slots
        ]
        print(json.dumps({'task': name, 'split': split, 'commands': commands}, indent=2))
        return 0
    report = check_runtime(name, split=split)
    if not report['ready']:
        parser.error('Runtime is incomplete:\n' + '\n'.join(report['issues']))
    collection = EpisodeCollection(task, split, output, env, args, extra)
    try:
        return collection.run(slots)
    except (FileExistsError, BlockingIOError) as exc:
        parser.error(str(exc))


class EpisodeCollection:
    """Run native attempts and finish each successful episode under the output lock."""

    def __init__(self, task, split, output, env, options, extra):
        self.task = task
        self.split = split
        self.output = output
        self.env = env
        self.options = options
        self.extra = extra

    def run(self, slots):
        import fcntl

        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / '.collection.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError('Another collector holds this output directory') from exc
            for slot in slots:
                if not self.collect_slot(slot):
                    return 1
        return 0

    def collect_slot(self, slot):
        options = self.options
        destination = self.output / f'episode_{slot:03d}'
        if destination.exists() or destination.is_symlink():
            raise FileExistsError('Refusing to overwrite existing episode: ' + str(destination))
        first_attempt = 0
        attempts_root = self.output / '.attempts'
        while (attempts_root / f'episode_{slot:03d}_attempt_{first_attempt:02d}').exists() or (
            attempts_root / f'episode_{slot:03d}_attempt_{first_attempt:02d}.log'
        ).exists():
            first_attempt += 1
        for attempt in range(first_attempt, first_attempt + options.attempts):
            stage = attempts_root / f'episode_{slot:03d}_attempt_{attempt:02d}'
            if stage.exists() or stage.is_symlink():
                raise FileExistsError('Refusing to overwrite existing attempt: ' + str(stage))
            stage.parent.mkdir(parents=True, exist_ok=True)
            command = self.task.command(self.split, options.gpu,
                                        options.seed + slot + attempt * 100003, slot,
                                        options.batch_seed, destination, self.extra)
            print(shlex.join(command), flush=True)
            log = stage.with_suffix('.log')
            with log.open('wb') as stream:
                process = subprocess.Popen(command, env=self.env, stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    code = process.wait(timeout=options.timeout)
                except subprocess.TimeoutExpired:
                    stream.write(f'Collection attempt exceeded {options.timeout:g} seconds.\n'.encode())
                    stream.flush()
                    stop_worker(process)
                    code = 124
                except BaseException:
                    stop_worker(process)
                    raise
                if code:
                    stream.write(f'Native collector exit code: {code}\n'.encode())
            result = successful_result(destination, code)
            if result is not None:
                try:
                    self.task.finish_episode(destination, self.split, result)
                except (OSError, ValueError, ImportError) as exc:
                    with log.open('a') as stream:
                        print(f'Episode output validation failed: {exc}', file=stream)
                else:
                    print('Collected:', destination, flush=True)
                    return True
            if destination.exists() or destination.is_symlink():
                destination.rename(stage)
            print(f'Attempt failed; inspect {log}', file=sys.stderr, flush=True)
        return False
