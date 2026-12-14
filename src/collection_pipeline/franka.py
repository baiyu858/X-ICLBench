"""Read Franka source registrations and run explicitly configured pilots."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from .resource_paths import repository_root


def registrations(root):
    pattern = 'src/tasks/*/embodiments/franka/collection.json'
    return {path.parents[2].name: json.loads(path.read_text()) for path in root.glob(pattern)}


def runtime_issues(entry, pilot):
    issues = []
    if entry is None or not entry.is_file():
        issues.append('No local episode entry')
    if not pilot:
        issues.append('Source candidate only; an integrated collection pilot is unavailable')
        return issues
    for variable, suffix in (
        ('ROBODOJO_ROOT', 'Assets/Robots/franka'),
        ('ROBODOJO_TASK_ROOT', 'shared_runtime'),
    ):
        value = os.environ.get(variable)
        if not value or not (Path(value).expanduser() / suffix).is_dir():
            issues.append(f'Set {variable} to the installed runtime containing {suffix}')
    for module in ('yaml', 'numpy', 'omegaconf', 'antlr4'):
        if importlib.util.find_spec(module) is None:
            issues.append(f'Missing {module} in the simulator interpreter')
    return issues


def hardware_issues(path):
    if not path.is_file():
        return [f'Missing Franka hardware configuration: {path}']
    if importlib.util.find_spec('yaml') is None:
        return []
    import yaml

    try:
        config = yaml.safe_load(path.read_text())
        assets = [config['robot']['usd_path'], config['camera_stand']['usd']]
        visual = config['cameras']['wrist'].get('visual')
        if visual and visual.get('usd_path'):
            assets.append(visual['usd_path'])
        return [f'Missing hardware asset: {asset}' for asset in assets
                if not (path.parent / asset).is_file()]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        return [f'Invalid Franka hardware configuration: {error}']


def run_franka(args, parser, resolve_task, stop_worker):
    root = repository_root()
    configs = registrations(root)
    if args.list:
        for task, config in sorted(configs.items()):
            splits = config.get('pilot_splits', ())
            label = 'pilot:' + ','.join(splits) if splits else 'source candidate'
            print(task, label)
        return 0
    if not args.task:
        parser.error('--task is required; use --list')
    try:
        task = resolve_task(args.task, configs)
    except ValueError as error:
        parser.error(str(error))
    config = configs[task]
    split = args.split or 'clean'
    folder = root / 'src/tasks' / task / 'embodiments/franka'
    variants = config.get('source_variants')
    chosen = config
    if variants:
        chosen = next((variant for variant in variants if variant['scope'] == split), None)
        if chosen is None:
            chosen = next((variant for variant in variants
                           if variant['scope'] in {'delivery', 'active', 'task'}), {})
    entry_name = chosen.get('entry')
    entry = folder / entry_name if entry_name else None
    if entry is not None and folder.resolve() not in entry.resolve().parents:
        parser.error('The Franka entry must be inside its embodiment')
    pilot = split in config.get('pilot_splits', ())
    issues = runtime_issues(entry, pilot)
    hardware = (args.franka_config or folder / config['robot_config']).expanduser().resolve() if pilot else None
    if hardware is not None:
        issues.extend(hardware_issues(hardware))
    if args.check:
        print(json.dumps({
            'task': task, 'robot': 'franka', 'split': split,
            'entry': entry_name, 'verified_splits': config['verified_splits'],
            'source': chosen.get('artifact', chosen.get('source')),
            'source_selection': chosen.get('selection', config.get('source_selection')) if chosen else None,
            'ready': not issues, 'issues': issues,
        }, indent=2))
        return 2 if issues else 0
    if not pilot or entry is None:
        parser.error(f'{task} Franka {split} is a source candidate; see --check')
    if (args.gpu < 0 or args.episodes != 1 or not 0 <= args.start_episode < 75 or args.timeout <= 0
            or args.seed != 42 or args.batch_seed != 42 or args.attempts != 3 or args.native_arguments):
        parser.error('Franka pilots run one explicit layout; seed generation, retries and native overrides are unavailable')
    if args.franka_layout is None or not args.franka_layout.is_file():
        parser.error('--franka-layout must point to an existing layout JSON')
    output = (args.output or root / 'outputs' / task / 'franka' / split).expanduser().resolve()
    destination = output / f'episode_{args.start_episode:03d}'
    command = [sys.executable, str(entry), '--gpu', str(args.gpu),
               '--layout', str(args.franka_layout.resolve()), '--out', str(destination),
               '--franka-config', str(hardware)]
    if args.franka_preflight:
        command.append('--preflight')
    if args.dry_run:
        print(json.dumps({'task': task, 'robot': 'franka', 'split': split,
                          'commands': [command], 'verified_splits': config['verified_splits']}, indent=2))
        return 0
    if issues:
        parser.error('Franka runtime is incomplete: ' + '; '.join(issues))
    if destination.exists():
        parser.error('Refusing to overwrite existing episode: ' + str(destination))
    env = os.environ.copy()
    imports = [str(root / 'src/core/common/franka'), str(root / 'src')]
    if env.get('PYTHONPATH'):
        imports.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(imports)
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        result = process.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        stop_worker(process)
        return 124
    except BaseException:
        stop_worker(process)
        raise
    if result or args.franka_preflight:
        return result
    report = destination / 'result.json'
    try:
        outcome = json.loads(report.read_text())
    except (OSError, ValueError) as error:
        print(f'Franka pilot did not write a readable acceptance report: {error}', file=sys.stderr)
        return 1
    return 0 if isinstance(outcome, dict) and outcome.get('accepted') is True else 1
