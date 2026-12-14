"""Read Franka source registrations and run explicitly configured pilots."""

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from .resource_paths import configure, repository_root
from core.common.franka.collection_tools.assets import missing_assets


def registrations(root):
    pattern = 'src/tasks/*/embodiments/franka/collection.json'
    return {path.parents[2].name: json.loads(path.read_text()) for path in root.glob(pattern)}


def native_entry_contract(entry):
    if entry is None or not entry.is_file():
        return {'exists': False, 'main_guard': False, 'cli': False, 'flags': []}
    try:
        tree = ast.parse(entry.read_text())
    except (OSError, SyntaxError):
        return {'exists': True, 'main_guard': False, 'cli': False, 'flags': []}
    main_guard = any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == '__name__'
        for node in ast.walk(tree)
    )
    delegated_classes = {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module
        and node.module.startswith('tasks.') and node.module.endswith('.collector')
        for alias in node.names
    }
    delegated_cli = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'cli' and isinstance(node.func.value, ast.Name)
        and node.func.value.id in delegated_classes
        for node in ast.walk(tree)
    )
    flag_tree = tree
    if delegated_cli:
        shared_entry = Path(__file__).parents[1] / 'core/common/franka/collection_tools/collector.py'
        flag_tree = ast.parse(shared_entry.read_text())
    flags = sorted({
        argument.value
        for node in ast.walk(flag_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'add_argument'
        for argument in node.args[:1]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
        and argument.value.startswith('--')
    })
    return {'exists': True, 'main_guard': main_guard, 'cli': bool(flags), 'flags': flags}


def runtime_issues(entry, integrated):
    issues = []
    if entry is None or not entry.is_file():
        issues.append('No local episode entry')
    if not integrated:
        issues.append('Source candidate only; an integrated collection pilot is unavailable')
        return issues
    for variable, suffix in (
        ('ROBODOJO_ROOT', '.'),
        ('ROBODOJO_ASSET_ROOT', 'Robots/franka'),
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
        return ['Missing PyYAML to inspect the Franka hardware configuration']
    import yaml

    try:
        config = yaml.safe_load(path.read_text())
        assets = [config['robot']['usd_path'], config['camera_stand']['usd']]
        visual = config['cameras']['wrist'].get('visual')
        if visual and visual.get('enabled') and visual.get('usd_path'):
            assets.append(visual['usd_path'])
        missing = missing_assets(assets, config_path=path)
        return [f'Missing hardware asset: {asset} (checked {len(candidates)} locations)'
                for asset, candidates in missing]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        return [f'Invalid Franka hardware configuration: {error}']


def run_franka(args, parser, resolve_task, stop_worker):
    root = repository_root()
    configs = registrations(root)
    if args.list:
        for task, config in sorted(configs.items()):
            splits = config.get('pilot_splits', ())
            samples = config.get('sample_cases', {})
            label = 'source candidate'
            if splits:
                label = 'pilot:' + ','.join(splits)
            elif samples:
                label = 'sample:' + ','.join(samples)
            print(task, label)
        return 0
    if not args.task:
        parser.error('--task is required; use --list')
    try:
        task = resolve_task(args.task, configs)
    except ValueError as error:
        parser.error(str(error))
    configure(task)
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
    sample = config.get('sample_cases', {}).get(split)
    entry_contract = native_entry_contract(entry)
    issues = runtime_issues(entry, pilot or bool(sample))
    hardware = args.franka_config
    if hardware is None and pilot:
        hardware = folder / config['robot_config']
    if hardware is None and sample:
        hardware = root / 'src/core/common/franka/franka_config/nas_collection.yml'
    if hardware is not None:
        hardware = hardware.expanduser().resolve()
    if hardware is not None:
        issues.extend(hardware_issues(hardware))
    if sample and args.check:
        from core.common.franka.collection_tools.frozen_case import load_case
        try:
            load_case(folder / sample['plan'], sample['id'], folder.parents[1])
        except (OSError, ValueError, KeyError) as error:
            issues.append(f'Frozen sample: {error}')
    if args.check:
        print(json.dumps({
            'task': task, 'robot': 'franka', 'split': split,
            'entry': entry_name, 'verified_splits': config['verified_splits'],
            'source': chosen.get('artifact', chosen.get('source')),
            'source_selection': chosen.get('selection', config.get('source_selection')) if chosen else None,
            'source_available': bool(entry and entry.is_file()),
            'entry_contract': entry_contract,
            'integrated_pilot': pilot,
            'sample_case': sample,
            'task_assets_directory': (root / 'src/tasks' / task / 'assets').is_dir(),
            'franka_config_registered': hardware is not None,
            'ready': not issues, 'issues': issues,
        }, indent=2))
        return 2 if issues else 0
    native_arguments = args.native_arguments[1:] if args.native_arguments[:1] == ['--'] else args.native_arguments
    if not pilot:
        if not entry_contract['main_guard'] or not entry_contract['cli']:
            parser.error(f'{task} Franka {split} entry is a helper, not a command-line collector; see --check')
        command = [sys.executable, str(entry), *native_arguments]
        destination = None
        if sample and not native_arguments:
            if (args.gpu < 0 or args.episodes != 1 or args.start_episode != sample['id'] or args.timeout <= 0
                    or args.seed != 42 or args.batch_seed != 42 or args.attempts != 3 or args.franka_layout):
                parser.error('This Franka sample runs its registered case. Pass native plan options after --.')
            output = (args.output or root / 'outputs' / task / 'franka' / split).expanduser().resolve()
            destination = output / f"episode_{sample['id']:03d}"
            command += ['--case', str(sample['id']), '--plan', str(folder / sample['plan']),
                        '--gpu', str(args.gpu), '--out', str(destination),
                        '--franka-config', str(hardware)]
            if args.franka_preflight:
                command.append('--preflight')
        if args.dry_run:
            if not native_arguments and not sample:
                command.append('--help')
            print(json.dumps({
                'task': task, 'robot': 'franka', 'split': split,
                'mode': 'native-entry', 'entry': entry_name,
                'requires_native_arguments': not native_arguments and sample is None,
                'commands': [command], 'verified_splits': config['verified_splits'],
            }, indent=2))
            return 0
        if not native_arguments and not sample:
            parser.error('Pass the selected Franka entry options after --')
        if destination is not None and destination.exists():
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
        if result or destination is None or args.franka_preflight:
            return result
        report = destination / 'result.json'
        try:
            outcome = json.loads(report.read_text())
        except (OSError, ValueError) as exc:
            print(f'Franka worker did not write a readable result: {exc}', file=sys.stderr)
            return 1
        required = ('robot_task_success', 'independent_task_success', 'writers_closed')
        if not isinstance(outcome, dict) or not all(outcome.get(key) is True for key in required):
            print(f'Franka episode failed acceptance: {report}', file=sys.stderr)
            return 1
        return 0
    if entry is None:
        parser.error(f'{task} Franka {split} has no registered native entry; see --check')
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
