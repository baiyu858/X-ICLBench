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
    pattern = 'src/tasks/*/configs/franka_collection.json'
    return {path.parents[1].name: json.loads(path.read_text()) for path in root.glob(pattern)}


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


class FrankaTask:
    """One registered task and its Franka source and collection configuration."""

    def __init__(self, root, name, config):
        self.root = root
        self.name = name
        self.config = config
        self.task_dir = root / 'src/tasks' / name
        self.source_dir = self.task_dir / 'collection_tools/franka'

    def support_label(self):
        for key, label in (('pilot_splits', 'pilot'), ('sample_cases', 'sample')):
            splits = self.config.get(key)
            if splits:
                return label + ':' + ','.join(splits)
        return 'source candidate'

    def source_for(self, split):
        variants = self.config.get('source_variants')
        if not variants:
            return self.config
        for variant in variants:
            if variant['scope'] == split:
                return variant
        return next((variant for variant in variants
                     if variant['scope'] in {'delivery', 'active', 'task'}), {})

    def collection(self, args, parser, stop_worker):
        configure(self.name)
        return FrankaCollection(self, args, parser, stop_worker)


class FrankaCollection:
    """Inspect, launch and validate one task's selected Franka split."""

    def __init__(self, task, args, parser, stop_worker):
        self.task = task
        self.args = args
        self.parser = parser
        self.stop_worker = stop_worker
        self.split = args.split or 'clean'
        self.folder = task.source_dir
        self.source = task.source_for(self.split)
        self.entry_name = self.source.get('entry')
        self.entry = self.folder / self.entry_name if self.entry_name else None
        if self.entry is not None and self.folder.resolve() not in self.entry.resolve().parents:
            parser.error('The Franka entry must be inside collection_tools/franka')
        self.pilot = self.split in task.config.get('pilot_splits', ())
        self.sample = task.config.get('sample_cases', {}).get(self.split)
        self.contract = native_entry_contract(self.entry)
        self.hardware = self.hardware_path()

    def hardware_path(self):
        path = self.args.franka_config
        if path is None and self.pilot:
            path = self.folder / self.task.config['robot_config']
        if path is None and self.sample:
            path = self.task.root / 'src/core/common/franka/franka_config/nas_collection.yml'
        return path.expanduser().resolve() if path is not None else None

    def readiness(self):
        issues = runtime_issues(self.entry, self.pilot or bool(self.sample))
        source_files = self.task.config.get('source_files', {})
        missing_sources = [name for name in source_files if not (self.folder / name).is_file()]
        if missing_sources:
            issues.append('Missing recovered Franka source files: ' + ', '.join(missing_sources))
        if self.hardware is not None:
            issues.extend(hardware_issues(self.hardware))
        sources_present = bool(source_files) and not missing_sources
        return issues, sources_present

    def report(self):
        issues, sources_present = self.readiness()
        if self.sample:
            from core.common.franka.collection_tools.frozen_case import load_case
            try:
                load_case(self.folder / self.sample['plan'], self.sample['id'], self.task.task_dir)
            except (OSError, ValueError, KeyError) as error:
                issues.append(f'Frozen sample: {error}')
        config = self.task.config
        print(json.dumps({
            'task': self.task.name, 'robot': 'franka', 'split': self.split,
            'entry': self.entry_name, 'verified_splits': config['verified_splits'],
            'source': self.source.get('artifact', self.source.get('source')),
            'source_selection': self.source.get('selection', config.get('source_selection'))
                                if self.source else None,
            'source_available': sources_present or self.contract['exists'],
            'entry_contract': self.contract,
            'integrated_pilot': self.pilot,
            'sample_case': self.sample,
            'task_assets_directory': (self.task.task_dir / 'assets').is_dir(),
            'franka_config_registered': self.hardware is not None,
            'ready': not issues, 'issues': issues,
        }, indent=2))
        return 2 if issues else 0

    def output_root(self):
        default = self.task.root / 'outputs' / self.task.name / 'franka' / self.split
        return (self.args.output or default).expanduser().resolve()

    def native_command(self, native_arguments):
        if not self.contract['main_guard'] or not self.contract['cli']:
            self.parser.error(f'{self.task.name} Franka {self.split} entry is a helper, '
                              'not a command-line collector; see --check')
        command = [sys.executable, str(self.entry), *native_arguments]
        destination = None
        if self.sample and not native_arguments:
            args = self.args
            case = self.sample['id']
            if (args.gpu < 0 or args.episodes != 1 or args.start_episode != case or args.timeout <= 0
                    or args.seed != 42 or args.batch_seed != 42 or args.attempts != 3 or args.franka_layout):
                self.parser.error('This Franka sample runs its registered case. Pass native plan options after --.')
            destination = self.output_root() / f'episode_{case:03d}'
            command += ['--case', str(case), '--plan', str(self.folder / self.sample['plan']),
                        '--gpu', str(args.gpu), '--out', str(destination),
                        '--franka-config', str(self.hardware)]
            if args.franka_preflight:
                command.append('--preflight')
        return command, destination

    def pilot_command(self):
        args = self.args
        if self.entry is None:
            self.parser.error(f'{self.task.name} Franka {self.split} has no registered native entry; see --check')
        if (args.gpu < 0 or args.episodes != 1 or not 0 <= args.start_episode < 75 or args.timeout <= 0
                or args.seed != 42 or args.batch_seed != 42 or args.attempts != 3 or args.native_arguments):
            self.parser.error('Franka pilots run one explicit layout; seed generation, retries and native overrides are unavailable')
        if args.franka_layout is None or not args.franka_layout.is_file():
            self.parser.error('--franka-layout must point to an existing layout JSON')
        destination = self.output_root() / f'episode_{args.start_episode:03d}'
        command = [sys.executable, str(self.entry), '--gpu', str(args.gpu),
                   '--layout', str(args.franka_layout.resolve()), '--out', str(destination),
                   '--franka-config', str(self.hardware)]
        if args.franka_preflight:
            command.append('--preflight')
        return command, destination

    def run_worker(self, command):
        env = os.environ.copy()
        root = self.task.root
        imports = [str(root / 'src/core/common/franka'), str(root / 'src')]
        if env.get('PYTHONPATH'):
            imports.append(env['PYTHONPATH'])
        env['PYTHONPATH'] = os.pathsep.join(imports)
        process = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            return process.wait(timeout=self.args.timeout)
        except subprocess.TimeoutExpired:
            self.stop_worker(process)
            return 124
        except BaseException:
            self.stop_worker(process)
            raise

    def validate_result(self, destination):
        report = destination / 'result.json'
        worker = 'Franka pilot' if self.pilot else 'Franka worker'
        try:
            outcome = json.loads(report.read_text())
        except (OSError, ValueError) as error:
            print(f'{worker} did not write a readable result: {error}', file=sys.stderr)
            return 1
        fields = ('accepted',) if self.pilot else (
            'robot_task_success', 'independent_task_success', 'writers_closed',
        )
        if not isinstance(outcome, dict) or not all(outcome.get(field) is True for field in fields):
            print(f'Franka episode failed acceptance: {report}', file=sys.stderr)
            return 1
        return 0

    def run(self):
        args = self.args
        if args.check:
            return self.report()
        arguments = args.native_arguments
        native_arguments = arguments[1:] if arguments[:1] == ['--'] else arguments
        if self.pilot:
            command, destination = self.pilot_command()
        else:
            command, destination = self.native_command(native_arguments)

        if args.dry_run:
            report = {
                'task': self.task.name, 'robot': 'franka', 'split': self.split,
                'commands': [command], 'verified_splits': self.task.config['verified_splits'],
            }
            if not self.pilot:
                requires_native_arguments = not native_arguments and self.sample is None
                if requires_native_arguments:
                    command.append('--help')
                report.update(mode='native-entry', entry=self.entry_name,
                              requires_native_arguments=requires_native_arguments)
            print(json.dumps(report, indent=2))
            return 0

        if self.pilot:
            issues, _ = self.readiness()
            if issues:
                self.parser.error('Franka runtime is incomplete: ' + '; '.join(issues))
        elif not native_arguments and not self.sample:
            self.parser.error('Pass the selected Franka entry options after --')
        if destination is not None and destination.exists():
            self.parser.error('Refusing to overwrite existing episode: ' + str(destination))
        result = self.run_worker(command)
        if result or destination is None or args.franka_preflight:
            return result
        return self.validate_result(destination)


def run_franka(args, parser, resolve_task, stop_worker):
    root = repository_root()
    configs = registrations(root)
    if args.list:
        for name, config in sorted(configs.items()):
            task = FrankaTask(root, name, config)
            print(task.name, task.support_label())
        return 0
    if not args.task:
        parser.error('--task is required; use --list')
    try:
        name = resolve_task(args.task, configs)
    except ValueError as error:
        parser.error(str(error))
    return FrankaTask(root, name, configs[name]).collection(args, parser, stop_worker).run()
