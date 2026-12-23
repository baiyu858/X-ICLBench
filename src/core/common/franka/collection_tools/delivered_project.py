"""Run a recovered successful project through an isolated Franka episode entry."""
from abc import ABC, abstractmethod
import argparse
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import traceback

from franka_config import load_task_bundle
from .frozen_case import load_case, runtime_paths


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def copy_metadata(source, destination):
    """Keep immutable binary dependencies shared while isolating editable input."""
    source = Path(source)
    if source.suffix in {'.py', '.json', '.jsonl', '.yaml', '.yml', '.usda'}:
        return shutil.copy2(source, destination)
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        return shutil.copy2(source, destination)
    return str(destination)


class DeliveredProjectCollector(ABC):
    """Restore source inputs and use the delivered task's physical controller."""

    task_name = ''

    def __init__(self, args, native):
        self.args = args
        self.native = Path(native).resolve()
        self.task = self.native.parents[2]
        self.workspace = args.out.parent/'project'
        self.runtime = self.workspace/'runtime'
        self.context = {}
        self.app = None

    @classmethod
    def cli(cls, native):
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument('--gpu', type=int, required=True)
        parser.add_argument('--out', type=Path, required=True)
        parser.add_argument('--case', type=int, required=True)
        parser.add_argument('--plan', type=Path, required=True)
        parser.add_argument('--franka-config', type=Path, required=True)
        parser.add_argument('--preflight', action='store_true')
        return cls(parser.parse_args(), native).run()

    def bundle_source(self, config):
        override = os.environ.get('XICLBENCH_DELIVERY_BUNDLE_ROOT')
        if override:
            root = Path(override).expanduser()/self.task_name/'reference'
            if not (root/'assets/shared').is_dir():
                raise FileNotFoundError(root/'assets/shared')
            return root
        expected = {key: {'path': config[key], 'sha256': config[key+'_sha256']}
                    for key in ('task_reproduction', 'shared_assets')}
        version = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()[:20]
        cache_root = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'xiclbench'
        cache_root = Path(os.environ.get('XICLBENCH_CACHE_ROOT', cache_root)).expanduser()
        cache = cache_root/'franka_delivery'/self.task_name/version
        cache.mkdir(parents=True, exist_ok=True)
        marker = cache/'delivery.json'
        with (cache/'prepare.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if marker.is_file() and json.loads(marker.read_text()) == expected:
                return cache/'bundle'
            bundle = cache/'bundle'
            bundle.mkdir(exist_ok=True)
            for key in ('task_reproduction', 'shared_assets'):
                archive = Path(config[key])
                with archive.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if digest != config[key+'_sha256']:
                    raise ValueError(f'Delivered archive differs from its recorded version: {archive}')
                with tarfile.open(archive) as tar:
                    tar.extractall(bundle, filter='data')
            write_json(marker, expected)
        return bundle

    def localize(self, text):
        for prefix in (
            '/root/autodl-tmp/ljx-f/fs_mirror/official/',
            '/root/autodl-fs/ljx-f/official/',
            '/autodl-fs/ljx-f/official/',
            '/autodl-fs/data/ljx-f/official/',
        ):
            text = text.replace(prefix+self.task_name, str(self.workspace))
        text = text.replace('@TASK_ROOT@', str(self.workspace))
        common = Path(__file__).resolve().parents[1]
        text = text.replace('@COMMON_FRANKA_ROOT@', str(common))
        return text

    def prepare(self):
        config = json.loads((self.native/'configs/delivered_source.json').read_text())
        self.plan, self.row = load_case(self.args.plan, self.args.case, self.task)
        self.case = self.row['source_episode']
        bundle = load_task_bundle(config_path=self.args.franka_config)
        self.common = bundle['common']
        if self.common['_sha256'] != config['franka_config_sha256']:
            raise ValueError('The delivered sample requires the public Franka hardware')
        source = self.bundle_source(config)
        self.workspace.mkdir(parents=True, exist_ok=False)
        shutil.copytree(source/'assets', self.workspace/'assets', symlinks=True, copy_function=copy_metadata)
        for name in ('source', 'configs', 'inputs', 'reports', 'runtime'):
            original = source/name
            target = self.workspace/name
            if original.is_dir():
                shutil.copytree(original, target, symlinks=True, copy_function=copy_metadata)
            else:
                target.mkdir()
        # Preserve original source and binary asset bytes. Only task-local input
        # paths and known rendering/resource adapters are localized.
        for name in ('configs', 'inputs', 'reports', 'runtime'):
            for path in (self.workspace/name).rglob('*'):
                if path.is_symlink() or not path.is_file():
                    continue
                if path.suffix in {'.json', '.jsonl', '.yaml', '.yml', '.usda'}:
                    original = path.read_text()
                    localized = self.localize(original)
                    if localized != original:
                        path.write_text(localized)
        code = self.workspace/'code'
        code.mkdir()
        for path in self.native.glob('*.py'):
            if path.name != 'run_franka.py':
                (code/path.name).write_text(self.localize(path.read_text()))
        for path in (self.native/'configs').glob('*'):
            if path.name not in ('delivered_source.json', 'clean_sample.json', 'hard_sample.json'):
                destination = self.workspace/'configs'/path.name
                if path.suffix in {'.json', '.yaml', '.yml'}:
                    destination.write_text(self.localize(path.read_text()))
                else:
                    shutil.copyfile(path, destination)
        shutil.copyfile(self.args.franka_config, self.workspace/'configs/franka.yml')
        for path in (self.workspace/'inputs/franka').glob('*/*/effective_scene.json'):
            effective = json.loads(path.read_text())
            key = 'runtime_layout' if self.task_name.startswith('ICL012') else 'effective_layout'
            if key in effective:
                effective[key]['Table'].update(
                    scale=self.common['table']['size_m'], default_pos=self.common['table']['center_m'])
                write_json(path, effective)
                replay_path = path.with_name('replay_plan.json')
                if replay_path.is_file():
                    replay = json.loads(replay_path.read_text())
                    replay['effective_layout_sha256'] = hashlib.sha256(json.dumps(
                        effective[key], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                    write_json(replay_path, replay)
        for name in ('attempts', 'reports/performance', 'source/runtime_bundles'):
            (self.workspace/name).mkdir(parents=True, exist_ok=True)
        (self.runtime/'worker.log').touch()
        self.repo = runtime_paths()
        tasks = self.task.parent
        sys.path[:0] = [
            str(code),
            str(self.workspace/'source/x5'),
            str(self.task/'collection_tools'),
            str(tasks/'ICL035_fill_pen_holder/collection_tools/franka/native'),
            str(tasks/'ICL059_push_T/collection_tools/franka/native'),
            str(tasks/'ICL057_play_Xylophone/collection_tools/franka/native'),
        ]
        self.prepare_task()
        self.context.update(TASK=self.workspace, RUNTIME=self.runtime, selected_case=self.case)
        print(f'Prepared delivered {self.task_name} {self.case}', flush=True)

    def prepare_task(self):
        """Apply task-specific source preparation before simulator startup."""

    def execute(self, filename):
        path = self.workspace/'code'/filename
        exec(compile(path.read_text(), str(path), 'exec'), self.context)

    @abstractmethod
    def collect(self):
        """Run the delivered physical task and independent acceptance."""

    def run(self):
        self.prepare()
        if self.args.preflight:
            return 0
        from icl059_launch import configure_native_asset_paths, launch_app
        self.app = launch_app(self.repo, self.args.gpu, self.runtime/'kit.log')
        self.context['app'] = self.app
        try:
            configure_native_asset_paths(Path(os.environ['ROBODOJO_ASSET_ROOT']))
            self.localize_asset_layers()
            self.collect()
        except Exception as error:
            traceback.print_exc()
            control = self.context.get('c')
            output = getattr(control, 'out', self.args.out)
            if output.is_dir() and output != self.args.out and output.name != 'collector_preparation':
                output.rename(self.args.out)
            path = self.args.out/'result.json'
            if path.is_file():
                result = json.loads(path.read_text())
                result.update(status='failed', accepted=False, error=repr(error))
                write_json(path, result)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        self.app.close(wait_for_replicator=False, skip_cleanup=True)
        return 0

    def localize_asset_layers(self):
        from pxr import Sdf

        isaac = importlib.util.find_spec('isaacsim')
        kit_mdl = Path(next(iter(isaac.submodule_search_locations)))/'kit/mdl'
        changed = []
        for path in (self.workspace/'assets/shared').rglob('*'):
            if not path.is_file() or path.suffix not in {'.usd', '.usda', '.usdc'}:
                continue
            layer = Sdf.Layer.FindOrOpen(str(path))
            if layer is None:
                raise RuntimeError(f'Could not read archived USD {path}')
            asset_paths = set(layer.GetExternalReferences())

            def collect_asset_attributes(spec_path):
                spec = layer.GetObjectAtPath(spec_path)
                if not isinstance(spec, Sdf.AttributeSpec):
                    return
                if spec.typeName not in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                    return
                value = spec.default
                if value is None:
                    return
                values = [value] if isinstance(value, Sdf.AssetPath) else value
                asset_paths.update(asset.path for asset in values if asset.path)

            layer.Traverse(Sdf.Path.absoluteRootPath, collect_asset_attributes)
            references = {}
            for value in asset_paths:
                localized_value = self.localize(value)
                # Shared distractor models were sometimes authored in another
                # task's directory, but their dependencies are in this bundle.
                for prefix in (
                    '/root/autodl-tmp/ljx-f/fs_mirror/official/',
                    '/root/autodl-fs/ljx-f/official/',
                    '/autodl-fs/ljx-f/official/',
                    '/autodl-fs/data/ljx-f/official/',
                ):
                    if not value.startswith(prefix):
                        continue
                    parts = Path(value[len(prefix):]).parts
                    if len(parts) >= 4 and parts[0].startswith('ICL') and parts[1:3] == ('assets', 'shared'):
                        destination = self.workspace/'assets/shared'/Path(*parts[3:])
                        if not destination.is_file():
                            raise FileNotFoundError(f'Archived shared dependency is missing: {value}')
                        localized_value = str(destination)
                if value.startswith('/') and '/site-packages/isaacsim/kit/mdl/' in value:
                    destination = kit_mdl/value.split('/site-packages/isaacsim/kit/mdl/', 1)[1]
                    if not destination.is_file():
                        raise FileNotFoundError(f'Installed Kit material is missing: {destination}')
                    localized_value = str(destination)
                if localized_value != value:
                    references[value] = localized_value
            if not references:
                continue
            text = layer.ExportToString()
            localized = text
            for original, destination in sorted(references.items(), key=lambda item: -len(item[0])):
                localized = localized.replace(original, destination)
            if text == localized:
                continue
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            if not layer.ImportFromString(localized):
                raise RuntimeError(f'Could not relocate archived USD {path}')
            # Preserve USDA text encoding: USD dispatches explicit extensions
            # before reading the file header.
            temporary = path.with_name(path.name+'.localized'+path.suffix)
            if not layer.Export(str(temporary)):
                raise RuntimeError(f'Could not export relocated USD {path}')
            temporary.replace(path)
            changed.append({'path': str(path.relative_to(self.workspace)),
                            'source_sha256': before,
                            'references': references,
                            'runtime_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        by_path = {str((self.workspace/row['path']).resolve()): row for row in changed}
        manifest = self.workspace/'assets/shared/manifest.json'
        if by_path and manifest.is_file():
            data = json.loads(manifest.read_text())
            for section in ('files', 'root_assets'):
                for row in data.get(section, []):
                    relative = row.get('runtime_path')
                    if not relative:
                        continue
                    path = (self.workspace/'assets/shared'/relative).resolve()
                    update = by_path.get(str(path))
                    if update is None:
                        continue
                    for field in ('runtime_sha256', 'local_sha256'):
                        if field in row:
                            row['original_'+field] = row[field]
                            row[field] = update['runtime_sha256']
            write_json(manifest, data)
        write_json(self.runtime/'asset_path_localization.json', changed)
        print(f'Localized {len(changed)} archived USD dependency layers', flush=True)

    def accept(self, output):
        result_path = output/'result.json'
        result = json.loads(result_path.read_text())
        if not result['robot_task_success'] or result.get('error'):
            raise RuntimeError('Delivered task did not complete successfully')
        result.update(status='completed', accepted=True, independent_task_success=True,
                      writers_closed=True, output_complete=True)
        write_json(result_path, result)
        shutil.copyfile(self.runtime/'asset_path_localization.json', output/'asset_path_localization.json')
        write_json(output/'writers_closed.json', {'frames': result['frames'], 'errors': []})
        if output != self.args.out:
            output.rename(self.args.out)
