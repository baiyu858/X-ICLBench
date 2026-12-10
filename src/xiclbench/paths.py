"""Resolve explicitly configured code, asset and output locations."""
import json
import hashlib
import os
from pathlib import Path
import re
import sys


def repository_root():
    return Path(__file__).resolve().parents[2]


def configure(task=None):
    root = repository_root()
    runtime = Path(os.environ.get('ROBODOJO_ROOT', root / 'third_party/RoboDojo')).expanduser()
    defaults = {
        'ROBODOJO_ROOT': str(runtime),
        'ROBODOJO_ASSET_ROOT': str(runtime / 'Assets'),
        'ROBODOJO_ISAACLAB_ROOT': str(runtime / 'third_party/IsaacLab'),
        'ROBODOJO_CUROBO_ROOT': str(runtime / 'third_party/curobo'),
        'XICLBENCH_TASK_PACKAGES': str(root / 'src/tasks/robodojo/task_packages'),
        'XICLBENCH_DATA_ROOT': str(root / 'data'),
        'XICLBENCH_SHARED_ASSETS': str(root / 'src/assets/shared'),
        'XICLBENCH_COMMON': str(root / 'src/core/common'),
        'ROBODOJO_CLUTTER_CATALOG': str(root / 'src/assets/shared/distractors/unified/catalog.json'),
        'XICLBENCH_CACHE_ROOT': str(Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'xiclbench'),
        'XICLBENCH_PYTHON': sys.executable,
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    source = str(root / 'src')
    if source not in sys.path:
        sys.path.insert(0, source)
    os.environ.setdefault('ASSETS_PATH', os.environ['ROBODOJO_ASSET_ROOT'])
    if task:
        os.environ['XICLBENCH_TASK_ROOT'] = str(root / 'src/tasks/robodojo/task_packages' / task)
        os.environ['XICLBENCH_TASK_ASSET_ROOT'] = str(Path(os.environ['XICLBENCH_CACHE_ROOT']) / task / 'Assets')
    return root


def expand_path(value):
    """Expand documented uppercase resource tokens without touching expressions."""
    configure()
    text = str(value)
    names = re.findall(r'\$\{([A-Z][A-Z0-9_]*)\}', text)
    missing = [name for name in names if name not in os.environ]
    if missing:
        raise ValueError('Missing resource configuration: ' + ', '.join(missing))
    for name in names:
        text = text.replace('${' + name + '}', os.environ[name])
    task_root = os.environ.get('XICLBENCH_TASK_ROOT')
    task_assets = os.environ.get('XICLBENCH_TASK_ASSET_ROOT')
    if task_root and task_assets:
        prefix = task_root + '/runtime/Assets'
        if text == prefix or text.startswith(prefix + '/'):
            text = task_assets + text[len(prefix):]
    # Older frozen resource manifests keep their logical task-local names.
    # Resolve them to the shared assets or the task's selected implementation.
    prefix = (task_root + '/runtime/shared_runtime') if task_root else None
    if prefix and (text == prefix or text.startswith(prefix + '/')):
        suffix = text[len(prefix):].lstrip('/')
        if suffix == 'assets' or suffix.startswith('assets/'):
            text = os.environ['XICLBENCH_SHARED_ASSETS'] + suffix[len('assets'):]
        elif suffix.endswith('.py') and '/' not in suffix:
            from .modules import module_path
            text = str(module_path(suffix))
        else:
            text = str(Path(os.environ['XICLBENCH_COMMON']) / suffix)
    return text


def expand_config(value):
    if isinstance(value, str):
        return expand_path(value) if '${' in value else value
    if isinstance(value, list):
        return [expand_config(v) for v in value]
    if isinstance(value, dict):
        return {expand_config(k): expand_config(v) for k, v in value.items()}
    return value


def load(stream, **kwargs):
    return expand_config(json.load(stream, **kwargs))


def loads(text, **kwargs):
    return expand_config(json.loads(text, **kwargs))


def canonical_config(value):
    """Make fixture checksums independent of the checkout location."""
    if isinstance(value, str):
        value = expand_path(value)
        names = ['XICLBENCH_SHARED_ASSETS', 'XICLBENCH_COMMON', 'XICLBENCH_TASK_ROOT', 'XICLBENCH_TASK_PACKAGES',
                 'ROBODOJO_ASSET_ROOT', 'ROBODOJO_ISAACLAB_ROOT', 'ROBODOJO_CUROBO_ROOT',
                 'ROBODOJO_ROOT', 'XICLBENCH_DATA_ROOT', 'XICLBENCH_CACHE_ROOT']
        for name in sorted(names, key=lambda n: len(os.environ.get(n, '')), reverse=True):
            prefix = os.environ.get(name)
            if prefix and (value == prefix or value.startswith(prefix + '/')):
                return '${' + name + '}' + value[len(prefix):]
        return value
    if isinstance(value, list):
        return [canonical_config(v) for v in value]
    if isinstance(value, dict):
        return {canonical_config(k): canonical_config(v) for k, v in value.items()}
    return value


def within_resource_root(path, root):
    """Permit bundled shared resources while retaining catalog path containment."""
    path, root = Path(path).resolve(), Path(root).resolve()
    if root in path.parents:
        return True
    task = os.environ.get('XICLBENCH_TASK_ROOT')
    if task:
        local = Path(task) / 'runtime/shared_runtime/assets'
        try:
            relative = root.relative_to(local.resolve())
        except ValueError:
            return False
        shared = (Path(os.environ['XICLBENCH_SHARED_ASSETS']) / relative).resolve()
        return shared in path.parents
    return False


def x5_config_digest(path):
    """Hash the planner configuration independently of its installed asset path."""
    import yaml
    config = yaml.safe_load(Path(path).read_text())
    asset_root = config['robot_cfg']['kinematics']['asset_root_path'].rstrip('/')

    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, str) and (value == asset_root or value.startswith(asset_root + '/')):
            return '${X5_ASSETS}' + value[len(asset_root):]
        return value

    payload = json.dumps(normalize(config), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
