"""Locate the shared implementation selected for an isolated task worker."""
import json
import os
from pathlib import Path

from .resource_paths import repository_root


def module_paths(task=None):
    root = repository_root()
    task_root = (root / 'src/tasks' / task
                 if task else Path(os.environ['XICLBENCH_TASK_ROOT'])
                 if os.environ.get('XICLBENCH_TASK_ROOT') else None)
    common = root / 'src/core/common'
    result = {p.stem: p for p in common.glob('*.py') if p.stem != '__init__'}
    if task_root:
        configs = task_root / 'configs'
        manifest_path = configs / 'modules.json'
        if (not manifest_path.exists() and not (configs / 'collection.json').exists()
                and (configs / 'franka_collection.json').is_file()):
            return result
        manifest = json.loads(manifest_path.read_text())
        for name, relative in manifest['modules'].items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.stem != name:
                raise ValueError('Invalid runtime module: ' + relative)
            result[name] = path
    return result


def module_path(name, task=None):
    if Path(name).stem == '__init__':
        return repository_root() / 'src/core/common/__init__.py'
    return module_paths(task)[Path(name).stem]


def source_files(task=None):
    """Include the active bootstrap and every selected implementation in audits."""
    paths = module_paths(task)
    paths['__init__'] = repository_root() / 'src/core/common/__init__.py'
    paths['runtime_registry'] = Path(__file__)
    return paths
