"""Prepare a frozen case for an isolated Franka collection worker."""
import hashlib
import json
import os
from pathlib import Path
import sys

from collection_pipeline.resource_paths import configure, expand_config
from .assets import require_asset, task_asset_path


def load_case(plan_path, case_id, task_root):
    configure(task_root.name)
    plan = expand_config(json.loads(plan_path.read_text()))
    if plan['task'] != task_root.name:
        raise ValueError(f'{plan_path} is for {plan["task"]}, expected {task_root.name}')
    row = next((item for item in plan['rows'] if item['case_id'] == case_id), None)
    if row is None:
        raise ValueError(f'Case {case_id} is absent from {plan_path}')
    for label, ref in row['assets'].items():
        path = task_asset_path(task_root, ref) if ref.startswith('assets/') else require_asset(ref, plan_path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['asset_sha256'][label]:
            raise ValueError(f'Case {case_id} asset {label} differs from the collection record: {path}')
        row['assets'][label] = str(path)
    return plan, row


def runtime_paths():
    repo = Path(os.environ['ROBODOJO_ROOT']).expanduser().resolve()
    shared = os.environ.get('ROBODOJO_TASK_ROOT')
    if not shared or not (Path(shared).expanduser() / 'shared_runtime').is_dir():
        raise FileNotFoundError('Set ROBODOJO_TASK_ROOT to the directory containing shared_runtime')
    sys.path[:0] = [str(Path(shared).expanduser().resolve()), str(repo)]
    return repo
