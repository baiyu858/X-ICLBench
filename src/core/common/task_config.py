"""Load and validate the shared seven-file task configuration contract."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_NAMES = (
    'collection.json',
    'scene.json',
    'randomization.json',
    'motion.json',
    'success.json',
    'clean.json',
    'hard.json',
)


@dataclass(frozen=True)
class TaskConfig:
    """Validated task configuration files plus the repository-wide settings."""

    task_dir: Path
    common: dict[str, Any]
    files: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, task_dir: str | Path, common_path: str | Path | None = None) -> 'TaskConfig':
        task_dir = Path(task_dir).resolve()
        config_dir = task_dir / 'configs'
        values = {name: _load_config(config_dir / name) for name in CONFIG_NAMES}
        if common_path is None:
            common_path = task_dir.parents[1] / 'configs' / 'common.json'
        common = _load_config(Path(common_path))
        return cls(task_dir=task_dir, common=common['parameters'],
                   files={Path(name).stem: value['parameters'] for name, value in values.items()})


def _load_config(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f'Missing task configuration: {path}') from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid JSON in task configuration {path}: {exc}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'Task configuration must be a JSON object: {path}')
    if value.get('schema_version') != 1:
        raise ValueError(f'Unsupported or missing schema_version in {path}')
    if not isinstance(value.get('parameters'), dict):
        raise ValueError(f'Task configuration parameters must be an object: {path}')
    return value
