"""Resolve Franka assets from explicit runtime roots and task-local bundles."""
from pathlib import Path
import os
import re

# Paths used by the archived hardware configurations. Preserve the source
# configuration bytes and map only known assets to their installed location.
_ARCHIVED_HARDWARE = {
    '/autodl-fs/data/kangning/franka_config/robot_assets/franka/Franka.usd':
        ('ROBODOJO_ASSET_ROOT', 'Robots/franka/Franka.usd'),
    '/autodl-fs/data/kangning/franka_config/robot_assets/camera_stand/object.usd':
        ('ROBODOJO_ASSET_ROOT', 'Object/RoboDojo/Geometry/camera_stand/00000/object.usd'),
}
for prefix in ('/autodl-fs/data/kangning/franka_config/assets',
               '/data0/kangning/workspace/franka_validation_kn/franka_config/assets'):
    suffix = 'd435_robotwin/robotwin_d435_with_mount.usdc'
    _ARCHIVED_HARDWARE[f'{prefix}/{suffix}'] = ('XICLBENCH_FRANKA_ASSET_ROOT', suffix)


def task_asset_path(task_root, value):
    """Resolve an asset relative to the task package and keep it inside assets/."""
    relative = Path(value)
    if relative.is_absolute() or relative.parts[:1] != ('assets',):
        raise ValueError(f'Expected a task-relative path under assets/: {value}')
    path = (task_root / relative).resolve()
    if not path.is_relative_to((task_root / 'assets').resolve()):
        raise ValueError(f'Task asset escapes assets/: {value}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def asset_candidates(value, config_path=None, environ=None):
    environ = os.environ if environ is None else environ
    robo_assets = environ.get('ROBODOJO_ASSET_ROOT')
    if not robo_assets and environ.get('ROBODOJO_ROOT'):
        robo_assets = str(Path(environ['ROBODOJO_ROOT']).expanduser() / 'Assets')
    roots = dict(environ)
    if robo_assets:
        roots['ROBODOJO_ASSET_ROOT'] = robo_assets
    token = re.fullmatch(r'\$\{([A-Z][A-Z0-9_]*)\}/(.+)', str(value))
    if token:
        variable, suffix = token.groups()
        return [Path(roots[variable]).expanduser() / suffix] if roots.get(variable) else []

    raw = Path(value).expanduser()
    candidates = []
    alias = _ARCHIVED_HARDWARE.get(str(raw))
    if alias and roots.get(alias[0]):
        candidates.append(Path(roots[alias[0]]).expanduser() / alias[1])
    if raw.is_absolute():
        candidates.append(raw)
    elif config_path is not None:
        candidates.append(Path(config_path).expanduser().resolve().parent / raw)
    for variable in ("ROBODOJO_ROOT", "ROBODOJO_ASSET_ROOT", "XICLBENCH_FRANKA_ASSET_ROOT", "ROBODOJO_TASK_ROOT"):
        root_value = environ.get(variable)
        if not root_value:
            continue
        root = Path(root_value).expanduser()
        if raw.is_absolute():
            parts = raw.parts
            try:
                marker = parts.index("Assets")
            except ValueError:
                marker = -1
            if marker >= 0:
                start = marker + (variable == 'ROBODOJO_ASSET_ROOT')
                candidates.append(root.joinpath(*parts[start:]))
            if variable == "ROBODOJO_TASK_ROOT" and "shared_runtime" in parts:
                marker = parts.index("shared_runtime")
                start = marker + (variable == 'ROBODOJO_ASSET_ROOT')
                candidates.append(root.joinpath(*parts[start:]))
        else:
            candidates.append(root / raw)
    unique = []
    seen = set()
    for candidate in candidates:
        key = str(candidate.resolve(strict=False))
        if key not in seen:
            unique.append(candidate)
            seen.add(key)
    return unique

def resolve_asset(value, config_path=None, environ=None):
    for candidate in asset_candidates(value, config_path, environ):
        if candidate.is_file():
            return candidate.resolve()
    return None


def require_asset(value, config_path):
    path = resolve_asset(value, config_path=config_path)
    if path is None:
        candidates = asset_candidates(value, config_path=config_path)
        checked = ', '.join(map(str, candidates)) or 'set the asset root named in the reference'
        raise FileNotFoundError(f'Franka asset {value}: {checked}')
    return path


def missing_assets(values, config_path=None, environ=None):
    return [(value, asset_candidates(value, config_path, environ)) for value in values
            if resolve_asset(value, config_path, environ) is None]
