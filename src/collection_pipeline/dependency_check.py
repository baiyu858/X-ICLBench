"""Check native runtime dependencies without starting Isaac Sim."""
import importlib.util
import os
from pathlib import Path

from .resource_paths import configure


def is_local_file(path):
    """Accept readable files under the configured runtime, including mounts."""
    try:
        with Path(path).open('rb') as stream:
            stream.read(1)
        return True
    except OSError:
        return False


def check_runtime(task=None, split=None):
    root = configure(task)
    runtime = Path(os.environ['ROBODOJO_ROOT'])
    assets = Path(os.environ['ROBODOJO_ASSET_ROOT'])
    sdk = Path(os.environ['ROBODOJO_ISAACLAB_ROOT'])
    required = {
        'RoboDojo task environment': runtime / 'env/environment/task_env.py',
        'dual X5 configuration': runtime / 'env_cfg/robot/dual_x5.yml',
        'native task registry': runtime / 'task/RoboDojo/task_registry.py',
        'X5 USD': assets / 'Robots/x5/ARX.usd',
        'X5 URDF': assets / 'Robots/x5/X5A.urdf',
        'X5 cuRobo configuration': assets / 'Robots/x5/curobo.yml',
        'IsaacLab rendering app': sdk / 'apps/isaaclab.python.headless.rendering.kit',
    }
    issues = []
    for relative in ['Room', 'Material', 'Background', 'Object/RoboDojo', 'Eval_Layout/RoboDojo']:
        directory = assets / relative
        if not directory.is_dir():
            issues.append(f'Official asset package incomplete: missing {directory}')
    for label, path in required.items():
        if not is_local_file(path):
            issues.append(f'{label}: missing or unreachable {path}')
        elif path.stat().st_size < 1024:
            with path.open('rb') as stream:
                if stream.read(80).startswith(b'version https://git-lfs.github.com/spec/'):
                    issues.append(f'{label}: Git LFS pointer; run git lfs pull in the asset checkout')
    for module in ['torch', 'isaacsim', 'isaaclab', 'curobo', 'numpy', 'scipy', 'yaml', 'pyarrow', 'PIL', 'omegaconf']:
        try:
            present = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            present = False
        if not present:
            issues.append(f'Python dependency missing: {module}')
    return {'ready': not issues, 'issues': issues,
            'scope': 'dependency availability only; does not certify physical task success'}
