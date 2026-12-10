"""Resolve the RoboDojo checkout from the shared installation or an override."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import os
from pathlib import Path
import sys
SHARED_ROOT = Path(__file__).resolve().parents[4]
ROBODOJO_ROOT = Path(os.environ.get('ROBODOJO_ROOT', SHARED_ROOT / 'workspace/RoboDojo'))
LEGACY_NAS_ROOT = Path(_public_path('${ROBODOJO_ROOT}'))

def local_code_root(root=None):
    root = Path(root or ROBODOJO_ROOT).expanduser().resolve()
    sdk = root / 'third_party/IsaacLab'
    for path in (root / 'env', sdk / 'apps/isaaclab.python.headless.rendering.kit', sdk / 'source/isaaclab'):
        if not path.exists():
            raise ValueError('Missing T02 runtime path: ' + str(path))
    sys.path[:] = [p for p in sys.path if not (p == str(LEGACY_NAS_ROOT) or p.startswith(str(LEGACY_NAS_ROOT) + '/'))]
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    return root
