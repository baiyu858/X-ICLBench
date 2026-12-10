"""Task-process-only startup diagnostics and frame lookup optimization."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import inspect
import os
from pathlib import Path
import sys

def select_curobo_source(repo, local_root):
    """Prefer a verified local mirror to avoid NAS reads at every kernel call."""
    override = os.environ.get('T05_CUROBO_ROOT')
    if override:
        root = Path(override)
        if not (root / 'curobo/_src/motion/motion_planner.py').is_file():
            raise RuntimeError('T05_CUROBO_ROOT must contain a complete cuRobo package')
        return root
    local_root = Path(local_root)
    if (local_root / 'copy_manifest.json').is_file() and (local_root / 'curobo/_src/motion/motion_planner.py').is_file() and (local_root / 'curobo/_src/curobolib/backends/cuda_core_backend/kernel_cache.py').is_file():
        return local_root
    return next((p / 'third_party/curobo' for p in (Path(_public_path('${ROBODOJO_ROOT}')), Path(repo)) if (p / 'third_party/curobo').is_dir()), None)

def install_frame_module_lookup():
    """Resolve frames from their actual globals instead of scanning all files.

    Python's generic inspect lookup stats every loaded module, including NAS
    files, when Warp asks which module called it. Frame globals identify that
    module directly. All non-frame lookups retain the standard implementation.
    """
    original = inspect.getmodule

    def frame_module(obj, _filename=None):
        if inspect.isframe(obj):
            module = sys.modules.get(obj.f_globals.get('__name__'))
            if module is not None and vars(module) is obj.f_globals:
                return module
        return original(obj, _filename)
    inspect.getmodule = frame_module
