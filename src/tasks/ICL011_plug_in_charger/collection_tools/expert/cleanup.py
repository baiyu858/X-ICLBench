"""T11 compatibility wrapper for shared Hard environment teardown."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def close_native_environment(env):
    from core.common.hard_scene import close_hard_environment
    close_hard_environment(env)
