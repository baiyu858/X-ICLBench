"""Configure writable simulator caches on any Linux host."""
import os
from pathlib import Path
import tempfile
from collection_pipeline.resource_paths import configure

def configure_fs_runtime(task_root):
    configure()
    cache = Path(os.environ['XICLBENCH_CACHE_ROOT']) / 'ICL057_play_Xylophone' / str(os.getpid())
    paths = {'TMPDIR': cache / 'tmp', 'XDG_CACHE_HOME': cache / 'cache', 'XDG_DATA_HOME': cache / 'data', 'XDG_CONFIG_HOME': cache / 'config', 'ROBODOJO_HOST_CACHE': cache, 'ROBODOJO_KIT_PORTABLE_ROOT': cache / 'kit', 'TORCH_EXTENSIONS_DIR': cache / 'torch', 'CUDA_CACHE_PATH': cache / 'cuda', 'WARP_CACHE_PATH': cache / 'warp', '__GL_SHADER_DISK_CACHE_PATH': cache / 'gl'}
    for (key, path) in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    tempfile.tempdir = str(paths['TMPDIR'])
    return {key: str(path) for (key, path) in paths.items()}

def wait_for_inode_headroom(path, minimum=2000):
    available = os.statvfs(path)
    if available.f_files and available.f_favail < minimum:
        raise OSError('Insufficient free filesystem inodes for collection')
