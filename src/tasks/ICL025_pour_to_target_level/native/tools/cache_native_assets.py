"""Copy the active native assets locally under their existing resolver paths."""
from xiclbench.paths import expand_path
import hashlib
from pathlib import Path
import shutil
from scene import OFFICIAL, ROOT
ACTIVE = ('Material/material_0122', 'Room/Simple_Room_nolight', 'Robots/x5', 'Background', 'Material/material_0564')
CACHE = ROOT / 'cache/official_native_assets'

def copy_tree(source, target):
    for item in source.iterdir():
        if item.name in ('.thumbs', '__pycache__'):
            continue
        result = target / item.name
        if item.is_symlink():
            if not result.is_symlink():
                result.symlink_to(item.readlink())
            elif result.readlink() != item.readlink():
                raise ValueError(f'Cache symlink differs: {result}')
        elif item.is_dir():
            result.mkdir(exist_ok=True)
            copy_tree(item, result)
        else:
            if result.is_file() and item.stat().st_size == result.stat().st_size:
                with item.open('rb') as original_file, result.open('rb') as cached_file:
                    if hashlib.file_digest(original_file, 'sha256').digest() == hashlib.file_digest(cached_file, 'sha256').digest():
                        continue
            temporary = result.with_name(result.name + '.tmp')
            with item.open('rb') as original_file, temporary.open('wb') as cached_file:
                shutil.copyfileobj(original_file, cached_file, 1024 * 1024)
            temporary.replace(result)
if __name__ == '__main__':
    for subtree in ACTIVE:
        copy = CACHE / subtree
        ready = copy.with_name(copy.name + '.ready')
        if ready.is_file():
            continue
        copy.mkdir(parents=True, exist_ok=True)
        print(f'[ICL025] Copying official assets: {subtree}', flush=True)
        copy_tree(OFFICIAL / subtree, copy)
        ready.touch()
        print(f'[ICL025] Official asset cache ready: {subtree}', flush=True)
    for module in ('env', 'utils'):
        source = Path(expand_path('${ROBODOJO_ROOT}')) / module
        local = CACHE / f'native_{module}_sources'
        ready = CACHE / f'native_{module}_sources.ready'
        if ready.is_file():
            continue
        local.mkdir(parents=True, exist_ok=True)
        print(f'[ICL025] Caching official {module} Python source: {source}', flush=True)
        copy_tree(source, local)
        ready.touch()
        print(f'[ICL025] Local native {module} source cache ready: {local}', flush=True)
