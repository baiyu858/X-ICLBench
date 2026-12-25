"""Stage the shared scene and checksum-verified official task objects locally."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / 'ICL018_open_close_laptop/runtime'
ASSETS = ROOT / 'runtime/Assets'
SOURCE = 'https://huggingface.co'
DATASET = 'RoboDojo-Benchmark/RoboDojo'
MODELS = ('Articulation/toaster/00000', 'Articulation/toaster/00001', 'Geometry/bread_shelf/00000',
          'Rigid/bread/00000', 'Rigid/plate/00002', 'Geometry/camera_stand/00000')


def curl(url, *options):
    return subprocess.check_output(['curl', '-fsSL', '--retry', '3', '--max-time', '120', *options, url])


def stage_scene():
    repo = ROOT / 'runtime/RoboDojo'
    repo.mkdir(exist_ok=True)
    for name in ('env', 'env_cfg', 'task', 'src', 'utils'):
        shutil.copytree(REFERENCE / 'robodojo_snapshot' / name, repo / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('Background', 'Material', 'Robots', 'Room'):
        shutil.copytree(REFERENCE / 'robodojo_assets' / name, ASSETS / name, dirs_exist_ok=True,
                        ignore=lambda base, names: [name for name in names if (Path(base) / name).is_symlink()])
    for name, target in (('Assets', ASSETS), ('third_party', Path('/data0/ouziyi/workspace/RoboDojo/third_party'))):
        link = repo / name
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)



def stage_objects():
    revision = json.loads(curl(f'{SOURCE}/api/datasets/{DATASET}'))['sha']
    def download(model):
        prefix = f'Assets/Object/RoboDojo/{model}'
        files = json.loads(curl(f'{SOURCE}/api/datasets/{DATASET}/tree/{revision}/{prefix}'))
        records = []
        for entry in files:
            if entry['type'] != 'file':
                continue
            relative = Path(entry['path']).relative_to('Assets')
            destination = ASSETS / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            expected = entry['lfs']['oid']
            if not destination.is_file() or hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
                temporary = destination.with_suffix(destination.suffix + '.part')
                curl(f'{SOURCE}/datasets/{DATASET}/resolve/{revision}/{entry["path"]}', '-o', str(temporary))
                if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Asset checksum mismatch: {relative}')
                temporary.replace(destination)
            records.append({'path': str(relative), 'sha256': expected})
        if len(records) < 2:
            raise RuntimeError(f'Incomplete official object: {model}')
        return records
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = [entry for model in pool.map(download, MODELS) for entry in model]
    (ROOT / 'configs/asset_provenance.json').write_text(json.dumps(
        {'dataset': DATASET, 'revision': revision, 'models': records,
         'scene_reference': str(REFERENCE / 'robodojo_assets/ready.sha256')}, indent=2) + '\n')


if __name__ == '__main__':
    import sys
    if "--objects-only" not in sys.argv:
        stage_scene()
    stage_objects()
