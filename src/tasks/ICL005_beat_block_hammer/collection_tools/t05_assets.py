"""Select a T05-only hammer variant without changing the official library."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from hashlib import sha256
import os
from pathlib import Path
HAMMER_SCALE = 2.0
HAMMER_EXTENTS_M = tuple((value * HAMMER_SCALE for value in (0.0587, 0.1588, 0.0145)))
ASSET_ROOT = _PublicPath(__file__).resolve().parents[1] / 'assets'
HAMMER_VARIANT_DIR = ASSET_ROOT / f'variants/hammer_red_head_{round(HAMMER_SCALE * 100):03d}/00000'
HAMMER_FACE_FILE = HAMMER_VARIANT_DIR / 'strike_face.json'

def prepare_t05_assets(repo, *, upright=False):
    from core.common.asset_paths import asset_root
    cache = _PublicPath(_public_path('${XICLBENCH_TASK_ASSET_ROOT}')).parent / 'hammer_overlays'
    source = asset_root(repo)
    if source.parent == cache.resolve():
        if upright:
            prepare_rack_assets(source)
        return source
    variant = HAMMER_VARIANT_DIR
    location_digest = sha256(os.fsencode(source) + b'\0' + os.fsencode(variant.resolve())).hexdigest()
    overlay = cache / location_digest
    for name in ('object.usdz', 'metadata.json'):
        if not (variant / name).is_file():
            raise FileNotFoundError(variant / name)

    def link(path, target):

        def same_target(existing, expected):
            if existing.is_symlink():
                actual = existing.readlink()
                if not actual.is_absolute():
                    actual = existing.parent / actual
                if os.path.abspath(actual) == os.path.abspath(expected):
                    return True
            return existing.resolve() == expected.resolve()
        if path == overlay / 'Object/RoboDojo/Geometry' and path.is_dir() and (not path.is_symlink()):
            for entry in target.iterdir():
                if entry.name == 't05_hammer_rack':
                    continue
                existing = path / entry.name
                if not existing.exists() and (not existing.is_symlink()):
                    existing.symlink_to(entry, target_is_directory=entry.is_dir())
                    continue
                if not existing.is_symlink() or not same_target(existing, entry):
                    raise RuntimeError(f'Conflicting native Geometry entry: {existing}')
            return
        try:
            path.symlink_to(target, target_is_directory=target.is_dir())
        except FileExistsError:
            if not same_target(path, target):
                raise RuntimeError(f'Conflicting T05 asset overlay: {path}')
    (current_source, current_overlay) = (source, overlay)
    for selected in ('Object', 'RoboDojo', 'Rigid', 'hammer', '00000'):
        current_overlay.mkdir(parents=True, exist_ok=True)
        for entry in current_source.iterdir():
            if entry.name != selected:
                link(current_overlay / entry.name, entry)
        if selected == '00000':
            link(current_overlay / selected, variant)
        else:
            current_source = current_source / selected
            current_overlay = current_overlay / selected
    os.environ['ROBODOJO_ASSET_ROOT'] = str(overlay)
    os.environ['ASSETS_PATH'] = str(overlay)
    if upright:
        prepare_rack_assets(overlay)
    return overlay

def prepare_rack_assets(overlay):
    """Register only inside the task's overlay; never write through a symlink."""
    import json
    import shutil
    from itertools import product
    import numpy as np
    parent = overlay / 'Object/RoboDojo/Geometry'
    if parent.is_symlink():
        source = parent.resolve()
        parent.unlink()
        parent.mkdir()
        for entry in source.iterdir():
            (parent / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    if not parent.is_dir():
        raise RuntimeError('Missing private Geometry asset overlay')
    target = parent / 't05_hammer_rack/00000'
    target.mkdir(parents=True, exist_ok=True)
    design = ASSET_ROOT / 'variants/hammer_head_u_cradle'
    shutil.copyfile(design / 'rack.usda', target / 'object.usd')
    parts = _public_loads((design / 'geometry.json').read_text())['rack_parts']
    low = np.min([np.array(p['center']) - np.array(p['size']) / 2 for p in parts], axis=0)
    high = np.max([np.array(p['center']) + np.array(p['size']) / 2 for p in parts], axis=0)
    bounds = dict(vertices=list(map(list, product(*zip(low, high)))), extents=(high - low).tolist())
    metadata = dict(geometry=dict(aligned_bbox=bounds, oriented_bbox=bounds, bbox=[low.tolist(), high.tolist()], center=((low + high) / 2).tolist(), radius=float(np.linalg.norm(high - low) / 2)), physics={}, active={}, passive={}, visual={})
    (target / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
