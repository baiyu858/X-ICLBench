"""Select a T05-only hammer variant without changing the official library."""
import os
from pathlib import Path

HAMMER_SCALE = 2.0
HAMMER_EXTENTS_M = tuple(value * HAMMER_SCALE for value in (0.0587, 0.1588, 0.0145))
ROOT = Path('/autodl-fs/data/kangning/icl005_beat_block_hammer/ICL005_beat_block_hammer')
HAMMER_VARIANT_DIR = Path('/autodl-fs/data/kangning/icl005_beat_block_hammer/assets/hammer_variant/00000')
HAMMER_FACE_FILE = HAMMER_VARIANT_DIR / 'strike_face.json'


def prepare_assets(repo, *, upright=False):
    overlay=Path(__file__).resolve().parents[1]/'assets/shared/legacy_assets'
    for rel in ('Robots/franka/Franka.usd','Object/RoboDojo/Rigid/hammer/00000/object.usdz','Object/RoboDojo/Rigid/block/00001/object.usdz'):
        if not (overlay/rel).is_file():raise FileNotFoundError(overlay/rel)
    os.environ['ROBODOJO_ASSET_ROOT']=str(overlay)
    return overlay


def prepare_rack_assets(overlay):
    """Register only inside the task's overlay; never write through a symlink."""
    import json
    import shutil
    from itertools import product
    import numpy as np
    parent = overlay/'Object/RoboDojo/Geometry'
    if parent.is_symlink():
        source = parent.resolve()
        parent.unlink()
        parent.mkdir()
        for entry in source.iterdir():
            (parent/entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    if not parent.is_dir():
        raise RuntimeError('Missing private Geometry asset overlay')
    target = parent/'t05_hammer_rack/00000'
    target.mkdir(parents=True, exist_ok=True)
    design = ROOT/'assets/variants/hammer_head_u_cradle'
    shutil.copyfile(design/'rack.usda', target/'object.usd')
    parts = json.loads((design/'validation.json').read_text())['rack_parts']
    low = np.min([np.array(p['center'])-np.array(p['size'])/2 for p in parts], axis=0)
    high = np.max([np.array(p['center'])+np.array(p['size'])/2 for p in parts], axis=0)
    bounds = dict(vertices=list(map(list, product(*zip(low, high)))), extents=(high-low).tolist())
    metadata = dict(geometry=dict(aligned_bbox=bounds, oriented_bbox=bounds,
        bbox=[low.tolist(),high.tolist()], center=((low+high)/2).tolist(), radius=float(np.linalg.norm(high-low)/2)),
        physics={}, active={}, passive={}, visual={})
    (target/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
