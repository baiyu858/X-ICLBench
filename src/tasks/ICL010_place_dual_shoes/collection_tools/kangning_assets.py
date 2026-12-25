"""Stage the verified Franka demonstration assets for the native X5 loader."""

import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import shutil


SHOE_STARTS = {"shoe_b": (-0.340, -0.075, -78), "shoe_a": (0.375, -0.105, 38)}
BOX_START = (0.060, -0.250, 90)
PLACEMENT = {"half_width_m": 0.135, "half_length_m": 0.150, "floor_m": 0.008, "slot_offset_m": 0.066}
GRASP_POINT_M = (0.0, 0.0, 0.0082)
HARD_REGIONS = ((-.098, -.393, .218, -.107), (-.438, -.224, -.235, .080),
                (.222, -.246, .495, .047))


def hard_placements(base):
    changes = {"key": (.266, -.306), "tape_roll": (-.217, -.285), "green_pepper": (-.146, .039),
               "ceramic_cup": (-.341, .156), "plate_blue": (.372, .155)}
    return tuple((zone, name, *changes.get(name, (x, y)), yaw)
                 for zone, name, x, y, yaw in base if name not in ("pumpkin", "earbud_case", "camera"))


def stage_assets(repo, output):
    from core.common.asset_paths import asset_root

    original = asset_root(repo)
    overlay = output / 'kangning_assets'
    for relative, replaced in (('', 'Object'), ('Object', 'RoboDojo'),
                               ('Object/RoboDojo', 'Rigid'), ('Object/RoboDojo/Rigid', 'shoe')):
        dest = overlay / relative
        dest.mkdir(parents=True, exist_ok=True)
        for source in (original / relative).iterdir():
            if source.name != replaced:
                (dest / source.name).symlink_to(source)

    source = Path(os.environ['ICL010_KANGNING_SOURCE'])
    example = Path(os.environ['ICL010_KANGNING_EPISODE'])
    example_layout = json.loads((example / 'layout.json').read_text())
    hashes = {Path(p).name: sha for p, sha in example_layout['model_sha256'].items()}
    metadata = json.loads((source / 'pair_metadata.json').read_text())
    for index, side in enumerate(('right', 'left')):
        raw_file = source / f'{side}.usda'
        raw = raw_file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[raw_file.name]:
            raise ValueError(f'{raw_file} does not match the saved Franka demonstration')
        spec = next(asset for asset in metadata['assets'] if asset['side'] == side)
        size = spec['dimensions_m']
        model = overlay / 'Object/RoboDojo/Rigid/shoe' / f'{index:05d}'
        model.mkdir(parents=True)
        # The X5 controller expects toe -X and a centre-height root. Apply the
        # coordinate transform to both source meshes while preserving materials.
        transform = (f'\n        double3 xformOp:translate = (0, 0, {-size[2]/2})'
                     '\n        float xformOp:rotateZ = 180'
                     '\n        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]')
        text, mesh_count = re.subn(r'(    def Mesh "(?:Visual|Collision)" \([^)]*\)\s*\{)',
                                   lambda match: match[1] + transform, raw.decode())
        if mesh_count != 2:
            raise ValueError(f'{raw_file} does not contain the expected visible and collision meshes')
        (model / 'object.usd').write_text(text)
        (model / 'base_color.png').symlink_to(source / 'base_color.png')
        native = original / 'Object/RoboDojo/Rigid/shoe' / f'{index:05d}'
        meta = json.loads((native / 'metadata.json').read_text())
        bbox = meta['geometry']['aligned_bbox']
        bbox['vertices'] = list(product(*[(-value/2, value/2) for value in size]))
        bbox['extents'] = size
        meta['physics']['mass'] = spec['mass_kg']
        (model / 'metadata.json').write_text(json.dumps(meta, indent=2))
        if (native / 'description.json').is_file():
            shutil.copyfile(native / 'description.json', model / 'description.json')

    shoebox = json.loads((example / 'result.json').read_text())['shoebox']
    pieces = []
    for part in shoebox['geometry']:
        x, y, z = part['center_m']
        w, l, h = part['dims_m']
        pieces.append(((y - 0.02, -x, z - 0.765), (l, w, h)))
    os.environ['ROBODOJO_ASSET_ROOT'] = str(overlay)
    return pieces, {"source_assets": str(source), "source_episode": str(example),
                    "resolved_assets": str(source), "resolved_episode": str(example),
                    "shoe_sha256": hashes, "source_shoebox": shoebox}
