"""Check explicit fresh-layout poses without changing assets or scene physics."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
from pathlib import Path
import numpy as np
PACKAGE = Path(__file__).resolve().parents[2]

def without_poses(layout):
    value = copy.deepcopy(layout)
    for group in value['Rigid'].values():
        for item in group:
            item.pop('default_pos', None)
            item.pop('default_ori', None)
    return value

def validate_layout(path):
    scene = _public_loads(Path(path).read_text())
    normalized = without_poses(scene)
    from core.common.asset_paths import asset_root
    templates = (asset_root(_public_path('${ROBODOJO_ROOT}')) / 'Eval_Layout/RoboDojo/arx_x5').glob('*/plug_in_charger_*.json')
    if not any((without_poses(_public_loads(template.read_text())) == normalized for template in templates)):
        raise ValueError('Only object initial position/orientation may differ from official layouts')
    objects = [item for group in scene['Rigid'].values() for item in group]
    if sorted((item['label'] for item in objects)) != ['charger', 'socket']:
        raise ValueError('Exactly the official charger and socket are required')
    for item in objects:
        (position, quaternion) = (np.asarray(item['default_pos']), np.asarray(item['default_ori']))
        if position.shape != (3,) or quaternion.shape != (4,) or (not np.isfinite(position).all()) or (not np.isfinite(quaternion).all()) or (not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-05)) or (abs(position[0]) > 0.45) or (not -0.3 <= position[1] <= 0.1) or (not 0.75 <= position[2] <= 0.82):
            raise ValueError('Object pose is not finite, normalized, or inside the task table workspace')
    if np.linalg.norm(np.asarray(objects[0]['default_pos'])[:2] - objects[1]['default_pos'][:2]) < 0.1:
        raise ValueError('Initial object centers must be separated by at least 10 cm')
    return scene
