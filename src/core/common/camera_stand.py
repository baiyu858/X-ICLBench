"""Preserve the official fixed main-camera stand in saved reset layouts."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy

def ensure_camera_stand(layout):
    result = copy.deepcopy(layout)
    if result.get('Geometry', {}).get('camera_stand'):
        return result
    table = result['Table']
    tabletop_z = float(table['default_pos'][2] + table['scale'][2] / 2)
    result.setdefault('Geometry', {})['camera_stand'] = [{'category': 'camera_stand', 'category_idx': 0, 'label': 'camera_stand', 'default_pos': [0.0, -0.47, tabletop_z], 'default_ori': [0.707, -0.707, 0.0, 0.0], 'scale': [1.0, 1.0, 1.0], 'physics': {'type': 'geometry'}, 'relative_plane': 'Ground'}]
    return result
