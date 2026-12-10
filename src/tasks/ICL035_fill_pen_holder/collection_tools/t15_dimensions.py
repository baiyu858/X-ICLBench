"""Asset-local dimensions and the explicitly resized A-cup profile."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import numpy as np
CUP_HEIGHT_M = 0.11
CUP_SCALE = [1.0, 1.0, CUP_HEIGHT_M / 0.072]

def scaled_holder_geometry(spec, scale):
    result = copy.deepcopy(spec)
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (3,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid cup scale')
    for key in ('low_m', 'high_m'):
        result[key] = (np.asarray(spec[key]) * scale).tolist()
    for key in ('floor_z_m', 'rim_z_m'):
        if spec.get(key) is not None:
            result[key] = spec[key] * scale[2]
    for key in ('inner_ring_xy_m', 'outer_ring_xy_m', 'center_xy_m'):
        if key in spec:
            result[key] = (np.asarray(spec[key]) * scale[:2]).tolist()
    result['instance_scale'] = scale.tolist()
    result['geometry_frame'] = 'scaled object frame; apply rotation and translation only'
    return result
