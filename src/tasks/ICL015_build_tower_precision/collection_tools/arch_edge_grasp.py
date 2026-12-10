"""Reserve the opposite longitudinal end for an arch handoff."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def edge_offsets(object_rotation, arm_base_x, length):
    axis = np.asarray(object_rotation)[:, 0]
    projection = axis[0] if abs(axis[0]) > 1e-06 else axis[1]
    side = 1.0 if arm_base_x > 0 else -1.0
    sign = side * (1.0 if projection >= 0 else -1.0)
    maximum = max(0.0, float(length) / 2 - 0.009)
    return tuple(dict.fromkeys((sign * min(d, maximum) for d in (0.022, 0.018, 0.026))))
