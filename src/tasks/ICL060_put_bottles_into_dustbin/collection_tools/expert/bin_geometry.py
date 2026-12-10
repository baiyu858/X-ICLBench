"""Containment of measured bottle centers in the tabletop bin's local opening."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def bin_contains_centers(positions, center, rotation, low, high, *, xy_limit=0.085):
    """Preserve the existing height/clearance thresholds, rotating XY into bin axes."""
    positions = np.asarray(positions, float)
    if positions.ndim != 2 or positions.shape[1] != 3 or (not len(positions)):
        return False
    local = (positions - np.asarray(center)) @ np.asarray(rotation)
    return bool(np.isfinite(local).all() and np.all(np.abs(local[:, :2]) < np.asarray(xy_limit)) and np.all((positions[:, 2] > low[2] + 0.035) & (positions[:, 2] < high[2] + 0.015)))
