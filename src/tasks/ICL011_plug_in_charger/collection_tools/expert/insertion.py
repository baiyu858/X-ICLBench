"""Entry-anchored axial insertion targets, independent of reference trajectories."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def axial_insertion_goal(entry, seated, axis):
    entry = np.asarray(entry, dtype=float)
    seated = np.asarray(seated, dtype=float)
    axis = np.asarray(axis, dtype=float)
    if any((value.shape != (3,) or not np.isfinite(value).all() for value in (entry, seated, axis))):
        raise ValueError('Insertion poses and axis must be finite 3-vectors')
    length = float(np.linalg.norm(axis))
    if length < 1e-12:
        raise ValueError('Insertion axis must be nonzero')
    axis = axis / length
    depth = max(0.0, float(np.dot(seated - entry, axis)))
    if depth > 0.025:
        raise ValueError('Insertion travel exceeds 25 mm')
    return entry + axis * depth
