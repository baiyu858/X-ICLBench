"""Conservative visible geometry in the authored rigid actor frame.

USD may retain authored transforms while PhysX actors move. Derive geometry
from USD relative to USD, then apply only measured PhysX poses at runtime.
Root scale is retained in geometry; root rigid translation/rotation is removed.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from itertools import product
import numpy as np

def authored_body_points(root, cache, transforms):
    from pxr import Usd, UsdGeom
    matrix = np.asarray(transforms.GetLocalToWorldTransform(root).RemoveScaleShear())
    rotation = matrix[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-06):
        raise ValueError('Authored actor rigid transform is not orthonormal')
    pieces = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim) or 'collision' in str(prim.GetPath()).lower():
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == 'invisible' or image.ComputePurpose() not in ('default', 'render'):
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        corners = np.asarray(list(product(*zip(box.GetMin(), box.GetMax()))))
        pieces.append((corners - matrix[3, :3]) @ rotation.T)
    if not pieces:
        return (None, {'authored_position_m': matrix[3, :3].tolist()})
    points = np.concatenate(pieces)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite actor visible geometry')
    return (points, {'authored_position_m': matrix[3, :3].tolist(), 'body_local_low_m': points.min(0).tolist(), 'body_local_high_m': points.max(0).tolist(), 'geometry_frame': 'USD_world_bounds_inverse_authored_USD_rigid_frame_with_scale_retained'})
