"""Sampled table clearance for the complete physically held mallet geometry."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def collision_vertices(asset):
    """Read the enabled native collider vertices in the asset root frame."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(asset))
    if stage is None:
        raise RuntimeError('Cannot open mallet collision asset')
    cache = UsdGeom.XformCache()
    root_inverse = cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
    parts = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * root_inverse)
        parts.append(points @ matrix[:3, :3] + matrix[3, :3])
    if not parts:
        raise RuntimeError('Mallet has no enabled mesh collider vertices')
    vertices = np.concatenate(parts)
    if not np.isfinite(vertices).all():
        raise RuntimeError('Nonfinite mallet collision geometry')
    return vertices

def check_table_clearance(path, fk, relative, object_to_tool, vertices, table_z, phase, *, tolerance_m=0.001, maximum_joint_step=0.01):
    """Retain native path geometry; inspect its joint-linear segments with FK.

    The native planner excludes the grasped mallet as an obstacle but does not
    attach its geometry to the robot. Checking only the arm misses shaft/table
    impacts. Use collider vertices: an asset-wide box puts fictitious head-radius
    corners at the thin handle tip and rejects valid resting poses. This remains
    a sampled plane check, not a complete swept-mesh collision proof.
    """
    path = np.asarray(path, float)
    relative = np.asarray(relative, float)
    object_to_tool = np.asarray(object_to_tool, float)
    vertices = np.asarray(vertices, float)
    minimum = float('inf')
    samples = 0

    def inspect(q):
        nonlocal minimum, samples
        pose = np.asarray(fk(q), float)
        head = pose[:3, 3] + pose[:3, :3] @ relative
        rotation = pose[:3, :3] @ object_to_tool
        bottom = float((vertices @ rotation.T + head)[:, 2].min())
        minimum = min(minimum, bottom)
        samples += 1
        if not np.isfinite(bottom) or bottom < table_z - tolerance_m:
            raise RuntimeError(f'{phase}: held mallet intersects table; collider bottom={bottom:.6f}m, table={table_z:.6f}m')
    inspect(path[0])
    for (start, end) in zip(path[:-1], path[1:]):
        intervals = max(1, int(np.ceil(np.max(np.abs(end - start)) / maximum_joint_step)))
        for fraction in np.linspace(0.0, 1.0, intervals + 1)[1:]:
            inspect(start + fraction * (end - start))
    return dict(phase=phase, minimum_bottom_m=minimum, table_height_m=float(table_z), samples=samples, maximum_joint_step_rad=maximum_joint_step, penetration_tolerance_m=tolerance_m, passed=True)
