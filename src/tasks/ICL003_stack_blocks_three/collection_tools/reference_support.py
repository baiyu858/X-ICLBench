"""World Z extrema from actual visible geometry, never rotated bbox corners."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def visible_world_z(stage, root_path):
    from pxr import Usd, UsdGeom
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        raise ValueError('Missing reference root ' + str(root_path))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    lows = []
    highs = []
    types = {}
    vertices = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == 'invisible' or str(image.ComputePurpose()) not in ('default', 'render'):
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        z = matrix[:3, 2]
        center = matrix[3, 2]
        kind = prim.GetTypeName()
        types[kind] = types.get(kind, 0) + 1
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            if points.size == 0:
                raise ValueError('Empty visible mesh ' + str(prim.GetPath()))
            heights = points @ z + center
            if not np.isfinite(heights).all():
                raise ValueError('Nonfinite visible mesh ' + str(prim.GetPath()))
            (low, high) = (float(heights.min()), float(heights.max()))
            vertices += len(points)
        elif prim.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) * 0.5 * np.abs(z).sum()
            (low, high) = (center - half, center + half)
        elif prim.IsA(UsdGeom.Sphere):
            half = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()) * np.linalg.norm(z)
            (low, high) = (center - half, center + half)
        elif prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule) or prim.IsA(UsdGeom.Cone):
            shape = UsdGeom.Cylinder(prim) if prim.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(prim) if prim.IsA(UsdGeom.Capsule) else UsdGeom.Cone(prim)
            axis = {'X': 0, 'Y': 1, 'Z': 2}[str(shape.GetAxisAttr().Get())]
            height = float(shape.GetHeightAttr().Get())
            radius = float(shape.GetRadiusAttr().Get())
            radial = np.linalg.norm(np.delete(z, axis))
            if prim.IsA(UsdGeom.Cone):
                tip = center + height * 0.5 * z[axis]
                base = center - height * 0.5 * z[axis]
                low = min(tip, base - radius * radial)
                high = max(tip, base + radius * radial)
            else:
                half = height * 0.5 * abs(z[axis]) + radius * (np.linalg.norm(z) if prim.IsA(UsdGeom.Capsule) else radial)
                (low, high) = (center - half, center + half)
        else:
            raise ValueError('Unsupported visible reference geometry ' + kind + ' at ' + str(prim.GetPath()))
        lows.append(float(low))
        highs.append(float(high))
    if not lows:
        raise ValueError('No visible geometry at ' + str(root_path))
    return dict(minimum_z_m=min(lows), maximum_z_m=max(highs), geometry_types=types, mesh_vertices_checked=vertices, measurement='actual_mesh_vertices_and_analytic_primitive_support_v1')
