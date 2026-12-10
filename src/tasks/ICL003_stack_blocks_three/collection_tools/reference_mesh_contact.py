"""Narrow phase for overlapping reference envelopes, using authored mesh surfaces."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def meshes(stage, root_path):
    from pxr import Usd, UsdGeom
    import trimesh
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    result = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == 'invisible' or str(image.ComputePurpose()) not in ('default', 'render'):
            continue
        if not prim.IsA(UsdGeom.Mesh):
            raise ValueError('Unsupported reference narrow-phase geometry: ' + str(prim.GetPath()))
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        points = points @ matrix[:3, :3] + matrix[3, :3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        holes = set(mesh.GetHoleIndicesAttr().Get() or [])
        faces = []
        offset = 0
        for (face, count) in enumerate(counts):
            polygon = indices[offset:offset + count]
            offset += count
            if face in holes:
                continue
            if count not in (3, 4):
                raise ValueError('Unsupported polygon size in ' + str(prim.GetPath()))
            faces.extend(((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, count - 1)))
        if not len(points) or not faces or (not np.isfinite(points).all()):
            raise ValueError('Invalid reference mesh ' + str(prim.GetPath()))
        result.append(trimesh.Trimesh(points, faces, process=True))
    if not result:
        raise ValueError('No reference meshes under ' + str(root_path))
    return result

def check_pair(left, right):
    """FCL triangle intersection plus closed-component containment checks."""
    import fcl
    objects = []
    for group in (left, right):
        parts = []
        for mesh in group:
            model = fcl.BVHModel()
            model.beginModel(len(mesh.vertices), len(mesh.faces))
            model.addSubModel(np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32))
            model.endModel()
            parts.append(fcl.CollisionObject(model))
        objects.append(parts)
    distance = float('inf')
    for (a, obj_a) in zip(left, objects[0]):
        for (b, obj_b) in zip(right, objects[1]):
            if fcl.collide(obj_a, obj_b, fcl.CollisionRequest(), fcl.CollisionResult()):
                return dict(passed=False, reason='triangle_surface_intersection', distance_m=0.0)
            distance = min(distance, float(fcl.distance(obj_a, obj_b, fcl.DistanceRequest(), fcl.DistanceResult())))
            for (shell, other) in ((a, b), (b, a)):
                for component in shell.split(only_watertight=True):
                    probes = np.array([part.vertices[0] for part in other.split(only_watertight=False)])
                    if len(probes) and component.contains(probes).any():
                        return dict(passed=False, reason='closed_mesh_containment', distance_m=0.0)
    return dict(passed=True, reason='mesh_surfaces_separated_no_closed_containment', distance_m=distance)
