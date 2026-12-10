"""Extract rim grasps and real handle holes from the copied collision meshes."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'assets/t02_usd_bundle'

def rim_grasps(mesh, body_center, rim_z, radius):
    """Measure both sides of the wall along each candidate's closing direction."""
    from shapely.geometry import LineString
    result = []
    for depth in (0.03, 0.025, 0.02, 0.015, 0.01, 0.007, 0.0045):
        z = rim_z - depth
        section = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        if section is None:
            continue
        for angle in (np.pi, np.pi / 2, -np.pi / 2, 3 * np.pi / 4, -3 * np.pi / 4):
            radial = np.array([np.cos(angle), np.sin(angle)])
            origin = np.asarray(body_center)
            ray = LineString([origin, origin + radial * radius * 2.5])
            distances = []
            for loop in section.discrete:
                hit = LineString(np.asarray(loop)[:, :2]).intersection(ray)
                points = [hit] if hit.geom_type == 'Point' else list(getattr(hit, 'geoms', []))
                for point in points:
                    if point.geom_type == 'Point':
                        distance = float((np.asarray(point.coords[0]) - origin) @ radial)
                        if distance > 0.001:
                            distances.append(distance)
            unique = []
            for distance in sorted(distances):
                if not unique or distance - unique[-1] > 1e-06:
                    unique.append(distance)
            if len(unique) < 2:
                continue
            (inner, outer) = unique[:2]
            thickness = outer - inner
            if not 0.001 <= thickness <= 0.015:
                continue
            center = origin + radial * (inner + outer) / 2
            contact_joint = (thickness - 0.00080716) / 2
            if contact_joint <= 5e-05:
                continue
            result.append({'angle_rad': angle, 'depth_below_rim_m': depth, 'grasp_local_m': [*center, z], 'wall_thickness_m': thickness, 'contact_joint_position_m': contact_joint})
    if not result:
        raise RuntimeError('No measurable, physically pinchable rim wall')
    return result

def collision_mesh(path):
    from pxr import Usd, UsdGeom
    import trimesh
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    meshes = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or '/collision' not in str(prim.GetPath()):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), float)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        points = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
        (triangles, offset) = ([], 0)
        for count in mesh.GetFaceVertexCountsAttr().Get():
            polygon = indices[offset:offset + count]
            triangles.extend([[polygon[0], polygon[i], polygon[i + 1]] for i in range(1, count - 1)])
            offset += count
        meshes.append(trimesh.Trimesh(points, triangles, process=False))
    if not meshes:
        raise RuntimeError(f'No collision meshes: {path}')
    return trimesh.util.concatenate(meshes)

def build_catalog():
    from shapely.geometry import Polygon
    result = {'version': 3, 'method': 'collision_mesh_cross_section_and_official_functional_frames', 'mugs': {}}
    for index in range(10):
        directory = BUNDLE / 'assets/mug' / f'{index:05d}'
        mesh = collision_mesh(directory / 'object.usdz')
        meta = _public_loads((directory / 'metadata.json').read_text())
        handle = meta['active']['functional']['handle']['frame']
        holes = []
        for slice_y in (0.0, handle[0][1]):
            section = mesh.section(plane_origin=[0, slice_y, 0], plane_normal=[0, 1, 0])
            if section is None:
                continue
            polygons = [Polygon(np.asarray(loop)[:, [0, 2]]) for loop in section.discrete if len(loop) >= 4 and np.linalg.norm(loop[0] - loop[-1]) < 1e-05]
            polygons = [p for p in polygons if p.is_valid and p.area > 1e-07]
            holes = [p for p in polygons if any((q.area > p.area and q.buffer(1e-06).contains(p) for q in polygons))]
            if holes:
                break
        if not holes:
            raise RuntimeError(f'No enclosed physical handle hole for mug {index}')
        hole = max(holes, key=lambda p: p.centroid.x)
        (x0, z0, x1, z1) = hole.bounds
        from shapely.ops import polylabel
        center = polylabel(hole, tolerance=0.0001)
        hole_center = [center.x, slice_y, center.y]
        clearance = float(hole.boundary.distance(center))
        bounds = mesh.bounds
        radius = float((bounds[1, 1] - bounds[0, 1]) / 2)
        body_center = [float(bounds[0, 0] + radius), float((bounds[1, 1] + bounds[0, 1]) / 2)]
        result['mugs'][str(index)] = {'bounds_min_m': bounds[0].tolist(), 'bounds_max_m': bounds[1].tolist(), 'body_center_xy_m': body_center, 'body_radius_m': radius, 'rim_z_m': float(bounds[1, 2]), 'rim_grasps': rim_grasps(mesh, body_center, float(bounds[1, 2]), radius), 'handle_frames': handle, 'hole_center_local_m': hole_center, 'hole_section_bounds_xz_m': [x0, z0, x1, z1], 'hole_center_clearance_m': clearance, 'hole_polygon_xz_m': np.asarray(hole.exterior.coords).tolist()}
    directory = BUNDLE / 'assets/cup_holder/00000'
    mesh = collision_mesh(directory / 'object.usdz')
    meta = _public_loads((directory / 'metadata.json').read_text())
    frames = meta['passive']['functional']['handle_support_point']['frame']
    hooks = []
    for (index, frame) in enumerate(frames):
        p = np.asarray(frame[:3])
        axis = Rotation.from_quat(np.roll(frame[3:], -1)).as_matrix()[:, 0]
        delta = mesh.vertices - p
        along = delta @ axis
        radial = np.linalg.norm(delta - along[:, None] * axis, axis=1)
        selected = along[(radial < 0.012) & (along > -0.025)]
        if len(selected) == 0:
            raise RuntimeError(f'Cannot locate hook {index} collision surface')
        hooks.append({'index': index, 'frame': frame, 'tip_projection_m': float(selected.max()), 'peg_radius_m': 0.003})
    result['rack'] = {'bounds_min_m': mesh.bounds[0].tolist(), 'bounds_max_m': mesh.bounds[1].tolist(), 'hooks': hooks}
    return result
if __name__ == '__main__':
    path = BUNDLE / 'geometry_catalog.json'
    catalog = build_catalog()
    path.write_text(json.dumps(catalog, indent=2) + '\n')
    print(json.dumps({'path': str(path), 'mugs': len(catalog['mugs']), 'hooks': len(catalog['rack']['hooks'])}))
