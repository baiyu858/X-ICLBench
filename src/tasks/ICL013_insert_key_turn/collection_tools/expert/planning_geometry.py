"""T13 planning frames, physical table checks and predicted obstacle poses."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.asset_paths import robot_asset_paths
from core.common.curobo_planning import quaternion
from .geometry import quaternion_matrix_wxyz

def transform(position, rotation):
    t = np.eye(4)
    t[:3, 3] = position
    t[:3, :3] = rotation
    return t

def box_vertices(low, high):
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])

def object_collision_points(env, label='slot', *, separate=False):
    """Support hull of actual compound colliders in the measured body frame.

    A single assembly AABB invents corners at the rim's negative Y and the
    body's full X extent, causing false table penetration on tilted locks.
    Convex-hull reduction preserves every directional support minimum.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull
    predicted_open = getattr(getattr(env, 'curobo_backend', None), 'predicted_shackle_open_m', None)
    key = (getattr(env, 'step_count', 0), predicted_open)
    cache = getattr(env, '_collision_support_cache', {})
    cache_key = (label, 'components') if separate else label
    cached = cache.get(cache_key)
    if cached is not None and cached[0] == key:
        return cached[1]
    (origin, quat) = env.object_pose(label)
    rotation = quaternion_matrix_wxyz(quat)
    clouds = []
    parts = ('slot', 'lock_core', 'shackle') if label == 'slot' else (label,)
    for part in parts:
        root = env.stage.GetPrimAtPath(env.native_objects[part].prim_path)
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            if prim.IsA(UsdGeom.Mesh):
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
            elif prim.IsA(UsdGeom.Cube):
                half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
                points = box_vertices([-half] * 3, [half] * 3)
            elif prim.IsA(UsdGeom.Cylinder):
                cylinder = UsdGeom.Cylinder(prim)
                axis = 'XYZ'.index(str(cylinder.GetAxisAttr().Get()))
                other = [i for i in range(3) if i != axis]
                angle = np.arange(32) * 2 * np.pi / 32
                radius = float(cylinder.GetRadiusAttr().Get()) / np.cos(np.pi / 32)
                points = np.zeros((64, 3))
                points[:, axis] = np.repeat([-float(cylinder.GetHeightAttr().Get()) / 2, float(cylinder.GetHeightAttr().Get()) / 2], 32)
                points[:, other[0]] = np.tile(radius * np.cos(angle), 2)
                points[:, other[1]] = np.tile(radius * np.sin(angle), 2)
            else:
                raise RuntimeError(f'Unsupported {label} collider {prim.GetTypeName()} at {prim.GetPath()}')
            matrix = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            world = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
            local = (world - origin) @ rotation
            if part == 'shackle' and predicted_open is not None:
                (shackle_position, _) = env.object_pose('shackle')
                attained = float((rotation.T @ (shackle_position - origin))[1])
                local[:, 1] += predicted_open - attained
            clouds.append(local)
    if not clouds:
        raise RuntimeError(f'No enabled {label} collision geometry')
    points = clouds if separate else np.concatenate(clouds)
    if not separate:
        points = points[ConvexHull(points).vertices]
    cache[cache_key] = (key, points)
    env._collision_support_cache = cache
    return points

def slot_collision_points(env):
    return object_collision_points(env, 'slot')

def move_bounds(low, high, delta):
    points = box_vertices(low, high) @ delta[:3, :3].T + delta[:3, 3]
    return (points.min(0), points.max(0))

def table_boxes(layout, configs):
    """Real tabletop, with local seats for the fixed native base spheres.

    The native base sphere protrudes ~7 mm below its actual mounting plane.
    Only the two fixed 110 mm square mount seats allow that contact; moving
    link meshes are checked separately against the full, uncut real table.
    """
    table = layout['Table']
    r = quaternion_matrix_wxyz(table['default_ori'])
    p = np.array(table['default_pos'])
    (width, length, thickness) = table['scale']
    holes = []
    for cfg in configs:
        xy = (np.asarray(cfg['default_root_pos']) - p) @ r
        holes.append((xy[0] - 0.055, xy[0] + 0.055, xy[1] - 0.055, xy[1] + 0.055))
    ys = sorted(set([-length / 2, length / 2] + [float(np.clip(h[k], -length / 2, length / 2)) for h in holes for k in (2, 3)]))
    boxes = {}
    for (y0, y1) in zip(ys[:-1], ys[1:]):
        if y1 - y0 < 1e-08:
            continue
        active = [h for h in holes if h[2] < (y0 + y1) / 2 < h[3]]
        xs = sorted(set([-width / 2, width / 2] + [float(np.clip(h[k], -width / 2, width / 2)) for h in active for k in (0, 1)]))
        for (x0, x1) in zip(xs[:-1], xs[1:]):
            if x1 - x0 < 1e-08:
                continue
            seat = any((h[0] < (x0 + x1) / 2 < h[1] for h in active))
            center = p + r @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, -0.012 if seat else 0.0])
            boxes[f't13_table_{len(boxes)}'] = dict(dims=[x1 - x0, y1 - y0, thickness], pose=center.tolist() + quaternion(r), mount_seat=seat)
    return boxes

def table_in_base(layout, configs, base):
    result = {}
    for (name, box) in table_boxes(layout, configs).items():
        r = quaternion_matrix_wxyz(box['pose'][3:])
        center = base[:3, :3].T @ (np.array(box['pose'][:3]) - base[:3, 3])
        result[name] = dict(dims=box['dims'], pose=center.tolist() + quaternion(base[:3, :3].T @ r))
    return result

class LinkFrames:

    def __init__(self, repo, base):
        self.base = np.asarray(base)
        self.joints = []
        root = ET.parse(robot_asset_paths(repo)['urdf']).getroot()
        for joint in root.findall('joint'):
            o = joint.find('origin')
            t = transform(np.fromstring(o.attrib['xyz'], sep=' '), Rotation.from_euler('xyz', np.fromstring(o.attrib.get('rpy', '0 0 0'), sep=' ')).as_matrix())
            a = joint.find('axis')
            self.joints.append((joint.attrib['name'], joint.attrib['type'], joint.find('parent').attrib['link'], joint.find('child').attrib['link'], t, np.fromstring(a.attrib['xyz'], sep=' ') if a is not None else np.zeros(3)))

    def __call__(self, q):
        q = np.asarray(q)
        poses = {'base_link': self.base.copy()}
        pending = list(self.joints)
        values = {f'joint{i + 1}': float(v) for (i, v) in enumerate(q)}
        while pending:
            next_pending = []
            for (name, kind, parent, child, origin, axis) in pending:
                if parent not in poses:
                    next_pending.append((name, kind, parent, child, origin, axis))
                    continue
                motion = np.eye(4)
                value = values.get(name, 0.0)
                if kind in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                elif kind == 'prismatic':
                    motion[:3, 3] = axis * value
                poses[child] = poses[parent] @ origin @ motion
            if len(next_pending) == len(pending):
                raise RuntimeError('Disconnected native X5 URDF tree')
            pending = next_pending
        return poses

    def batch(self, q):
        q = np.atleast_2d(q)
        n = len(q)
        poses = {'base_link': np.broadcast_to(self.base, (n, 4, 4)).copy()}
        pending = list(self.joints)
        values = {f'joint{i + 1}': q[:, i] for i in range(q.shape[1])}
        while pending:
            remaining = []
            for (name, kind, parent, child, origin, axis) in pending:
                if parent not in poses:
                    remaining.append((name, kind, parent, child, origin, axis))
                    continue
                motion = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
                value = values.get(name, np.zeros(n))
                if kind in ('revolute', 'continuous'):
                    motion[:, :3, :3] = Rotation.from_rotvec(value[:, None] * axis).as_matrix()
                elif kind == 'prismatic':
                    motion[:, :3, 3] = value[:, None] * axis
                poses[child] = poses[parent] @ origin @ motion
            if len(remaining) == len(pending):
                raise RuntimeError('Disconnected X5 URDF')
            pending = remaining
        return poses

@lru_cache(maxsize=2)
def collision_meshes(repo):
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull
    stage = Usd.Stage.Open(str(robot_asset_paths(repo)['usd']))
    result = {}
    for link in ('base_link', *[f'link{i}' for i in range(1, 9)], 'camera_base', 'camera'):
        root = stage.GetPrimAtPath('/X5A/' + link)
        inv = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        points = []
        for prim in Usd.PrimRange(root):
            if '/collisions/' not in str(prim.GetPath()) or not prim.IsA(UsdGeom.Mesh):
                continue
            v = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            m = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv)
            points.extend((np.c_[v, np.ones(len(v))] @ m)[:, :3])
        if points:
            v = np.array(points)
            result[link] = v[ConvexHull(v).vertices]
    return result

def transform_planes(equations, frame):
    normals = equations[:, :3] @ frame[:3, :3].T
    return np.c_[normals, equations[:, 3] - normals @ frame[:3, 3]]

def convex_penetration(first, second, first_planes=None, second_planes=None):
    """Common interior radius of convex colliders; negative means separated."""
    from scipy.spatial import ConvexHull
    from scipy.optimize import linprog
    (first, second) = (np.asarray(first), np.asarray(second))
    if np.any(first.max(0) < second.min(0)) or np.any(second.max(0) < first.min(0)):
        return float('-inf')
    if first_planes is None:
        first_planes = ConvexHull(first).equations
    if second_planes is None:
        second_planes = ConvexHull(second).equations
    for (planes, points) in ((first_planes, second), (second_planes, first)):
        sample = planes[::max(1, len(planes) // 32)]
        if np.any((sample[:, :3] @ points.T + sample[:, 3, None]).min(1) > 0):
            return float('-inf')
    equations = np.vstack((first_planes, second_planes))
    result = linprog([0.0, 0.0, 0.0, -1.0], A_ub=np.c_[equations[:, :3], np.ones(len(equations))], b_ub=-equations[:, 3], bounds=[(None, None)] * 4, method='highs')
    if not result.success:
        raise RuntimeError('Convex collision feasibility check failed')
    return float(result.x[3])

def self_collision_pairs(repo, links):
    """Use the native planner's pair masks; add fingers outside their parent."""
    import yaml
    from core.common.asset_paths import curobo_config_path
    ignore = yaml.safe_load(curobo_config_path(repo).read_text())['robot_cfg']['kinematics']['self_collision_ignore']
    excluded = {frozenset((a, b)) for (a, others) in ignore.items() for b in others}
    excluded.update((frozenset(pair) for pair in (('link6', 'link7'), ('link6', 'link8'), ('link7', 'link8'))))
    return [(a, b) for (i, a) in enumerate(links) for b in list(links)[i + 1:] if frozenset((a, b)) not in excluded]

def mesh_table_clearance(points, layout):
    table = layout['Table']
    r = quaternion_matrix_wxyz(table['default_ori'])
    local = (points - table['default_pos']) @ r
    half = np.array(table['scale']) / 2
    (lo, hi) = (local.min(0), local.max(0))
    if np.any(hi[:2] < -half[:2]) or np.any(lo[:2] > half[:2]):
        return float('inf')
    return float(lo[2] - half[2])
