"""Conservative native X5 collider covers, independent of rendered link bounds."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
import hashlib
import itertools
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from core.common.curobo_planning import quaternion
from core.common.native_x5 import robot_root
from diagnose_handoff import link_transforms
REFINED = ('link6', 'link7', 'link8', 'camera_base', 'camera')

def oriented_box_separation(center_a, rotation_a, dimensions_a, center_b, rotation_b, dimensions_b):
    """Largest separating-axis gap; positive guarantees disjoint enclosing boxes.

 Use all 15 OBB separating axes, including edge cross products. The gap is
 a conservative lower bound on distance, so a positive clearance requirement
 also protects the objects enclosed by the boxes.
 """
    ra = np.asarray(rotation_a)
    rb = np.asarray(rotation_b)
    delta = np.asarray(center_b) - center_a
    axes = list(ra.T) + list(rb.T) + [np.cross(a, b) for a in ra.T for b in rb.T]
    gaps = []
    for axis in axes:
        length = np.linalg.norm(axis)
        if length < 1e-09:
            continue
        axis = axis / length
        gaps.append(abs(axis @ delta) - np.abs(axis @ ra) @ (np.asarray(dimensions_a) / 2) - np.abs(axis @ rb) @ (np.asarray(dimensions_b) / 2))
    return float(max(gaps))

def clip_polygon(poly, axis, bound, sign):
    out = []
    for (a, b) in zip(poly, np.roll(poly, -1, axis=0)):
        da = sign * (a[axis] - bound)
        db = sign * (b[axis] - bound)
        if da <= 1e-12:
            out.append(a)
        if da < 0 < db or db < 0 < da:
            out.append(a + (b - a) * da / (da - db))
    return np.asarray(out)

def convex_cover(vertices, divisions=(8, 8), padding=0.0005):
    """Cover the complete collider convex hull with clipped-cell bounding boxes."""
    vertices = np.unique(np.asarray(vertices), axis=0)
    hull = ConvexHull(vertices)
    faces = vertices[hull.simplices]
    face_low = faces[:, :, :2].min(1)
    face_high = faces[:, :, :2].max(1)
    (lo, hi) = (vertices.min(0), vertices.max(0))
    boxes = []
    for (xi, yi) in itertools.product(range(divisions[0]), range(divisions[1])):
        lows = lo[:2] + (hi - lo)[:2] * np.array([xi, yi]) / divisions
        highs = lo[:2] + (hi - lo)[:2] * (np.array([xi, yi]) + 1) / divisions
        points = []
        active = ((face_high >= lows - 1e-12) & (face_low <= highs + 1e-12)).all(1)
        for face in faces[active]:
            poly = face
            for (axis, bound, sign) in [(0, lows[0], -1), (0, highs[0], 1), (1, lows[1], -1), (1, highs[1], 1)]:
                poly = clip_polygon(poly, axis, bound, sign)
                if len(poly) == 0:
                    break
            if len(poly):
                points.extend(poly)
        if not points:
            continue
        points = np.asarray(points)
        low = points.min(0) - padding
        high = points.max(0) + padding
        boxes.append(((low + high) / 2, high - low))
    return boxes

def native_points(stage, root, label):
    from pxr import Usd, UsdGeom, UsdPhysics
    link = stage.GetPrimAtPath(root + '/' + label)
    cache = UsdGeom.XformCache()
    inverse = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(link)).T)
    groups = []
    for p in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
            continue
        points = []
        for child in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
            if not child.IsA(UsdGeom.Mesh):
                continue
            vertices = np.array(UsdGeom.Mesh(child).GetPointsAttr().Get(), float)
            t = inverse @ np.array(cache.GetLocalToWorldTransform(child)).T
            points.extend(vertices @ t[:3, :3].T + t[:3, 3])
        if not points:
            raise RuntimeError('No mesh for native collider ' + str(p.GetPath()))
        groups.append(np.asarray(points))
    if not groups:
        raise RuntimeError('No native colliders for ' + str(link.GetPath()))
    return groups

def convex_intersection_radius(planes_a, planes_b):
    """Inscribed intersection radius of two convex colliders; zero if disjoint."""
    from scipy.optimize import linprog, OptimizeWarning
    import warnings
    planes = np.concatenate([planes_a, planes_b])
    for (method, extra) in [('highs', {}), ('highs-ds', {'presolve': False}), ('highs-ipm', {'presolve': False})]:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options detected', category=OptimizeWarning)
            result = linprog([0.0, 0.0, 0.0, -1.0], A_ub=np.c_[planes[:, :3], np.ones(len(planes))], b_ub=-planes[:, 3], bounds=[(None, None)] * 3 + [(0.0, None)], method=method, options={'threads': 1, **extra})
        if result.status == 2:
            return 0.0
        if result.success and np.isfinite(result.x).all():
            return max(0.0, float(result.x[3]))
    raise RuntimeError('Native self-collision feasibility check failed: ' + result.message)

class NativeSelfCollision:
    """Check known X5 sphere-model gaps against native convex collision meshes."""
    pairs = (('link2', 'link6'), ('link2', 'link7'), ('link2', 'link8'), ('link2', 'camera_base'), ('link2', 'camera'), ('link4', 'link6'))

    def __init__(self, episode, urdf):
        self.env = episode
        self.urdf = urdf
        self.joints = tuple(ET.parse(urdf).getroot().findall('joint'))
        self.local = {}
        self.cache = set()
        labels = sorted({label for pair in self.pairs for label in pair})
        for (index, arm) in enumerate(episode.arms):
            root = robot_root(arm.robot.key, episode.stage)
            self.local[index] = {}
            for label in labels:
                groups = []
                for points in native_points(episode.stage, root, label):
                    hull = ConvexHull(np.unique(np.round(points, 9), axis=0))
                    vertices = hull.points[hull.vertices]
                    groups.append((vertices, np.unique(np.round(hull.equations, 10), axis=0)))
                self.local[index][label] = groups
        episode.result['native_self_collision_check'] = {'pairs': [list(p) for p in self.pairs], 'source': 'actual USD collision-mesh convex hulls, including instance proxies', 'scope': 'additional checks for measured X5 sphere-model gaps; native planner self collision remains enabled', 'convex_decomposition_note': 'link3 uses native convexDecomposition; its whole convex hull is not used as a collision body because it fills intentional cavities'}

    def check(self, index, path, grip, phase):
        qpath = np.asarray(path, float)
        finger = np.broadcast_to(np.asarray(grip, float), (2,))
        key = (index, hashlib.sha256(qpath.tobytes() + finger.tobytes()).hexdigest())
        if key in self.cache:
            return
        base = self.env.arms[index].kine.base
        for (number, q) in enumerate(qpath):
            transforms = link_transforms(self.urdf, base, np.r_[q, finger], joints=self.joints)
            world = {}
            for (label, groups) in self.local[index].items():
                t = transforms[label]
                out = []
                for (vertices, planes) in groups:
                    points = vertices @ t[:3, :3].T + t[:3, 3]
                    normals = planes[:, :3] @ t[:3, :3].T
                    out.append((points.min(0), points.max(0), np.c_[normals, planes[:, 3] - normals @ t[:3, 3]]))
                world[label] = out
            for (left, right) in self.pairs:
                for (low, high, planes) in world[left]:
                    for (other_low, other_high, other_planes) in world[right]:
                        if (high < other_low).any() or (other_high < low).any():
                            continue
                        radius = convex_intersection_radius(planes, other_planes)
                        if radius > 5e-06:
                            raise RuntimeError(f'{phase}: native self collision {left}/{right} at waypoint {number}, intersection radius {radius:.6f}m')
        self.cache.add(key)

class NativeColliderCovers:

    def __init__(self, episode):
        self.env = episode
        self.stage = episode.stage
        self.urdf = episode.arms[0].kine.urdf if hasattr(episode.arms[0].kine, 'urdf') else None
        from core.common.asset_paths import asset_root
        self.urdf = asset_root(episode.repo) / 'Robots/x5/X5A.urdf'
        self.local = {}
        self.fallback = {}
        self.virtual = {}
        report = {}
        cache = {}
        from pxr import Usd, UsdGeom
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        for (index, arm) in enumerate(episode.arms):
            root = robot_root(arm.robot.key, self.stage)
            self.local[index] = {}
            self.fallback[index] = {}
            report[str(index)] = {}
            for label in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8', 'camera_base', 'camera'):
                prim = self.stage.GetPrimAtPath(root + '/' + label)
                b = bbox.ComputeUntransformedBound(prim).ComputeAlignedRange()
                self.fallback[index][label] = (np.array(b.GetMin()), np.array(b.GetMax()))
                if label not in REFINED:
                    continue
                groups = native_points(self.stage, root, label)
                boxes = []
                hashes = []
                for points in groups:
                    points = np.unique(np.round(points, 9), axis=0)
                    digest = hashlib.sha256(points.tobytes()).hexdigest()
                    hashes.append(digest)
                    if digest not in cache:
                        cache[digest] = convex_cover(points)
                    boxes.extend(cache[digest])
                self.local[index][label] = boxes
                report[str(index)][label] = {'collider_vertex_hashes': hashes, 'cover_box_count': len(boxes), 'source': 'native USD collision meshes, including instance proxies', 'method': 'convex hull clipped into 8x8 local XY cells, bounding every cell', 'padding_m': 0.0005}
        episode.result['native_collider_cover'] = report

    @contextmanager
    def configuration(self, index, joints, grip=None):
        old = self.virtual.get(index)
        q = np.asarray(joints)
        if len(q) == 6:
            current = self.env.arms[index].robot.get_joint_positions()
            q = np.r_[q, current[self.env.arms[index].grip] if grip is None else np.broadcast_to(grip, (2,))]
        self.virtual[index] = q
        try:
            yield
        finally:
            if old is None:
                self.virtual.pop(index, None)
            else:
                self.virtual[index] = old

    def transforms(self, index):
        arm = self.env.arms[index]
        q = self.virtual.get(index)
        if q is None:
            positions = arm.robot.get_joint_positions()
            q = np.r_[positions[arm.arm], positions[arm.grip]]
        return link_transforms(self.urdf, arm.kine.base, q)

    def apply(self, model, index):
        other = 1 - index
        trans = self.transforms(other)
        base = self.env.arms[index].kine.base
        metadata = self.env.result['native_collision_proxies'][str(index)]
        out = []
        for (key, item) in list(metadata.items()):
            if not item['object'].startswith('other_arm/'):
                continue
            label = item['object'].split('/')[-1]
            T = trans[label]
            if label not in REFINED:
                if other in self.virtual:
                    (low, high) = self.fallback[other][label]
                    corners = np.array(list(itertools.product(*zip(low, high))))
                    corners = corners @ T[:3, :3].T + T[:3, 3]
                    (low, high) = (corners.min(0), corners.max(0))
                    center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
                    model['cuboid'][key] = {'dims': (high - low).tolist(), 'pose': center.tolist() + quaternion(base[:3, :3].T)}
                else:
                    (low, high) = (np.array(item['world_low_m']), np.array(item['world_high_m']))
                out.append((item['object'], (low + high) / 2, np.eye(3), high - low))
                continue
            del model['cuboid'][key]
            for (number, (center, dims)) in enumerate(self.local[other][label]):
                world_center = T[:3, :3] @ center + T[:3, 3]
                position = base[:3, :3].T @ (world_center - base[:3, 3])
                rotation = base[:3, :3].T @ T[:3, :3]
                model['cuboid'][f'collider_{label}_{number}'] = {'dims': dims.tolist(), 'pose': position.tolist() + quaternion(rotation)}
                out.append((f'other_arm/{label}/{number}', world_center, T[:3, :3], dims))
            item['replaced_by_native_collider_cover'] = True
            item['excluded_from_planner'] = True
        return out
from core.common.x5_grasp_geometry import X5GripperGeometry

class NativeFingerGeometry(X5GripperGeometry):
    """The native fingers use solid convex hulls, including containment contacts."""

    def __init__(self, source):
        self.parts = {}
        self.hulls = {}
        for (name, (triangles, axis)) in source.parts.items():
            vertices = np.unique(triangles.reshape(-1, 3), axis=0)
            hull = ConvexHull(vertices)
            self.parts[name] = (vertices[hull.simplices], axis.copy())
            self.hulls[name] = hull.equations

    def check_path(self, path, fk, grip, boxes, *, table_z=0.765, minimum_steps=120):
        from core.common.curobo_planning import resample_path
        from tower_diagnostics import collision_error
        path = np.asarray(path)
        steps = max(minimum_steps, int(np.ceil(np.abs(np.diff(path, axis=0)).max(initial=0) / 0.02)) * (len(path) - 1))
        for (sample_index, q) in enumerate(resample_path(path, steps)):
            pose = fk(q)
            try:
                self.check_pose(pose[:3, 3], pose[:3, :3], grip, boxes, table_z=table_z)
            except RuntimeError as exc:
                raise collision_error(str(exc) + f' at waypoint {sample_index}', waypoint_index=sample_index, waypoint_space='resampled_checked_path', joints_rad=np.asarray(q).tolist(), tool_position_m=pose[:3, 3].tolist()) from exc

    def check_pose(self, position, rotation, grip, boxes, *, table_z=0.765, clearance_m=0.001):
        super().check_pose(position, rotation, grip, boxes, table_z=table_z, clearance_m=clearance_m)
        for ((name, (_, axis)), value) in zip(self.parts.items(), np.broadcast_to(np.asarray(grip, float), (2,))):
            equations = self.hulls[name]
            for (label, center, _, _) in boxes:
                local = (np.asarray(center) - position) @ rotation - axis * value
                if (equations[:, :3] @ local + equations[:, 3] <= 0.0).all():
                    raise RuntimeError(f'finger collision: {name} contains {label}')
