"""Native X5 finger geometry checks for a high handle grip and unobstructed blade."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.asset_paths import robot_asset_paths
from .geometry import PADLOCK_HOLE_POSITION
from .mechanism import Thresholds
TCP = np.array([0.151, 0.0, -0.000244])
KEY_HANDLE_Z = 0.0045
LOCK_FACE_Z = 0.0375
KEY_GRIP_COMMAND = -0.01
LOCK_GRIP_COMMAND = -0.01
BLADE_MARGIN = 0.005

def grip_command(label):
    return KEY_GRIP_COMMAND if label == 'key' else LOCK_GRIP_COMMAND

def candidate_grasps(position, rotation, label):
    """Pinch axes are expressed in the object's frame, never in world-up."""
    (p, r) = (np.asarray(position), np.asarray(rotation))
    result = []
    if label == 'key':
        for sign in (-1, 1):
            (x, y) = (-r[:, 2], sign * r[:, 1])
            result.append((f'key_upper_handle_{sign}', p + r @ np.array([0.0, 0.0, KEY_HANDLE_Z]), np.column_stack((x, y, np.cross(x, y))), 0.01))
    else:
        for sign in (-1, 1):
            for offset in (-0.032, 0.032):
                (x, y) = (-sign * r[:, 2], r[:, 1])
                result.append((f'lock_upper_face_{sign}_{offset}', p + r @ np.array([offset, 0.0, LOCK_FACE_Z]), np.column_stack((x, y, np.cross(x, y))), 0.062))
            (x, y) = (sign * r[:, 0], r[:, 2])
            result.append((f'lock_side_{sign}', p + r @ np.array([0.0, 0.004, 0.022]), np.column_stack((x, y, np.cross(x, y))), 0.044))
    originals = list(result)
    if label == 'key':
        for tilt in (-30, 30, -15, 15, -45, 45):
            for (name, pinch, tool, width) in originals:
                result.append((f'{name}_tilt_{tilt}', pinch.copy(), tool @ Rotation.from_euler('y', tilt, degrees=True).as_matrix(), width))
    else:
        for (name, pinch, tool, width) in originals:
            if name.startswith('lock_side_'):
                for flipped in (False, True):
                    frame = tool @ np.diag([1.0, -1.0, -1.0]) if flipped else tool
                    for tilt in (0, -15, 15, -30, 30, -45, 45):
                        if not flipped and tilt == 0:
                            continue
                        result.append((f'lock_side_adaptive_{name}_{int(flipped)}_{tilt}', pinch.copy(), frame @ Rotation.from_euler('y', tilt, degrees=True).as_matrix(), width))
                continue
            if not name.startswith('lock_upper_face_1_'):
                continue
            for flipped in (False, True):
                frame = tool @ np.diag([1.0, -1.0, -1.0]) if flipped else tool
                for tilt in (0, -15, 15, -30, 30):
                    if not flipped and tilt == 0:
                        continue
                    result.append((f'lock_adaptive_{name}_{int(flipped)}_{tilt}', pinch.copy(), frame @ Rotation.from_euler('y', tilt, degrees=True).as_matrix(), width))
    if label == 'slot':
        preferred = []
        for sign in (-1, 1):
            (x, y) = (-sign * r[:, 2], r[:, 1])
            for (offset, z) in ((-0.024, 0.04), (0.024, 0.04), (-0.028, 0.0375), (0.028, 0.0375)):
                frame = np.column_stack((x, y, np.cross(x, y)))
                preferred.append((f'lock_balanced_{sign}_{offset}_{z}', p + r @ np.array([offset, 0.0, z]), frame, 0.062))
        result = preferred + result
        if r[2, 2] < -0.5:
            mirrored = []
            for (name, pinch, tool, width) in result:
                local = r.T @ (pinch - p)
                local[2] = 0.044 - local[2]
                mirrored.append((name + '_inverted_face', p + r @ local, tool @ np.diag([-1.0, 1.0, -1.0]), width))
            result = mirrored + result
    return result

def overlaps(low, high, other_low, other_high, margin=0.001):
    return bool(np.all(high >= np.asarray(other_low) - margin) and np.all(low <= np.asarray(other_high) + margin))

def intersects_box(points, other_low, other_high, margin=0.001):
    """Intersect the native convex finger and a forbidden hardware envelope."""
    if not overlaps(points.min(0), points.max(0), other_low, other_high, margin):
        return False
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    eq = ConvexHull(points).equations
    a = np.vstack((eq[:, :3], np.eye(3), -np.eye(3)))
    b = np.r_[-eq[:, 3] + margin, np.asarray(other_high) + margin, -np.asarray(other_low) + margin]
    return bool(linprog(np.zeros(3), A_ub=a, b_ub=b, bounds=[(None, None)] * 3, method='highs').success)

@lru_cache(maxsize=1)
def keyhole_rim_parts():
    """Match the 32 convex annular wedges authored in padlock.py exactly."""
    from scipy.spatial import ConvexHull
    parts = []
    for index in range(32):
        angles = np.array([index, index + 1]) * 2 * np.pi / 32
        points = np.array([[radius * np.cos(a), y, 0.022 + radius * np.sin(a)] for radius in (0.0176, 0.021) for a in angles for y in (-0.032, -0.03)])
        parts.append((points, ConvexHull(points).equations))
    return parts

def intersects_keyhole_rim(points, margin=0.0004):
    from scipy.spatial import ConvexHull
    from scipy.optimize import linprog
    (low, high) = (points.min(0), points.max(0))
    if not overlaps(low, high, [-0.021, -0.032, 0.001], [0.021, -0.03, 0.043], margin):
        return False
    finger = ConvexHull(points).equations
    for (vertices, part) in keyhole_rim_parts():
        if not overlaps(low, high, vertices.min(0), vertices.max(0), margin):
            continue
        eq = np.vstack((finger, part))
        if linprog(np.zeros(3), A_ub=eq[:, :3], b_ub=-eq[:, 3] + margin, bounds=[(None, None)] * 3, method='highs').success:
            return True
    return intersects_box(points, [0.018, -0.0327, 0.0205], [0.021, -0.0317, 0.0235], margin)

class GripperGeometry:
    """Load actual native collision meshes, including hidden guide geometry."""

    def __init__(self, repo):
        from pxr import Usd, UsdGeom
        paths = robot_asset_paths(repo)
        stage = Usd.Stage.Open(str(paths['usd']))
        joints = {j.attrib['name']: j for j in ET.parse(paths['urdf']).getroot().findall('joint')}
        self.parts = {}
        for number in (7, 8):
            link = f'link{number}'
            root = stage.GetPrimAtPath('/X5A/' + link)
            inverse = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
            clouds = []
            for prim in Usd.PrimRange(root):
                if '/collisions/' not in str(prim.GetPath()) or not prim.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(prim)
                points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
                matrix = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inverse)
                clouds.append((np.c_[points, np.ones(len(points))] @ matrix)[:, :3])
            if not clouds:
                raise RuntimeError(f'No native collision mesh for {link}')
            points = np.vstack(clouds)
            from scipy.spatial import ConvexHull
            points = points[ConvexHull(points).vertices]
            joint = joints[f'joint{number}']
            origin = joint.find('origin')
            self.parts[link] = (points, np.fromstring(origin.attrib['xyz'], sep=' '), Rotation.from_euler('xyz', np.fromstring(origin.attrib['rpy'], sep=' ')).as_matrix(), np.fromstring(joint.find('axis').attrib['xyz'], sep=' '))

    def points(self, link, tool_position, tool_rotation, grip):
        (cloud, origin, rotation, axis) = self.parts[link]
        return (cloud @ rotation.T + origin + axis * grip) @ np.asarray(tool_rotation).T + tool_position

    def free_blade_length(self, tool_position, tool_rotation, object_position, object_rotation, grips, key_tip_z):
        return min((float(((self.points(link, tool_position, tool_rotation, grip) - object_position) @ object_rotation)[:, 2].min() - key_tip_z) for (link, grip) in zip(self.parts, grips)))

    def audit(self, tool_position, tool_rotation, object_position, object_rotation, label, *, table_z, key_tip_z, grips=(0.044,)):
        (p, r) = (np.asarray(object_position), np.asarray(object_rotation))
        record = dict(passed=True, reason=None, minimum_blade_clearance_m=None, minimum_table_clearance_m=float('inf'))
        for grip in grips:
            for link in self.parts:
                world = self.points(link, np.asarray(tool_position), tool_rotation, float(grip))
                local = (world - p) @ r
                (low, high) = (local.min(axis=0), local.max(axis=0))
                clearance = float(world[:, 2].min() - table_z)
                record['minimum_table_clearance_m'] = min(record['minimum_table_clearance_m'], clearance)
                reason = None
                if clearance < 0.001:
                    reason = 'finger would contact table'
                if label == 'key':
                    reserve_end = key_tip_z + Thresholds().maximum_depth_m + BLADE_MARGIN
                    free = float(low[2] - key_tip_z)
                    value = record['minimum_blade_clearance_m']
                    record['minimum_blade_clearance_m'] = free if value is None else min(value, free)
                    if low[2] < reserve_end:
                        reason = 'finger intrudes into reserved key insertion segment'
                else:
                    if intersects_box(local, [-0.029, -0.007, 0.018], [0.029, 0.084, 0.026]):
                        reason = 'finger would strike shackle'
                    if intersects_keyhole_rim(local):
                        reason = 'finger would obstruct rotating keyhole rim'
                if reason:
                    record.update(passed=False, reason=reason, link=link, grip_m=float(grip), finger_low_object_m=low.tolist(), finger_high_object_m=high.tolist())
                    return record
        return record
