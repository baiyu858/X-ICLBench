"""ROKAE-to-palm FK/Jacobian from the immutable official combined MJCF."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def rotation_wxyz(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-3:
        raise ValueError('Quaternion must be finite unit wxyz')
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def pose_matrix(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Pose must be finite xyz + quaternion wxyz')
    t = np.eye(4)
    t[:3, 3] = pose[:3]
    t[:3, :3] = rotation_wxyz(pose[3:]).as_matrix()
    return t


def matrix_pose(t):
    q = Rotation.from_matrix(t[:3, :3]).as_quat()
    return np.r_[t[:3, 3], q[[3, 0, 1, 2]]]


def pose_error(actual, target):
    position = float(np.linalg.norm(np.asarray(actual)[:3]-np.asarray(target)[:3]))
    orientation = float((rotation_wxyz(target[3:])*rotation_wxyz(actual[3:]).inv()).magnitude())
    return position, orientation


def shifted_pose(pose, translation=(0., 0., 0.), rotation_vector=(0., 0., 0.)):
    value = np.asarray(pose, dtype=float).copy()
    value[:3] += translation
    quat = (Rotation.from_rotvec(rotation_vector)*rotation_wxyz(value[3:])).as_quat()
    value[3:] = quat[[3, 0, 1, 2]]
    return value


class PalmKinematics:
    def __init__(self, source_mjcf, side):
        root = ET.parse(Path(source_mjcf)).getroot()
        if root.find('compiler').get('angle') != 'radian':
            raise ValueError('Unexpected MJCF angle units')
        self.side = side
        self.joint_names = [f'joint{i}_{side}' for i in range(1, 8)]
        self.palm = f'{side}_palm_link'
        body = root.find('worldbody/body')
        def find_path(current):
            if current.get('name') == self.palm:
                return [current]
            for child in current.findall('body'):
                path = find_path(child)
                if path is not None:
                    return [current]+path
            return None
        self.path = find_path(body)
        if self.path is None:
            raise ValueError('Missing official palm body')
        self.local = [self._local_transform(x) for x in self.path]
        self.default_base_pose = matrix_pose(self.local[0])
        self.body_names = [x.get('name') for x in self.path]
        found = [j.get('name') for b in self.path for j in b.findall('joint')]
        if found != self.joint_names:
            raise ValueError(f'Unexpected arm chain: {found}')

    @staticmethod
    def _local_transform(body):
        t = np.eye(4)
        t[:3, 3] = np.fromstring(body.get('pos', '0 0 0'), sep=' ')
        if 'euler' in body.attrib:
            t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(body.get('euler'), sep=' ')).as_matrix()
        else:
            t[:3, :3] = rotation_wxyz(np.fromstring(body.get('quat', '1 0 0 0'), sep=' ')).as_matrix()
        return t

    def evaluate(self, arm_q, base_pose_w=None):
        q = np.asarray(arm_q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('Arm seed must be finite 7D canonical joint angles')
        base = pose_matrix(self.default_base_pose if base_pose_w is None else base_pose_w)
        current = base.copy()
        axes, pivots = [], []
        for index, body in enumerate(self.path):
            if index:
                current = current@self.local[index]
            for joint in body.findall('joint'):
                if joint.get('type', 'hinge') != 'hinge':
                    raise ValueError('Unexpected non-hinge arm joint')
                axis = np.fromstring(joint.get('axis', '0 0 1'), sep=' ')
                axis /= np.linalg.norm(axis)
                pivot = np.fromstring(joint.get('pos', '0 0 0'), sep=' ')
                axes.append(current[:3, :3]@axis)
                pivots.append(current[:3, :3]@pivot+current[:3, 3])
                delta = np.eye(4)
                delta[:3, :3] = Rotation.from_rotvec(axis*q[len(axes)-1]).as_matrix()
                delta[:3, 3] = pivot-delta[:3, :3]@pivot
                current = current@delta
        p = current[:3, 3]
        jacobian = np.stack([np.r_[np.cross(a, p-o), a] for a, o in zip(axes, pivots)], axis=1)
        return matrix_pose(current), jacobian

    def to_base(self, pose_w, base_pose_w):
        return matrix_pose(np.linalg.inv(pose_matrix(base_pose_w))@pose_matrix(pose_w))

    @staticmethod
    def jacobian_to_base(jacobian_w, base_pose_w):
        rotation = rotation_wxyz(base_pose_w[3:]).as_matrix().T
        result = np.array(jacobian_w, copy=True)
        result[:3] = rotation@result[:3]
        result[3:] = rotation@result[3:]
        return result
