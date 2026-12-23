"""Approximate configured Panda sphere clearance for diagnosis, never admission."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


class SphereClearance:
    def __init__(self, config):
        self.config = yaml.safe_load(Path(config).read_text())['robot_cfg']['kinematics']
        self.joints = []
        for joint in ET.parse(self.config['urdf_path']).getroot().findall('joint'):
            origin, axis = joint.find('origin'), joint.find('axis')
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            self.joints.append((joint.get('name'), joint.get('type'), joint.find('parent').get('link'),
                                joint.find('child').get('link'), transform,
                                np.fromstring(axis.get('xyz', '1 0 0'), sep=' ') if axis is not None else np.array([1., 0, 0])))

    def measure(self, q):
        transforms = {'panda_link0': np.eye(4)}
        pending = self.joints.copy()
        while pending:
            count = len(pending)
            for joint in pending.copy():
                name, kind, parent, child, origin, axis = joint
                if parent not in transforms:
                    continue
                motion = np.eye(4)
                if kind == 'revolute':
                    motion[:3, :3] = Rotation.from_rotvec(axis * q[int(name.removeprefix('panda_joint')) - 1]).as_matrix()
                elif kind == 'prismatic':
                    motion[:3, 3] = axis * self.config.get('lock_joints', {}).get(name, .04)
                transforms[child] = transforms[parent] @ origin @ motion
                pending.remove(joint)
            assert len(pending) < count, 'Unresolved URDF link'
        spheres = {}
        for link, values in self.config['collision_spheres'].items():
            if link not in transforms:
                assert link == 'attached_object'
                continue
            if not values:
                continue
            matrix = transforms[link]
            centres = np.asarray([v['center'] for v in values]) @ matrix[:3, :3].T + matrix[:3, 3]
            radii = np.asarray([v['radius'] for v in values]) + self.config.get('self_collision_buffer', {}).get(link, 0.)
            spheres[link] = (centres, radii)
        best = (float('inf'), None)
        ignored = self.config['self_collision_ignore']
        names = list(spheres)
        for i, left in enumerate(names):
            a, ar = spheres[left]
            for right in names[i + 1:]:
                if right in ignored.get(left, []) or left in ignored.get(right, []):
                    continue
                b, br = spheres[right]
                clearance = float(np.min(np.linalg.norm(a[:, None] - b[None, :], axis=2) - ar[:, None] - br[None, :]))
                if clearance < best[0]:
                    best = (clearance, [left, right])
        return best
