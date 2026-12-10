"""Verify native arm collision meshes beyond cuRobo's sphere approximation."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

class RobotMeshSafety:

    def __init__(self, urdf):
        import fcl, trimesh, yaml
        self.fcl = fcl
        urdf = Path(urdf)
        tree = ET.parse(urdf).getroot()
        self.joints = list(tree.findall('joint'))
        self.objects = {}
        ignored = yaml.safe_load((urdf.parent / 'curobo.yml').read_text())['robot_cfg']['kinematics']['self_collision_ignore']
        excluded = {frozenset((a, b)) for (a, others) in ignored.items() for b in others}
        excluded.update((frozenset((j.find('parent').get('link'), j.find('child').get('link'))) for j in self.joints))
        excluded.add(frozenset(('link7', 'link8')))
        for link in tree.findall('link'):
            for (i, item) in enumerate(link.findall('collision')):
                mesh = item.find('geometry/mesh')
                if mesh is None:
                    raise ValueError('Unsupported arm collider ' + link.get('name'))
                shape = trimesh.load(urdf.parent / mesh.get('filename'), force='mesh')
                shape.apply_scale(np.fromstring(mesh.get('scale', '1 1 1'), sep=' '))
                shape.apply_transform(self.origin(item.find('origin')))
                model = fcl.BVHModel()
                model.beginModel()
                model.addSubModel(np.asarray(shape.vertices), np.asarray(shape.faces, dtype=np.int32))
                model.endModel()
                self.objects[link.get('name'), i] = fcl.CollisionObject(model)
        self.pairs = [(a, b) for (a, b) in itertools.combinations(self.objects, 2) if a[0] != b[0] and frozenset((a[0], b[0])) not in excluded]

    @staticmethod
    def origin(element):
        t = np.eye(4)
        if element is not None:
            t[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
            t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        return t

    def check_pose(self, q, grip):
        values = {f'joint{i + 1}': v for (i, v) in enumerate(q)}
        values.update(joint7=grip, joint8=grip)
        transforms = {'base_link': np.eye(4)}
        pending = self.joints.copy()
        while pending:
            previous = len(pending)
            for joint in pending.copy():
                parent = joint.find('parent').get('link')
                child = joint.find('child').get('link')
                if parent not in transforms:
                    continue
                motion = np.eye(4)
                kind = joint.get('type')
                if kind != 'fixed':
                    axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                    if kind in ('revolute', 'continuous'):
                        motion[:3, :3] = Rotation.from_rotvec(axis * values[joint.get('name')]).as_matrix()
                    elif kind == 'prismatic':
                        motion[:3, 3] = axis * values[joint.get('name')]
                    else:
                        raise ValueError('Unsupported robot joint ' + kind)
                transforms[child] = transforms[parent] @ self.origin(joint.find('origin')) @ motion
                pending.remove(joint)
            if len(pending) == previous:
                raise ValueError('Unresolved robot collision chain')
        for (key, obj) in self.objects.items():
            t = transforms[key[0]]
            obj.setTransform(self.fcl.Transform(t[:3, :3], t[:3, 3]))
        for (a, b) in self.pairs:
            if self.fcl.collide(self.objects[a], self.objects[b], self.fcl.CollisionRequest(), self.fcl.CollisionResult()):
                raise RuntimeError('arm collision meshes intersect: ' + a[0] + ' / ' + b[0])

    def check_path(self, path, grip):
        path = np.asarray(path)
        for (a, b) in zip(path[:-1], path[1:]):
            count = max(1, int(np.ceil(np.max(np.abs(b - a)) / 0.025)))
            for t in np.linspace(0, 1, count + 1):
                self.check_pose(a + (b - a) * t, grip)
        self.check_pose(path[-1], grip)
