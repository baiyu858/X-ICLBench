"""Conservative convex collision-mesh self checks for native X5 routes."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from itertools import combinations
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .open_hand_clearance import OpenHandClearance, transform

class SelfMeshClearance:

    def __init__(self, urdf, opening=0.044):
        import fcl
        import trimesh
        self.fcl = fcl
        path = Path(urdf)
        root = ET.parse(path).getroot()
        self.model = OpenHandClearance(path, opening)
        self.objects = {}
        self.local = {}
        adjacent = {frozenset((j.find('parent').get('link'), j.find('child').get('link'))) for j in root.findall('joint')}
        for link in root.findall('link'):
            for (index, collider) in enumerate(link.findall('collision')):
                mesh = collider.find('geometry/mesh')
                if mesh is None:
                    raise RuntimeError('Unsupported robot self-collision geometry')
                geometry = trimesh.load(path.parent / mesh.get('filename'), force='mesh', process=False)
                geometry.vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                geometry = geometry.convex_hull
                shape = fcl.BVHModel()
                shape.beginModel(len(geometry.vertices), len(geometry.faces))
                shape.addSubModel(np.asarray(geometry.vertices), np.asarray(geometry.faces))
                shape.endModel()
                key = (link.get('name'), index)
                self.objects[key] = fcl.CollisionObject(shape)
                self.local[key] = transform(collider.find('origin'))
        self.pairs = [(a, b) for (a, b) in combinations(self.objects, 2) if a[0] != b[0] and frozenset((a[0], b[0])) not in adjacent]
        self.request = fcl.CollisionRequest(num_max_contacts=1, enable_contact=False)

    def check_pose(self, q, base):
        frames = self.model.frames(q, base)
        for (key, obj) in self.objects.items():
            pose = frames[key[0]] @ self.local[key]
            obj.setTransform(self.fcl.Transform(pose[:3, :3], pose[:3, 3]))
        for (a, b) in self.pairs:
            result = self.fcl.CollisionResult()
            if self.fcl.collide(self.objects[a], self.objects[b], self.request, result):
                raise RuntimeError(f'robot self clearance: {a[0]} intersects {b[0]}')

    def check_path(self, path, kine, check_budget=lambda : None):
        path = np.asarray(path, float)
        self.check_pose(path[-1], kine.base)
        count = 0
        previous = path[0]
        for current in path:
            ticks = max(1, int(np.ceil(np.max(np.abs(current - previous)) / 0.015)))
            for fraction in np.arange(1, ticks + 1) / ticks:
                if count % 32 == 0:
                    check_budget()
                self.check_pose(previous + fraction * (current - previous), kine.base)
                count += 1
            previous = current
        return count
