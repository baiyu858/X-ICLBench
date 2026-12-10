"""CPU geometry checks for the real URDF X5 fingers; never executes IK paths."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from functools import lru_cache
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np

def triangles_intersect_box(triangles, half_extents):
    edges = np.stack([triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 1], triangles[:, 0] - triangles[:, 2]], axis=1)
    axes = np.concatenate([np.broadcast_to(np.eye(3), (len(triangles), 3, 3)), np.cross(edges[:, :, None, :], np.eye(3)[None, None, :, :]).reshape(-1, 9, 3), np.cross(edges[:, 0], edges[:, 1])[:, None, :]], axis=1)
    projections = np.einsum('nvc,nac->nav', triangles, axes)
    radii = np.einsum('nac,c->na', np.abs(axes), half_extents)
    return np.all((projections.min(2) <= radii + 1e-09) & (projections.max(2) >= -radii - 1e-09), axis=1)

@lru_cache(maxsize=4)
def load_x5_gripper(urdf):
    return X5GripperGeometry(urdf)

class X5GripperGeometry:
    """Exact finger surface checks plus a conservative projected opening gate."""

    def __init__(self, urdf):
        urdf = Path(urdf)
        root = ET.parse(urdf).getroot()
        self.parts = {}
        for name in ('joint7', 'joint8'):
            joint = next((j for j in root.findall('joint') if j.attrib['name'] == name))
            link_name = joint.find('child').attrib['link']
            link = next((l for l in root.findall('link') if l.attrib['name'] == link_name))
            mesh = link.find('collision/geometry/mesh')
            raw = (urdf.parent / mesh.attrib['filename']).read_bytes()
            count = struct.unpack_from('<I', raw, 80)[0]
            if len(raw) != 84 + 50 * count:
                raise ValueError(f'Expected binary collision STL for {link_name}')
            dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])
            vertices = np.frombuffer(raw, dtype=dtype, offset=84, count=count)['vertices'].astype(float)
            for origin in (joint.find('origin'), link.find('collision/origin')):
                if origin is not None and np.any(np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')):
                    raise ValueError('Unexpected X5 finger rotation; explicit geometry update required')
            collision_origin = link.find('collision/origin')
            if collision_origin is not None:
                vertices += np.fromstring(collision_origin.get('xyz', '0 0 0'), sep=' ')
            vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            vertices += np.fromstring(joint.find('origin').attrib['xyz'], sep=' ')
            axis = np.fromstring(joint.find('axis').attrib['xyz'], sep=' ')
            self.parts[link_name] = (vertices, axis)

    def meshes(self, grip):
        values = np.broadcast_to(np.asarray(grip, float), (2,))
        return {name: vertices + axis * value for ((name, (vertices, axis)), value) in zip(self.parts.items(), values)}

    def opening(self, grip=0.044):
        meshes = self.meshes(grip)
        return float(meshes['link7'][:, :, 1].min() - meshes['link8'][:, :, 1].max())

    def check_opening(self, extents, object_rotation, tool_rotation, clearance_m=0.002):
        closing_axis = np.asarray(tool_rotation)[:, 1]
        width = float(np.sum(np.abs(np.asarray(object_rotation).T @ closing_axis) * np.asarray(extents)))
        opening = self.opening()
        if width + 2 * clearance_m > opening:
            raise RuntimeError(f'gripper opening: object projection {width:.6f} m + clearance exceeds {opening:.6f} m')
        return dict(required_width_m=width, opening_m=opening, clearance_m=clearance_m)

    def check_pose(self, position, rotation, grip, boxes, *, table_z=0.765, clearance_m=0.001):
        """Reject physical finger penetration; boxes are (name,center,rotation,size)."""
        for (link, local) in self.meshes(grip).items():
            vertices = local @ np.asarray(rotation).T + position
            if vertices[:, :, 2].min() < table_z + clearance_m:
                raise RuntimeError(f'finger collision: {link} intersects table')
            (low, high) = (vertices.min((0, 1)), vertices.max((0, 1)))
            candidates = boxes
            if boxes:
                centers = np.asarray([b[1] for b in boxes])
                halfs = np.asarray([b[3] for b in boxes]) / 2 + clearance_m
                world_halfs = np.einsum('nij,nj->ni', np.abs(np.asarray([b[2] for b in boxes])), halfs)
                active = np.all(low <= centers + world_halfs, axis=1) & np.all(high >= centers - world_halfs, axis=1)
                candidates = [boxes[i] for i in np.flatnonzero(active)]
            for (name, center, orientation, extents) in candidates:
                half = np.asarray(extents) / 2 + clearance_m
                world_half = np.abs(orientation) @ half
                if np.any(low > center + world_half) or np.any(high < center - world_half):
                    continue
                in_box = (vertices - center) @ orientation
                if triangles_intersect_box(in_box, half).any():
                    raise RuntimeError(f'finger collision: {link} intersects {name}')

    def check_path(self, path, fk, grip, boxes, *, table_z=0.765, minimum_steps=120):
        from core.common.curobo_planning import resample_path
        path = np.asarray(path)
        steps = max(minimum_steps, int(np.ceil(np.abs(np.diff(path, axis=0)).max(initial=0) / 0.02)) * (len(path) - 1))
        for q in resample_path(path, steps):
            pose = fk(q)
            self.check_pose(pose[:3, 3], pose[:3, :3], grip, boxes, table_z=table_z)
