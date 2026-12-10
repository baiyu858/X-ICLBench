"""Conservative collision-mesh bounds for a genuinely open X5 before contact."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

def transform(origin):
    value = np.eye(4)
    if origin is not None:
        value[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        value[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return value

def boxes_overlap(ca, ra, ha, cb, rb, hb, margin=0.0):
    """15-axis OBB separating-axis test; inflate the object by the safety margin."""
    rel = ra.T @ rb
    absrel = np.abs(rel) + 1e-12
    t = ra.T @ (cb - ca)
    hb = np.asarray(hb) + margin
    if np.any(np.abs(t) > ha + absrel @ hb):
        return False
    if np.any(np.abs(rel.T @ t) > hb + absrel.T @ ha):
        return False
    for i in range(3):
        (j, k) = ((i + 1) % 3, (i + 2) % 3)
        for a in range(3):
            (b, c) = ((a + 1) % 3, (a + 2) % 3)
            radius = ha[j] * absrel[k, a] + ha[k] * absrel[j, a] + hb[b] * absrel[i, c] + hb[c] * absrel[i, b]
            if abs(t[k] * rel[j, a] - t[j] * rel[k, a]) > radius:
                return False
    return True

class CylinderEnvelope(tuple):
    """Tuple-compatible measured cylinder, retaining its radial shape metadata."""
    cylindrical = True

def cylinder_envelope(position, object_rotation, radius, z_low, z_high):
    """A roll-invariant cylinder enclosing the measured collision-mesh envelope."""
    axis = np.asarray(object_rotation)[:, 2]
    radial = np.cross([0.0, 0.0, 1.0], axis)
    if np.linalg.norm(radial) < 0.1:
        radial = np.cross([1.0, 0.0, 0.0], axis)
    radial /= np.linalg.norm(radial)
    rotation = np.column_stack([radial, np.cross(axis, radial), axis])
    return CylinderEnvelope((np.asarray(position) + axis * (z_low + z_high) / 2, rotation, np.array([radius, radius, (z_high - z_low) / 2])))

def envelope_overlap(ca, ra, ha, cb, rb, hb, margin=0.0, cylindrical=False):
    """Certify separation using enclosures of the fully inflated cylinder.

    Every tested prism contains the radial envelope plus the original safety
    margin. Separation from any prism proves separation from the cylinder;
    inconclusive cases remain collisions. This removes square-corner false
    positives without shrinking the measured geometry or the safety margin.
    """
    if not boxes_overlap(ca, ra, ha, cb, rb, hb, margin):
        return False
    if not cylindrical:
        return True
    expanded = np.asarray(hb) + margin
    for angle in np.radians([15.0, 30.0, 45.0, 60.0, 75.0]):
        (cosine, sine) = (np.cos(angle), np.sin(angle))
        turn = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
        if not boxes_overlap(ca, ra, ha, cb, rb @ turn, expanded, 0.0):
            return False
    return True

def open_gripper_config(config, opening):
    """Lock passive jaws at their physical open position instead of optimizing them."""
    locks = {k: v for (k, v) in (config.get('lock_joints') or {}).items() if k not in ('joint7', 'joint8')}
    config['lock_joints'] = locks or None
    cspace = config.setdefault('cspace', {'joint_names': [f'joint{i}' for i in range(1, 7)]})
    names = list(cspace['joint_names'])
    indices = [i for (i, n) in enumerate(names) if n not in ('joint7', 'joint8')]
    for (key, value) in list(cspace.items()):
        if isinstance(value, list) and len(value) == len(names):
            cspace[key] = [value[i] for i in indices]

def bake_open_jaws(tree, opening):
    for name in ('joint7', 'joint8'):
        joint = tree.getroot().find(f"joint[@name='{name}']")
        origin = joint.find('origin')
        frame = transform(origin)
        axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        position = frame[:3, 3] + frame[:3, :3] @ axis * opening
        origin.set('xyz', ' '.join(map(str, position)))
        joint.set('type', 'fixed')
        for tag in ('axis', 'limit'):
            element = joint.find(tag)
            if element is not None:
                joint.remove(element)

def add_finger_collision_spheres(config, model, cell_size=0.012):
    from itertools import product
    links = list(config.get('collision_link_names') or [])
    spheres = config.setdefault('collision_spheres', {})
    ignore = config.setdefault('self_collision_ignore', {})
    for (name, center, rotation, half) in model.boxes:
        if name not in ('link7', 'link8'):
            continue
        count = np.maximum(1, np.ceil(2 * half / cell_size).astype(int))
        width = 2 * half / count
        radius = float(np.linalg.norm(width / 2)) + 1e-06
        rows = []
        for index in product(*(range(int(n)) for n in count)):
            point = center + rotation @ (-half + (np.asarray(index) + 0.5) * width)
            rows.append(dict(center=point.tolist(), radius=radius))
        spheres[name] = rows
        if name not in links:
            links.append(name)
        ignore[name] = list(dict.fromkeys(ignore.get(name, []) + ['link6']))
        ignore['link6'] = list(dict.fromkeys(ignore.get('link6', []) + [name]))
    config['collision_link_names'] = links

class OpenHandClearance:

    def __init__(self, urdf, opening=0.044, margin=0.006):
        urdf = Path(urdf)
        root = ET.parse(urdf).getroot()
        self.opening = opening
        self.margin = margin
        self.joints = []
        self.boxes = []
        self.reach = 0.0
        for joint in root.findall('joint'):
            axis = joint.find('axis')
            origin = transform(joint.find('origin'))
            self.joints.append((joint.get('name'), joint.get('type'), joint.find('parent').get('link'), joint.find('child').get('link'), origin, np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.zeros(3)))
            self.reach += np.linalg.norm(origin[:3, 3])
        for link in root.findall('link'):
            for collider in link.findall('collision'):
                mesh = collider.find('geometry/mesh')
                if mesh is None:
                    raise ValueError('Unsupported X5 collider; cannot prove pregrasp clearance')
                path = urdf.parent / mesh.get('filename')
                data = path.read_bytes()
                count = int.from_bytes(data[80:84], 'little')
                if len(data) != 84 + 50 * count:
                    raise ValueError('Expected binary STL collision mesh: ' + str(path))
                dtype = np.dtype([('normal', '<f4', 3), ('points', '<f4', (3, 3)), ('attr', '<u2')])
                points = np.frombuffer(data, dtype=dtype, count=count, offset=84)['points'].reshape(-1, 3)
                points = points * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                (low, high) = (points.min(0), points.max(0))
                frame = transform(collider.find('origin'))
                center = frame[:3, :3] @ ((low + high) / 2) + frame[:3, 3]
                self.boxes.append((link.get('name'), center, frame[:3, :3], (high - low) / 2))
        if not self.boxes:
            raise ValueError('No robot collision mesh bounds')
        self.reach += max((np.linalg.norm(c) + np.linalg.norm(h) for (_, c, _, h) in self.boxes))

    def frames(self, q, base):
        frames = {'base_link': base}
        pending = list(self.joints)
        while pending:
            rest = []
            for (name, kind, parent, child, origin, axis) in pending:
                if parent not in frames:
                    rest.append((name, kind, parent, child, origin, axis))
                    continue
                motion = np.eye(4)
                value = self.opening if name in ('joint7', 'joint8') else q[int(name[5:]) - 1] if name in [f'joint{i}' for i in range(1, 7)] else 0.0
                if kind == 'prismatic':
                    motion[:3, 3] = axis * value
                elif kind in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                frames[child] = frames[parent] @ origin @ motion
            if len(rest) == len(pending):
                break
            pending = rest
        return frames

    def check_tool_pose(self, tool, center, rotation, half, *, cylindrical=False):
        frames = self.frames(np.zeros(6), np.eye(4))
        inverse = np.linalg.inv(frames['link6'])
        for (name, local, local_r, h) in self.boxes:
            if name not in ('link6', 'link7', 'link8'):
                continue
            frame = tool @ inverse @ frames[name]
            c = frame[:3, :3] @ local + frame[:3, 3]
            if envelope_overlap(c, frame[:3, :3] @ local_r, h, center, rotation, half, self.margin, cylindrical):
                raise RuntimeError('pregrasp clearance: final open ' + name + ' intersects target safety envelope')

    def check_pose(self, q, kine, center, rotation, half, correction=None):
        frames = self.frames(q, kine.base)
        for (name, local, local_r, h) in self.boxes:
            if name not in frames:
                raise RuntimeError('Unresolved collider ' + name)
            frame = frames[name] if correction is None else correction @ frames[name]
            c = frame[:3, :3] @ local + frame[:3, 3]
            r = frame[:3, :3] @ local_r
            if boxes_overlap(c, r, h, center, rotation, half, self.margin):
                raise RuntimeError('pregrasp clearance: ' + name + ' intersects target safety envelope')

    def check_path(self, path, kine, center, rotation, half, check_budget=lambda : None, correction=None):
        path = np.asarray(path)
        count = 0
        stride = self.margin / (2 * max(self.reach, 1.0))
        previous = path[0]
        for current in path:
            ticks = max(1, int(np.ceil(np.abs(current - previous).sum() / stride)))
            for t in np.arange(1, ticks + 1) / ticks:
                if count % 64 == 0:
                    check_budget()
                self.check_pose(previous + t * (current - previous), kine, center, rotation, half, correction)
                count += 1
            previous = current
        return count

    def check_path_many(self, path, kine, parts, check_budget=lambda : None, correction=None):
        """Check identical samples against all parts, sharing robot transforms.

        World AABBs only reject proven disjoint pairs. Every remaining pair
        uses the original 15-axis OBB test and the unchanged object margin.
        """
        if not parts:
            return 0
        centers = np.asarray([p[0] for p in parts])
        rotations = np.asarray([p[1] for p in parts])
        halves = np.asarray([p[2] for p in parts])
        extents = np.einsum('nij,nj->ni', np.abs(rotations), halves + self.margin)
        path = np.asarray(path)
        count = 0
        stride = self.margin / (2 * max(self.reach, 1.0))
        previous = path[0]
        for current in path:
            ticks = max(1, int(np.ceil(np.abs(current - previous).sum() / stride)))
            for t in np.arange(1, ticks + 1) / ticks:
                if count % 64 == 0:
                    check_budget()
                frames = self.frames(previous + t * (current - previous), kine.base)
                for (name, local, local_r, h) in self.boxes:
                    if name not in frames:
                        raise RuntimeError('Unresolved collider ' + name)
                    frame = frames[name] if correction is None else correction @ frames[name]
                    c = frame[:3, :3] @ local + frame[:3, 3]
                    rotation = frame[:3, :3] @ local_r
                    radius = np.abs(rotation) @ h
                    possible = np.flatnonzero(np.all(np.abs(centers - c) <= extents + radius + 1e-09, axis=1))
                    for index in possible:
                        if envelope_overlap(c, rotation, h, centers[index], rotations[index], halves[index], self.margin, getattr(parts[index], 'cylindrical', False)):
                            raise RuntimeError('pregrasp clearance: ' + name + ' intersects target safety envelope')
                count += 1
            previous = current
        return count
