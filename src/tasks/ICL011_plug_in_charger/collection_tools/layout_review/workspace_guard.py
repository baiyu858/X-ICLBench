"""Full native visual-link bounds for nominal Hard paths and reserved layouts."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_reserved_layout(scene, source_layout):
    evidence = scene.get('reserved_robot_workspace')
    if not evidence:
        return
    if evidence['source_layout_sha256'] != digest(source_layout):
        raise ValueError('Reserved arm workspace belongs to different task poses')
    for name in ('envelope', 'robot_geometry', 'robot_templates', 'grasp_geometry'):
        if digest(evidence[name + '_file']) != evidence[name + '_sha256']:
            raise ValueError('Reserved workspace dependency changed: ' + name)
    boxes = np.load(evidence['envelope_file'])['boxes']
    for item in scene['distractors']:
        (lo, hi) = np.asarray(item['actual_bounds_world_m'])
        if np.all(np.minimum(hi, boxes[:, 1]) - np.maximum(lo, boxes[:, 0]) > 0, axis=1).any():
            raise ValueError('Clutter occupies reserved complete-arm route: ' + item['asset']['id'])
        staging = evidence.get('socket_staging_region')
        if staging and np.all(np.minimum(hi, staging['high_m']) - np.maximum(lo, staging['low_m']) > 0):
            raise ValueError('Clutter occupies the reserved socket staging region: ' + item['asset']['id'])

class FullArmPathGuard:

    def __init__(self, scene, configs):
        evidence = scene['reserved_robot_workspace']
        self.geometry = _public_loads(Path(evidence['robot_geometry_file']).read_text())
        if self.geometry['robot_configs'] != configs:
            raise ValueError('Full-arm workspace robot mounts changed')
        data = np.load(evidence['robot_templates_file'])
        self.points = {k: data[k] for k in data.files}
        self.obstacles = np.array([item['actual_bounds_world_m'] for item in scene['distractors']])
        self.names = [item['asset']['id'] for item in scene['distractors']]

    def bounds(self, arm, path, grip):
        q = np.asarray(path, float)
        n = len(q)
        frames = {'base_link': np.broadcast_to(np.asarray(self.geometry['bases'][arm]), (n, 4, 4))}
        values = {f'joint{i + 1}': q[:, i] for i in range(6)}
        values.update(joint7=np.full(n, grip), joint8=np.full(n, grip))
        for joint in self.geometry['joints']:
            transform = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
            axis = np.asarray(joint['axis'])
            kind = joint['kind']
            if kind == 'revolute':
                transform[:, :3, :3] = Rotation.from_rotvec(values[joint['name']][:, None] * axis).as_matrix()
            elif kind == 'prismatic':
                transform[:, :3, 3] = values[joint['name']][:, None] * axis
            frames[joint['child']] = frames[joint['parent']] @ np.asarray(joint['origin']) @ transform
        for link in self.geometry['links'][arm]:
            points = self.points[f'arm{arm}_{link}']
            world = np.einsum('nij,kj->nki', frames[link], points)[:, :, :3]
            yield (link, np.stack([world.min(1), world.max(1)], axis=1))

    def check(self, arm, path, grip, phase):
        q = np.asarray(path, float)
        for (link, boxes) in self.bounds(arm, q, grip):
            lo = boxes[:, 0]
            hi = boxes[:, 1]
            if len(q) > 1:
                lo = np.minimum(lo[:-1], lo[1:])
                hi = np.maximum(hi[:-1], hi[1:])
            lo = lo - 0.003
            hi = hi + 0.003
            overlaps = np.all(np.minimum(hi[:, None, :], self.obstacles[None, :, 1, :]) - np.maximum(lo[:, None, :], self.obstacles[None, :, 0, :]) > 0, axis=2)
            if overlaps.any():
                (sample, obstacle) = np.argwhere(overlaps)[0]
                raise ValueError(f'{phase}: planned full arm{arm}/{link} sweep enters clutter {self.names[obstacle]} at sample {sample}')
