"""Seeded initial task poses inside the native dual-X5 working regions."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import numpy as np
from scipy.spatial.transform import Rotation
POLICY = 't11_dual_arm_initial_poses_v1'

def randomize_layout(layout, seed):
    scene = copy.deepcopy(layout)
    rng = np.random.default_rng(seed)
    boxes = {'charger': ([-0.28, -0.23], [-0.1, -0.14]), 'socket': ([0.1, -0.145], [0.28, -0.065])}
    records = {}
    for group in scene['Rigid'].values():
        for item in group:
            name = item['label']
            (low, high) = boxes[name]
            xy = rng.uniform(low, high)
            item['default_pos'][:2] = xy.tolist()
            delta = float(rng.uniform(-15.0, 15.0))
            q = item['default_ori']
            rotation = Rotation.from_euler('z', delta, degrees=True) * Rotation.from_quat([*q[1:], q[0]])
            (x, y, z, w) = rotation.as_quat()
            item['default_ori'] = [float(w), float(x), float(y), float(z)]
            records[name] = dict(position_m=list(item['default_pos']), quaternion_wxyz=item['default_ori'], sampled_yaw_offset_deg=delta)
    return (scene, dict(policy=POLICY, seed=seed, objects=records, acceptance='native cuRobo planning, measured execution, final physical success and official reward required'))
