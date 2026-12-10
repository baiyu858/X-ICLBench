"""Extract task-space strategy from an expert episode for fresh planning."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_EPISODE = ROOT / 'assets/default_route_reference.json'

def load_route_reference(directory):
    directory = Path(directory).resolve()
    if directory.is_file():
        spec = _public_loads(directory.read_text())
        if spec.get('schema') != 't11_task_space_route_v1':
            raise ValueError('Unsupported task-space route reference schema')
        for key in ('socket_transfer', 'charger', 'lift_height_m', 'clearance_height_m', 'source_mount_center_m'):
            if key not in spec:
                raise ValueError(f'Missing route reference field: {key}')
        return spec
    initial = _public_loads((directory / 'expert_plan.json').read_text())
    result = _public_loads((directory / 'result.json').read_text())
    transfer = initial.get('socket_transfer')
    if not transfer:
        raise ValueError('Reference episode must include a socket transfer')
    measured = directory / 'expert_plan_after_socket_transfer.json'
    charger = (_public_loads(measured.read_text()) if measured.is_file() else initial)['plan']
    points = {point['phase']: point for point in charger['waypoints']}
    lift_height = points['lift']['object_position_m'][2] - result['initial_states']['charger']['position_m'][2]
    scene = result.get('scene', {})
    mounts = scene.get('robot_configs')
    if not mounts or len(mounts) != 2:
        raise ValueError('Reference episode scene metadata must provide both robot_configs')
    target = transfer['target_position_m']
    quaternion = transfer['target_quaternion_wxyz']
    if len(target) != 3 or len(quaternion) != 4 or (not np.isfinite(target + quaternion).all()) or (not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-05)):
        raise ValueError('Invalid reference socket placement pose')
    return {'source_episode': str(directory), 'source_reported_success': bool(result.get('success')), 'source_environment': result.get('environment', 'adapted'), 'policy': 'socket first; prefer reference grasps and task-space stages; solve again for current mounts', 'source_mount_center_m': np.mean([mount['default_root_pos'] for mount in mounts], axis=0).tolist(), 'socket_transfer': {key: transfer[key] for key in ('arm', 'grasp_sign', 'target_position_m', 'target_quaternion_wxyz')}, 'charger': {key: charger[key] for key in ('arm', 'socket_pair', 'grasp_sign', 'flip')}, 'lift_height_m': float(lift_height), 'clearance_height_m': float(points['raise_clear']['object_position_m'][2])}
