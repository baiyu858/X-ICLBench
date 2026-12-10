"""T15 Hard task layouts; scene appearance and capture belong to shared_runtime."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.camera_stand import ensure_camera_stand
from core.common.task_hard import T15, T15_LAYOUT_POLICY, config_for_task, digest, head_rectangle, require_in_frame, sample_scene

def object_bounds(obj, spec):
    corners = np.asarray(list(product(*zip(spec['low_m'], spec['high_m']))))
    rotation = Rotation.from_quat(np.roll(obj['default_ori'], -1))
    points = rotation.apply(corners) + np.asarray(obj['default_pos'])
    return (points.min(0), points.max(0))

def randomize_scene(original, metadata, seed):
    """Sample XY and world yaw, retaining real geometry and support height.

    This is initial-scene generation only, never a runtime object-pose command.
    Camera/bounds screening does not claim cuRobo reachability or task success.
    """
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError('Hard layout seed must be an unsigned 32-bit integer')
    scene = ensure_camera_stand(original)
    objects = {o['label']: o for group in scene['Rigid'].values() for o in group}
    if set(objects) != {'target0', 'pen_holder'}:
        raise ValueError('T15 Hard requires one pen and one A cup')
    specs = {'target0': metadata['geometry']['pens']['target0'], 'pen_holder': metadata['geometry']['holder']}
    rng = np.random.default_rng(int(digest([T15_LAYOUT_POLICY, seed])[:16], 16))
    table = scene['Table']
    center = np.asarray(table['default_pos'][:2])
    half = np.asarray(table['scale'][:2]) / 2
    for attempt in range(1000):
        bounds = []
        for (label, obj) in objects.items():
            obj['default_pos'][:2] = rng.uniform([-0.22, -0.23], [0.22, -0.055]).tolist()
            yaw = Rotation.from_euler('z', rng.uniform(-180.0, 180.0), degrees=True)
            base = Rotation.from_quat(np.roll(next((o for group in original['Rigid'].values() for o in group if o['label'] == label))['default_ori'], -1))
            obj['default_ori'] = np.roll((yaw * base).as_quat(), 1).tolist()
            obj['xlim'] = [obj['default_pos'][0]] * 2
            obj['ylim'] = [obj['default_pos'][1]] * 2
            obj['qpos'] = list(obj['default_ori'])
            obj['rotate_deg'] = 0
            obj['rotate_rand'] = False
            bounds.append(object_bounds(obj, specs[label]))
        if any((np.any(low[:2] < center - half + 0.04) or np.any(high[:2] > center + half - 0.04) for (low, high) in bounds)):
            continue
        (a, b) = bounds
        separation = np.maximum(0.0, np.maximum(a[0][:2] - b[1][:2], b[0][:2] - a[1][:2]))
        if np.linalg.norm(separation) < 0.055:
            continue
        if np.linalg.norm(np.subtract(objects['target0']['default_pos'][:2], objects['pen_holder']['default_pos'][:2])) > 0.3:
            continue
        try:
            for (label, box) in zip(objects, bounds):
                require_in_frame(head_rectangle(*box), label)
        except ValueError:
            continue
        break
    else:
        raise ValueError('Cannot sample a separated, fully visible T15 task layout')
    return (scene, dict(policy=T15_LAYOUT_POLICY, seed=seed, candidate_attempts=attempt + 1, layout_sha256=digest(scene), tabletop_edge_clearance_m=0.04, initial_task_AABB_clearance_m=0.055, maximum_center_distance_m=0.3, planning_verified=False, physical_success=False, object_bounds_world_m=[[v.tolist() for v in box] for box in bounds]))

def prepare_hard_episode(output, seed):
    from t15_spatial_scene import prepare_spatial_episode
    return prepare_spatial_episode(seed, output)

def prepare_scene_plan(scene, metadata, seed, episode_index, batch_seed, output):
    """Offline preflight only; never writes an applied hard_scene.json."""
    objects = [o for group in scene['Rigid'].values() for o in group]
    specs = {'target0': metadata['geometry']['pens']['target0'], 'pen_holder': metadata['geometry']['holder']}
    bounds = [object_bounds(obj, specs[obj['label']]) for obj in objects]
    table = scene['Table']
    low = np.asarray(table['default_pos']) - np.asarray(table['scale']) / 2
    high = np.asarray(table['default_pos']) + np.asarray(table['scale']) / 2
    regions = [[-0.34, float(low[1]), 0.34, 0.08]]
    regions += [[a[0] - 0.07, a[1] - 0.07, b[0] + 0.07, b[1] + 0.07] for (a, b) in bounds]
    (a, b) = (np.min([v[0] for v in bounds], axis=0), np.max([v[1] for v in bounds], axis=0))
    regions += [[a[0] - 0.1, a[1] - 0.1, b[0] + 0.1, b[1] + 0.1]]
    plan = sample_scene(seed, task=T15, task_bounds=bounds, episode_index=episode_index, batch_seed=batch_seed, table_bounds_xy=np.r_[low[:2], high[:2]].tolist(), tabletop_z=float(high[2]), protected_regions=regions, light_paths=['/World/OfflinePreflightLight'], config=config_for_task(T15, episode_index))
    (Path(output) / 'hard_scene_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan

def validate_camera_stand(env):
    from core.common.task_hard import rendered_bounds
    objects = env.scene_manager.get_objects(env_ids=[0], object_type='geometry')
    stands = [o for o in objects.values() if o.instance_config.get('category') == 'camera_stand' or o.instance_config.get('label') == 'camera_stand']
    if len(stands) != 1:
        raise ValueError('T15 Hard requires one loaded official camera stand')
    (low, high) = rendered_bounds(env.scene_manager.stage, stands[0].prim_path)
    return dict(status='passed', prim_path=stands[0].prim_path, visible_geometry_bounds_world_m=[low.tolist(), high.tolist()])
