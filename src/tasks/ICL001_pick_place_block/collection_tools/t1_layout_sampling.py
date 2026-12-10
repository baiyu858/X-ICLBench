"""Seeded T01 fruit or red-cube layouts with table bounds, separation and IK checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import sys as _shared_sys
from pathlib import Path as _SharedPath
_shared_sys.path.insert(0, str(_SharedPath(__file__).resolve().parents[3]))
from copy import deepcopy
import itertools
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scene_helpers.pick_place_t12_scene import adapt_layout, load_profile
from scene_helpers.fruit_assets import FRUITS, CATEGORIES, dimensions, release_height, X5_MAX_OPENING_M, placement_bounds
from oracle.embodiment import GRIPPER_CENTER_IN_LINK6_M
from oracle.grasp_planner import generate_cube_top_grasps, link6_position_for_gripper_center
ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {'enabled': True, 'object_xy_m': [0.045, 0.035], 'plate_xy_m': [0.025, 0.025], 'mirror_sides': True, 'max_attempts': 64, 'clearance_m': 0.025}

def load_position_config(path=None):
    data = _public_loads(Path(path or ROOT / 'randomization.json').read_text())
    cfg = {**DEFAULTS, **data.get('positions', {})}
    if set(cfg) - set(DEFAULTS):
        raise ValueError('Unknown T01 position randomization options')
    for key in ('object_xy_m', 'plate_xy_m'):
        values = np.asarray(cfg[key], float)
        if values.shape != (2,) or not np.isfinite(values).all() or (values < 0).any() or (values > 0.07).any():
            raise ValueError(f'{key} requires two offsets between 0 and .07 m')
    if type(cfg['enabled']) is not bool or type(cfg['mirror_sides']) is not bool:
        raise ValueError('position switches must be boolean')
    if type(cfg['max_attempts']) is not int or not 1 <= cfg['max_attempts'] <= 512:
        raise ValueError('max_attempts must be from 1 to 512')
    if not isinstance(cfg['clearance_m'], (int, float)) or not 0.01 <= cfg['clearance_m'] <= 0.06:
        raise ValueError('clearance_m must be from .01 to .06 m')
    return cfg

def fixed_target(layout):
    result = adapt_layout(layout)
    items = [(category, item) for (category, instances) in result['Rigid'].items() for item in instances]
    targets = [item for (_, item) in items if item.get('label') == 'target']
    reds = [item for (category, item) in items if category == 'small_cube' and item.get('visual', {}).get('color', [0, 0, 0])[0] > 0.8 and (max(item['visual']['color'][1:]) < 0.2)]
    plates = [item for (category, item) in items if category == 'bowl' and item.get('label') == 'green_plate' and (item.get('category_idx') == 15)]
    if len(reds) != 1 or len(targets) != 1 or len(plates) != 1:
        raise ValueError('T01 requires exactly one red cube, one target and green bowl/00015')
    red = reds[0]
    if red is not targets[0]:
        (targets[0]['label'], red['label']) = (red['label'], 'target')
    red['visual']['color'] = [0.95, 0.035, 0.025]
    red['default_ori'] = [1.0, 0.0, 0.0, 0.0]
    plates[0]['visual'] = {**plates[0].get('visual', {}), 'color': [0.04, 0.78, 0.16]}
    return result

def footprint(category, item, robodojo_root):
    from core.common.asset_paths import asset_root
    if category == 'small_cube':
        return np.array([0.05, 0.05]) / 2
    if category == 'bowl':
        return np.array([0.16, 0.16]) / 2
    if category in CATEGORIES:
        (low, high) = placement_bounds(category)
        return np.maximum(np.abs(low[:2]), np.abs(high[:2])) * np.asarray(item['scale'][:2])
    fruit = {'ego2sim_fruit_mandarin': 'orange', 'ego2sim_fruit_grapes': 'grapes'}.get(category, category.removeprefix('ego2sim_fruit_'))
    local = ROOT / 'assets/sources/grapes/metadata.json' if fruit == 'grapes' else ROOT / 'assets/usd_bundle/assets' / fruit / 'metadata.json'
    if local.is_file():
        meta = _public_loads(local.read_text())
        extents = meta.get('visual_extents_m', meta.get('geometry', {}).get('aligned_bbox', {}).get('extents'))
    else:
        meta = _public_loads((asset_root(Path(robodojo_root)) / 'Object/RoboDojo/Rigid' / category / f"{item['category_idx']:05d}" / 'metadata.json').read_text())
        extents = meta['geometry']['aligned_bbox']['extents']
    return np.asarray(extents[:2]) * np.asarray(item['scale'][:2]) / 2

def reachable_candidates(layout, robodojo_root):
    from core.common.asset_paths import asset_root
    path = _PublicPath(_public_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime/x5_kinematics.py'))
    spec = importlib.util.spec_from_file_location('t01_t12_kinematics', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    items = [item for instances in layout['Rigid'].values() for item in instances]
    (category, target) = next(((c, item) for (c, instances) in layout['Rigid'].items() for item in instances if item['label'] == 'target'))
    extents = dimensions(category, target['scale']) if category in CATEGORIES else [0.05] * 3
    plate = next((item for item in items if item['label'] == 'green_plate'))['default_pos']
    arm = 'left' if target['default_pos'][0] < 0 else 'right'
    (_, mounts) = load_profile()
    mount = mounts[0 if arm == 'left' else 1]
    kine = module.X5Kinematics(asset_root(Path(robodojo_root)) / 'Robots/x5/X5A.urdf', mount['default_root_pos'], mount['default_root_rot'])
    offset = GRIPPER_CENTER_IN_LINK6_M
    candidates = generate_cube_top_grasps(target_pose_xyz_wxyz=target['default_pos'] + target['default_ori'], neighbor_xy=[item['default_pos'][:2] for item in items if item['label'].startswith('distractor_')], target_size_m=min(extents[:2]), target_extents_xy_m=extents[:2] if category in CATEGORIES else None, max_opening_m=X5_MAX_OPENING_M if category in CATEGORIES else None, gripper_center_in_link6_m=offset, pregrasp_height_m=0.1, grasp_height_m=0, lift_height_m=0.12)
    for candidate in candidates:
        rot = Rotation.from_quat(np.roll(candidate.orientation_wxyz, -1)).as_matrix()
        high = max(target['default_pos'][2] + 0.12, plate[2] + max(0.14, release_height(category)))
        points = [candidate.pregrasp_xyz, candidate.grasp_xyz, candidate.lift_xyz, link6_position_for_gripper_center([plate[0], plate[1], high], candidate.orientation_wxyz, offset), link6_position_for_gripper_center([plate[0], plate[1], plate[2] + release_height(category)], candidate.orientation_wxyz, offset)]
        q = np.zeros(6)
        try:
            for point in points:
                q = kine.solve(np.asarray(point), rot, q)
            return {'arm': arm, 'candidate': candidate.candidate_id, 'endpoint_ik_passed': True, 'collision_free_path_verified': False, 'physical_pick_place_verified': False}
        except RuntimeError:
            continue
    return None

def objects_in_frame(objects, robodojo_root):
    (profile, _) = load_profile()
    camera = profile['camera']
    rotation = Rotation.from_quat(np.roll(camera['quaternion_wxyz'], -1)).as_matrix()
    (width, height) = camera['resolution']
    fx = width * camera['focal_length_mm'] / profile['horizontal_aperture_mm']
    fy = height * camera['focal_length_mm'] / profile['vertical_aperture_mm']
    for (category, item) in objects:
        half_xy = footprint(category, item, robodojo_root)
        half_z = dimensions(category, item['scale'])[2] / 2 if category in CATEGORIES else 0.03
        half = np.array([*half_xy, half_z])
        center = np.asarray(item['default_pos'])
        if category in CATEGORIES:
            (low, high) = np.asarray(placement_bounds(category)) * np.asarray(item['scale'])
            corners = np.array(list(itertools.product(*zip(center + low, center + high))))
        else:
            corners = np.array(list(itertools.product(*zip(center - half, center + half))))
        local = (corners - camera['position']) @ rotation
        depth = -local[:, 2]
        if (depth <= 0.03).any():
            return False
        pixels = np.c_[fx * local[:, 0] / depth + width / 2, -fy * local[:, 1] / depth + height / 2]
        if (pixels < 2).any() or (pixels >= [width - 2, height - 2]).any():
            return False
    return True

def sample_layout(seed, template, config, robodojo_root, *, check_ik=True):
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    base = fixed_target(template)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2101]))
    for attempt in range(config['max_attempts']):
        layout = deepcopy(base)
        objects = [(c, i) for (c, instances) in layout['Rigid'].items() for i in instances]
        mirror = config['enabled'] and config['mirror_sides'] and bool(rng.integers(2))
        boxes = []
        for (category, item) in objects:
            pos = np.array(item['default_pos'], float)
            if mirror:
                pos[0] *= -1
            if config['enabled']:
                jitter = config['plate_xy_m'] if item['label'] == 'green_plate' else config['object_xy_m']
                pos[:2] += rng.uniform(-np.asarray(jitter), jitter)
            half = footprint(category, item, robodojo_root)
            if (np.abs(pos[:2]) + half > [0.45, 0.305]).any():
                break
            item['default_pos'] = pos.tolist()
            for (axis, key) in enumerate(('xlim', 'ylim', 'zlim')):
                item[key] = [float(pos[axis]), float(pos[axis])]
            boxes.append((pos[:2], half))
        else:
            if any((np.all(np.abs(p1 - p2) < h1 + h2 + config['clearance_m']) for (j, (p1, h1)) in enumerate(boxes) for (p2, h2) in boxes[j + 1:])):
                continue
            if not objects_in_frame(objects, robodojo_root):
                continue
            ik = reachable_candidates(layout, robodojo_root) if check_ik else {'endpoint_ik_passed': False}
            if ik is None:
                continue
            c = next((c for (c, i) in objects if i['label'] == 'target'))
            return (layout, {'seed': seed, 'attempt': attempt + 1, 'mirror_sides': mirror, 'task': 'pick_red_cube_place_in_green_plate', 'target_category': c, 'instruction': 'Pick up the red block and place it in the green plate.', 'positions': config, 'checks': ik, 'objects': {i['label']: i['default_pos'] for (_, i) in objects}})
    raise RuntimeError(f"No valid T01 layout after {config['max_attempts']} attempts (seed={seed})")

def distractor_template(template):
    """Red cube target, green plate, and all five fruits as distractors."""
    layout = fixed_target(template)
    target = deepcopy(next((i for instances in layout['Rigid'].values() for i in instances if i['label'] == 'target')))
    plate = deepcopy(layout['Rigid']['bowl'][0])
    target['default_pos'][:2] = [0.21, -0.025]
    plate['default_pos'][:2] = [0.0, -0.17]
    layout['Rigid'] = {'bowl': [plate], 'small_cube': [target]}
    sites = [(-0.31, -0.17), (-0.25, 0.075), (-0.075, 0.12), (0.3, 0.15), (0.1, 0.18)]
    for (index, (name, site)) in enumerate(zip(FRUITS, sites)):
        category = FRUITS[name]['category']
        item = deepcopy(target)
        item.update(category=category, category_idx=0, label=f'distractor_{index}', scale=[1.0, 1.0, 1.0], visual={}, default_ori=[1.0, 0.0, 0.0, 0.0])
        item['default_pos'][:2] = site
        layout['Rigid'][category] = [item]
    return adapt_layout(layout)
