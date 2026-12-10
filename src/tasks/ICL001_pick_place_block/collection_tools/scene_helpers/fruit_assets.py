"""Shared calibrated fruit dimensions and RoboDojo layout physics."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
FRUITS = {'grapes': {'category': 'ego2sim_fruit_grapes', 'extents_m': [0.062, 0.056, 0.076], 'mass_kg': 0.035}, 'pear': {'category': 'ego2sim_fruit_pear', 'extents_m': [0.06532125017573931, 0.06463781748819265, 0.1], 'mass_kg': 0.16128605186360842}, 'orange': {'category': 'ego2sim_fruit_mandarin', 'extents_m': [0.07118856769834017, 0.07104280777398762, 0.075], 'mass_kg': 0.1934239016869761}, 'peach': {'category': 'ego2sim_fruit_peach', 'extents_m': [0.075, 0.06393343285001009, 0.06724634658686865], 'mass_kg': 0.13294714415913647}, 'mango': {'category': 'ego2sim_fruit_mango', 'extents_m': [0.10000000000000002, 0.07075353951740074, 0.06254355939358307], 'mass_kg': 0.2078760817484232}}
FRUITS['grapes']['placement'] = {'orientation_wxyz': [0.7498310244668565, -0.6006894736798081, -0.07176191394544858, 0.26791009436776675], 'visual_bounds_m': [[-0.03220993144618339, -0.0379412161211671, -0.024580862187605045], [0.03103649358315306, 0.03802350358899847, 0.029487040327393917]], 'collision_bounds_m': [[-0.03220993144618339, -0.0379412161211671, -0.024580862187605045], [0.03103649358315306, 0.03802350358899847, 0.029487040327393917]], 'source_episode': 'episode_20261014_163258_656762337', 'basis': 'observed settled dynamic PhysX pose; rotated bounds from actual USD mesh vertices', 'initial_pose_gpu_verified': False}
CATEGORIES = {v['category']: name for (name, v) in FRUITS.items()}

def dimensions(category, scale=(1, 1, 1)):
    extents = FRUITS[CATEGORIES[category]]['extents_m'] if category in CATEGORIES else [0.05, 0.05, 0.05]
    return [a * b for (a, b) in zip(extents, scale)]

def placement_orientation(category):
    return list(FRUITS[CATEGORIES[category]].get('placement', {}).get('orientation_wxyz', [1, 0, 0, 0]))

def placement_bounds(category):
    placement = FRUITS[CATEGORIES[category]].get('placement')
    if placement:
        return placement['collision_bounds_m']
    size = dimensions(category)
    return [[-s / 2 for s in size], [s / 2 for s in size]]

def physics(category):
    return {'type': 'rigid', 'mass': FRUITS[CATEGORIES[category]]['mass_kg'], 'static_friction': 0.6, 'dynamic_friction': 0.5, 'restitution': 0.05}

def adapt_fruit_instance(category, item):
    orientation = placement_orientation(category)
    current = item.get('default_ori', [1, 0, 0, 0])
    if current not in ([1, 0, 0, 0], orientation):
        raise ValueError('Fruit contact adaptation requires the calibrated placement orientation')
    item['default_ori'] = orientation
    item['qpos'] = list(orientation)
    item['scale'] = [1.0, 1.0, 1.0]
    item['visual'] = {k: v for (k, v) in item.get('visual', {}).items() if k != 'color'}
    item['physics'] = physics(category)
    item['default_pos'][2] = 0.765 - placement_bounds(category)[0][2] + 0.002
    item['zlim'] = [item['default_pos'][2]] * 2
    item['rotate_rand'] = False

def robodojo_metadata(category, source):
    result = dict(source)
    extents = dimensions(category)
    vertices = list(itertools.product(*[(-s / 2, s / 2) for s in extents]))
    bbox = {'extents': extents, 'vertices': vertices}
    result['geometry'] = {'aligned_bbox': bbox, 'oriented_bbox': bbox}
    result['physics'] = physics(category)
    result['semantic_name'] = CATEGORIES[category]
    if 'placement' in FRUITS[CATEGORIES[category]]:
        result['placement'] = FRUITS[CATEGORIES[category]]['placement']
    return result

def release_height(category, scale=(1, 1, 1)):
    return max(0.1, dimensions(category, scale)[2] / 2 + 0.075)
X5_CLOSED_FINGER_GAP_M = 0.024896 + 0.0249 - 2 * 0.024494417
X5_MAX_OPENING_M = X5_CLOSED_FINGER_GAP_M + 2 * 0.044

def fruit_gripper_command(width_m):
    """Initial closure target from the X5 collision envelope; GPU calibration pending."""
    joint = (width_m - 0.004 - X5_CLOSED_FINGER_GAP_M) / 2
    return max(0.05, min(0.9, (joint + 0.01) / 0.054))
