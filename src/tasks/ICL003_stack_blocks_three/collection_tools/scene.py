"""CPU-readable official layout provenance and shared Hard batch definition."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import os
import copy
import json
from pathlib import Path
import numpy as np
from core.common.asset_paths import asset_root, official_object_paths
from core.common.clutter_selection import build_task_clutter_pool, clutter_config_for_episode
from core.common.hard_lighting import build_hard_lighting_schedule
TASK_ID = 'ICL003_stack_blocks_three'
ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get('ROBODOJO_ROOT', str(ROOT / 'runtime/RoboDojo')))
POOL = ROOT / 'assets/clutter_pool.json'
RUNTIME_LAYOUT_POLICY = 'official_xy_assets_with_initial_table_z_repair_v1'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def load_layout(repo, index, variant=0):
    if not 0 <= index < 55 or variant not in (0, 1, 2):
        raise ValueError('Official layout index must be 0..54 and variant 0..2')
    path = asset_root(repo) / f'Eval_Layout/RoboDojo/arx_x5/{variant}/stack_blocks_{index}.json'
    raw = path.read_bytes()
    layout = _public_loads(raw)
    blocks = layout['Rigid']['block']
    if len(blocks) != 3 or {b['label'] for b in blocks} != {'block_0', 'block_1', 'block_2'}:
        raise ValueError('Expected the original official three-block layout')
    if not layout.get('Geometry', {}).get('camera_stand'):
        raise ValueError('Official layout is missing the camera stand')
    dimensions = {}
    for block in blocks:
        paths = official_object_paths(repo, 'block', block['category_idx'])
        metadata = _public_loads(paths['metadata'].read_text())
        dimensions[block['label']] = (np.asarray(metadata['geometry']['aligned_bbox']['extents']) * block['scale']).tolist()
    return (layout, dict(source=str(path), source_sha256=digest(raw), layout_index=index, variant=variant, dimensions_m=dimensions))

def prepare_runtime_layout(layout, dimensions, *, penetration_tolerance_m=0.001, clearance_m=0.0001):
    """Repair only materially embedded initial blocks, never source files/XY.

    Official block 00007 is 40 mm tall, but some saved layouts place its center
    near z=0.7803 m, rather than near z=0.785 m for the 0.765 m table surface.
    Every repair is explicit and occurs before creating the native scene.
    """
    from scipy.spatial.transform import Rotation
    runtime = copy.deepcopy(layout)
    table = runtime['Table']
    if not np.allclose(table['default_ori'], [1, 0, 0, 0]):
        raise ValueError('Table-Z repair requires the original axis-aligned table')
    top = float(table['default_pos'][2] + table['scale'][2] / 2)
    changes = []
    for item in runtime['Rigid']['block']:
        r = Rotation.from_quat(np.roll(item['default_ori'], -1)).as_matrix()
        half_height = float((np.abs(r) @ (np.asarray(dimensions[item['label']]) / 2))[2])
        bottom = float(item['default_pos'][2]) - half_height
        if top - bottom <= penetration_tolerance_m:
            continue
        original = list(item['default_pos'])
        item['default_pos'] = [original[0], original[1], top + half_height + clearance_m]
        changes.append(dict(label=item['label'], category_idx=item['category_idx'], original_position_m=original, runtime_position_m=list(item['default_pos']), original_table_overlap_m=top - bottom, raised_by_m=item['default_pos'][2] - original[2], initial_surface_clearance_m=clearance_m, reason='original saved pose intersects actual block/table geometry'))
    return (runtime, changes)

def placement(layout):
    table = layout['Table']
    center = np.asarray(table['default_pos'])
    size = np.asarray(table['scale'])
    if not np.allclose(table['default_ori'], [1, 0, 0, 0]):
        raise ValueError('Placement requires the original axis-aligned official table')
    xy = np.asarray([b['default_pos'][:2] for b in layout['Rigid']['block']])
    lo = np.minimum(xy.min(0) - 0.14, [-0.48, -0.6])
    hi = np.maximum(xy.max(0) + 0.14, [0.48, 0.12])
    return dict(table_bounds_xy=np.r_[center[:2] - size[:2] / 2, center[:2] + size[:2] / 2].tolist(), tabletop_z=float(center[2] + size[2] / 2), protected_regions=[np.r_[lo, hi].tolist()])

def config_for_slot(index):
    return clutter_config_for_episode(POOL, index, catalog_path=_public_path('${ROBODOJO_CLUTTER_CATALOG}'), max_placement_attempts=3000)

def prepare_pool():
    if POOL.exists():
        config_for_slot(0)
        return
    from core.common.clutter_selection import CURATED_CATALOG
    catalog = _public_loads(CURATED_CATALOG.read_text())
    exclusions = [a['id'] for a in catalog['assets'] if any((w in a['id'].lower() for w in ('block', 'cube', 'brick', 'dice')))]
    train = ['ballpoint_pen', 'eraser', 'key', 'screw', 'nut', 'socket', 'tape_roll', 'pear', 'mandarin', 'peach', 'onion', 'mineral_water_bottle', 'earbud_case', 'sealed_water_bottle', 'pink_cup']
    evaluation = ['scissors', 'screwdriver', 'perfume', 'shampoo', 'mouse', 'ballpoint_pen', 'eraser', 'key', 'screw', 'nut', 'socket', 'tape_roll', 'pear', 'peach', 'onion']
    pool = build_task_clutter_pool(TASK_ID, train_ids=train, eval_ids=evaluation, exclude_ids=exclusions, seed=3)
    POOL.parent.mkdir(parents=True, exist_ok=True)
    with POOL.open('x') as stream:
        json.dump(pool, stream, indent=2)

def sample_scene(seed, **kwargs):
    """Shared selection with largest-first perimeter packing and 4 cm clearance."""
    from core.common.hard_scene import sample_hard_scene
    plan = sample_hard_scene(seed, **{**kwargs, 'table_bounds_xy': [-4, -4, 4, 4], 'protected_regions': [[-0.01, -0.01, 0.01, 0.01]]})
    bounds = np.asarray(kwargs['table_bounds_xy'])
    regions = [np.asarray(r) for r in kwargs['protected_regions']]
    rng = np.random.default_rng(int(digest(f'{seed}:icl003_perimeter'.encode())[:16], 16))
    ordered = sorted(plan['distractors'], key=lambda p: p['footprint_radius_m'], reverse=True)
    for _ in range(100):
        placed = []
        for item in ordered:
            radius = item['footprint_radius_m']
            margin = radius + plan['config']['clearance_m']
            (low, high) = (bounds[:2] + margin, bounds[2:] - margin)
            points = rng.uniform(low, high, (3000, 2))
            valid = np.ones(len(points), dtype=bool)
            for box in regions:
                valid &= np.linalg.norm(points - np.clip(points, box[:2], box[2:]), axis=1) > margin
            for previous in placed:
                valid &= np.linalg.norm(points - np.asarray(previous['position_xyz_m'][:2]), axis=1) > radius + previous['footprint_radius_m'] + plan['config']['clearance_m']
            choices = points[valid]
            if not len(choices):
                break
            placed.append({**item, 'position_xyz_m': [*choices[0].tolist(), kwargs['tabletop_z']]})
        else:
            break
    else:
        raise ValueError('Cannot place all frozen-pool distractors outside the full arm corridor')
    plan.update(distractors=placed, placement_policy='icl003_full_arm_corridor_perimeter_v1')
    plan['placement'].update(table_bounds_xy=list(bounds), protected_regions=[r.tolist() for r in regions])
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = digest(json.dumps(plan, sort_keys=True).encode())
    return plan

def batch_plan(repo, batch_seed):
    plan = build_hard_lighting_schedule(batch_seed)
    plan.update(task_id=TASK_ID, task_name='stack_blocks', mode='hard_only', pool_sha256=digest(POOL.read_bytes()), official_task_config_sha256=digest((repo / 'task/RoboDojo/config/stack_blocks.yml').read_bytes()), robot_config_sha256=digest((repo / 'env_cfg/robot/dual_x5.yml').read_bytes()), layouts=[])
    for slot in range(75):
        (_, provenance) = load_layout(repo, slot % 55, slot // 55)
        plan['layouts'].append(dict(episode_index=slot, **provenance))
    return plan
