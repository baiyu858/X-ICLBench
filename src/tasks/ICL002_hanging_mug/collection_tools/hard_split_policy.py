"""T02 Hard: 50 real-aligned training layouts and 25 seeded evaluation layouts."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
TRAIN_IDS = tuple(range(50))
EVAL_IDS = tuple(range(50, 75))
TABLE_BOUNDS = np.array([-0.68, -0.58, 0.68, 0.48])
CLEARANCE = 0.015

def partition_for(index):
    if type(index) is not int or not 0 <= index < 75:
        raise ValueError('T02 source session must be in [0,74]')
    return 'train' if index < 50 else 'eval'

@lru_cache(maxsize=16)
def lighting_schedule(batch_seed=0):
    from core.common.hard_lighting import build_partitioned_hard_lighting_schedule
    return build_partitioned_hard_lighting_schedule({'train': 50, 'eval': 25}, batch_seed)

def apply_lighting(data, batch_seed=0):
    from core.common.hard_lighting import sample_colored_fill_light
    index = int(data['session'].split('_')[-1])
    assignment = lighting_schedule(batch_seed)['assignments'][index]
    data['lighting_generalization'] = sample_colored_fill_light(assignment, batch_seed * 75 + index)

def _rotation(obj):
    return Rotation.from_quat(np.roll(obj['quaternion_wxyz'], -1))

@lru_cache(maxsize=128)
def _vertices(path, modified):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(path)
    cache = UsdGeom.XformCache()
    points = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or 'collision' in str(prim.GetPath()).lower() or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        mesh = UsdGeom.Mesh(prim)
        p = np.asarray(mesh.GetPointsAttr().Get(), float)
        mat = np.asarray(cache.GetLocalToWorldTransform(prim))
        points.append((np.c_[p, np.ones(len(p))] @ mat)[:, :3])
    if not points:
        raise ValueError('No visible geometry: ' + path)
    points = np.concatenate(points)
    return points[ConvexHull(points, qhull_options='QJ').vertices]

def bounds(obj, root):
    path = (Path(root) / obj['asset_path']).resolve()
    p = _vertices(str(path), path.stat().st_mtime_ns)
    world = p * np.array(obj['scale_xyz']) @ _rotation(obj).as_matrix().T + obj['position_m']
    return np.r_[world[:, :2].min(0), world[:, :2].max(0)]

def overlap(a, b, gap=CLEARANCE):
    (a, b) = (np.asarray(a), np.asarray(b))
    return bool(np.all(a[:2] < b[2:] + gap) and np.all(b[:2] < a[2:] + gap))

def inside(box):
    return bool(np.all(np.asarray(box)[:2] >= TABLE_BOUNDS[:2]) and np.all(np.asarray(box)[2:] <= TABLE_BOUNDS[2:]))

def _place(obj, rng, root, occupied, region, yaw_range=(-180.0, 180.0)):
    from t02_camera_layout import pixel_to_plane, object_view, MARGIN_PX
    from core.common.official_environment import DEFAULT_CAMERA_PROFILE
    old = deepcopy(obj)
    (width, height) = DEFAULT_CAMERA_PROFILE.resolution
    for _ in range(10000):
        pixel = rng.uniform([MARGIN_PX, MARGIN_PX], [width - MARGIN_PX, height - MARGIN_PX])
        point = pixel_to_plane(pixel, old['position_m'][2])[0]
        if not (np.all(point[:2] >= region[:2]) and np.all(point[:2] <= region[2:])):
            continue
        obj['position_m'] = point.tolist()
        rot = Rotation.from_euler('z', float(rng.uniform(*yaw_range)), degrees=True) * _rotation(old)
        obj['quaternion_wxyz'] = np.roll(rot.as_quat(), 1).tolist()
        box = bounds(obj, root)
        if inside(box) and (not any((overlap(box, b) for b in occupied))) and object_view(obj, root)['passed']:
            return box
    raise ValueError('No feasible evaluation placement for ' + obj['instance_id'])

def _transform_goal(data, old, new):
    delta = _rotation(new) * _rotation(old).inv()

    def point(value):
        return (delta.apply(np.array(value) - old['position_m']) + new['position_m']).tolist()
    goal = data['task_goal']
    if old['role'] == 'fixture':
        for hook in goal['available_hooks_world']:
            hook['position_m'] = point(hook['position_m'])
            q = delta * Rotation.from_quat(np.roll(hook['quaternion_wxyz'], -1))
            hook['quaternion_wxyz'] = np.roll(q.as_quat(), 1).tolist()
        hook = max(goal['available_hooks_world'], key=lambda h: (h['position_m'][2], h['index']))
        goal['designated_hook_index'] = hook['index']
        goal['reason'] = 'Highest transformed native hook; task goal retained in randomized evaluation layout.'
    else:
        handle = goal['mug_handle_geometry_world']
        handle['center_m'] = point(handle['center_m'])
        handle['hole_boundary_m'] = [point(p) for p in handle['hole_boundary_m']]

def apply_split(data, reference, catalog, root, batch_seed=0):
    original = deepcopy(data)
    for retry in range(32):
        data.clear()
        data.update(deepcopy(original))
        try:
            _apply_split(data, reference, catalog, root, batch_seed + retry * 1000)
        except ValueError as exc:
            if not str(exc).startswith('No feasible evaluation placement'):
                raise
            continue
        apply_lighting(data, batch_seed)
        data['layout_policy']['placement_retry'] = retry
        return
    raise ValueError('No camera-visible packing after 32 layouts: ' + data['session'])

def _apply_split(data, reference, catalog, root, batch_seed=0):
    """Mutate a complete semantic layout; never mutate the real-reference source."""
    index = int(data['session'].split('_')[-1])
    split = partition_for(index)
    data['dataset_split'] = split
    data['source']['layout_matches_real'] = split == 'train'
    data['split_policy_version'] = 't02_hard_main_camera_train50_eval25_v2'
    apply_lighting(data, batch_seed)
    if split == 'train':
        original = {o['instance_id']: o for o in reference['objects']}
        assert set(original) == {o['instance_id'] for o in data['objects']}
        for obj in data['objects']:
            old = original[obj['instance_id']]
            obj['position_m'][:2] = old['position_m'][:2]
            obj['quaternion_wxyz'] = deepcopy(old['quaternion_wxyz'])
            if obj['role'] != 'distractor':
                obj['position_m'] = deepcopy(old['position_m'])
                obj['scale_xyz'] = deepcopy(old['scale_xyz'])
            obj['random_addition'] = False
        data['layout_policy'] = dict(mode='real_aligned', randomized=False, random_additions=0, preserve_reference_inventory=True, preserve_reference_xy_and_yaw=False, preserve_reference_image_relations=True, preserve_reference_yaw=True, support_height_adjustment_m=0.001, appearance_generalization_independent=True)
        from t02_camera_layout import align_reference_view
        align_reference_view(data, reference, root)
        data['source']['layout_matches_real'] = False
        data['source']['main_camera_image_relations_match_reference'] = True
        return
    seed = int.from_bytes(hashlib.sha256(f't02_eval_main_camera_layout_v2:{batch_seed}:{index}'.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    natives = [o for o in data['objects'] if o['role'] != 'distractor']
    occupied = []
    for obj in sorted(natives, key=lambda o: o['role'] != 'fixture'):
        old = deepcopy(obj)
        box = _place(obj, rng, root, occupied, [-0.33, -0.22, 0.33, 0.16])
        if occupied:
            assert not overlap(box, occupied[0])
        occupied.append(box)
        _transform_goal(data, old, obj)
    native_bounds = np.array(occupied)
    corridor = np.r_[native_bounds[:, :2].min(0) - 0.07, native_bounds[:, 2:].max(0) + 0.07]
    clutter = [o for o in data['objects'] if o['role'] == 'distractor']
    for obj in clutter:
        _place(obj, rng, root, occupied + [corridor], TABLE_BOUNDS)
        occupied.append(bounds(obj, root))
        obj['random_addition'] = False
    unique = {}
    for entry in catalog.values():
        if not entry.get('alias_of'):
            unique[entry['path']] = entry
    existing = {(Path(root) / o['asset_path']).resolve() for o in clutter}
    eligible = [e for e in unique.values() if Path(e['resolved_path']).resolve() not in existing]
    count = int(rng.integers(2, 6))
    for (number, entry) in enumerate(rng.choice(eligible, size=count, replace=False)):
        key = entry['id'].removeprefix('t02_')
        scale = [float(rng.uniform(0.8, 1.15))] * 3
        if entry['provenance']['semantic_category'] == 'pink_test_tube':
            scale = [1.0, 1.0, 1.0]
        obj = dict(instance_id=f'eval_extra_{number:03d}', asset_id=key, role='distractor', asset_path=os.path.relpath(entry['resolved_path'], root), position_m=[0.0, 0.0, 0.766], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0], scale_xyz=scale, semantic_category=entry['provenance']['semantic_category'], label_zh=entry['provenance']['label_zh'], representation='complete_semantic_substitute', visual_representation='complete_mesh', collision_representation='per_component_convex_hulls', complete_geometry_available=True, source_model=entry['provenance'], random_addition=True)
        _place(obj, rng, root, occupied + [corridor], TABLE_BOUNDS)
        occupied.append(bounds(obj, root))
        data['objects'].append(obj)
    from core.common.table_appearance import HARD_TABLE_STYLES
    style = str(rng.choice(HARD_TABLE_STYLES))
    data['table']['style'] = style
    data['table']['texture_path'] = str(Path(data['table']['texture_path']).with_name(style + '.png'))
    data['expected_object_count'] = len(data['objects'])
    data['layout_policy'] = dict(mode='seeded_evaluation_random', randomized=True, seed=seed, batch_seed=batch_seed, random_additions=count, table_bounds_xy=TABLE_BOUNDS.tolist(), initial_aabb_nonoverlap=True, minimum_clearance_m=CLEARANCE, protected_task_corridor_xy=corridor.tolist(), task_goal_preserved=True, robot_reachability_verified=False, physics_settling_verified=False)
    data['validation'].update(planning_ready=False, collision_free=False, initial_object_aabb_nonoverlap=True, robot_feasibility_requires_validation=True)
    from t02_camera_layout import validate_view
    data['main_camera_validation'] = validate_view(data, root)
    if not data['main_camera_validation']['passed']:
        raise ValueError('Incomplete main-camera view')
    data['layout_policy'].update(sampling_frame='main_camera_image', full_mesh_in_main_camera=True)

def policy_manifest():
    return dict(schema_version='t02_hard_main_camera_train_eval_policy_v2', total=75, assignment_status='configured', train=dict(count=50, sessions=[f'session_{i:03d}' for i in TRAIN_IDS], layout_source='matched_real_first_frame_rgbd', randomize_task_layout=False, add_random_distractors=False, preserve_reference_inventory=True, preserve_reference_xy_and_yaw=False, preserve_reference_image_relations=True, preserve_reference_yaw=True, layout_frame='main_camera_image'), evaluation=dict(count=25, sessions=[f'session_{i:03d}' for i in EVAL_IDS], layout_source='seeded_random_layout', randomize_task_layout=True, random_extra_distractors=[2, 5], preserve_task_goal=True, initial_aabb_nonoverlap=True, robot_feasibility_requires_validation=True, sampling_frame='main_camera_image', full_mesh_in_main_camera=True), lighting_scope='both_partitions', lighting=lighting_schedule(), notes=['Training and evaluation source session IDs are disjoint.', 'Native task execution and robot reachability are not established by offline layout generation.'])

def write_dataset_manifests(root):
    """Materialize disjoint source-ID manifests used by both collection and evaluation."""
    root = Path(root)

    def write(path, value):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        tmp.replace(path)
    records = []
    for i in range(75):
        name = f'session_{i:03d}'
        data = _public_loads((root / f'layouts/{name}.json').read_text())
        assert data['dataset_split'] == partition_for(i)
        records.append(dict(session=name, dataset_split=data['dataset_split'], json=f'layouts/{name}.json', usd=f'scenes/{name}.usda', native_task_json=f'native_task_layouts/{name}.json', object_count=len(data['objects']), layout_mode=data['layout_policy']['mode'], random_additions=data['layout_policy']['random_additions'], lighting=data['lighting_generalization']['color_name']))
    for split in ('train', 'eval'):
        selected = [r for r in records if r['dataset_split'] == split]
        write(root / f'{split}_manifest.json', dict(dataset_split=split, count=len(selected), sessions=[r['session'] for r in selected], layouts=selected))
    write(root / 'split_policy.json', policy_manifest())
    write(root / 'lighting_schedule.json', lighting_schedule())
    index = _public_loads((root / 'index.json').read_text())
    index.update(dataset_split_counts=dict(train=50, eval=25), split_policy='split_policy.json', train_manifest='train_manifest.json', eval_manifest='eval_manifest.json', layouts=records, planning_tested=False)
    write(root / 'index.json', index)
