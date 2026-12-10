"""Reviewed dense, fully head-visible Hard placement for supported tasks.

Uses the shared frozen asset pools, lighting, materials and USD application.
Only the sampler is specialized: largest-first packing in the visible perimeter,
with the shared conservative circular footprints and 4 cm clearance retained.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict, replace
from itertools import product
import hashlib
import json
from pathlib import Path
import numpy as np
from core.common.clutter_selection import TASK_POOLS, clutter_config_for_episode
from core.common.distractor_assets import file_sha256
from core.common.hard_lighting import build_hard_lighting_schedule, hard_lighting_assignment
from core.common.hard_scene import POLICY_VERSION, sample_hard_scene
PLACEMENT_POLICY = 'head_complete_perimeter_adaptive_count_4cm_v2'
IMAGE_MARGIN = 0.02
TASKS = ('ICL011_plug_in_charger', 'ICL012_insert_tubes', 'ICL013_insert_key_turn', 'ICL035_fill_pen_holder')

def config_for_task(task, episode_index):
    if task == 'ICL013_insert_key_turn':
        from tasks.ICL013_insert_key_turn.collection_tools.expert import unified_assets
        if unified_assets.enabled():
            return unified_assets.config(episode_index)
    if task not in TASKS:
        raise ValueError(f'Unsupported task: {task}')
    config = clutter_config_for_episode(TASK_POOLS / (task + '.json'), episode_index, max_placement_attempts=2000)
    if task == 'ICL012_insert_tubes':
        config = replace(config, distractor_count=(3, 11), distractor_scale=(0.55, 0.85), catalog_path=str(Path(config.catalog_path).resolve(strict=True)))
    elif task in ('ICL011_plug_in_charger', 'ICL013_insert_key_turn'):
        config = replace(config, distractor_count=(5, 11))
    return config

def add_arguments(parser, *, batch=False):
    parser.add_argument('--hard', action='store_true', help='Shared Hard: 75 slots, train50/eval25, task-specific adaptive clutter')
    parser.add_argument('--hard-batch-seed', type=int, default=0)
    if not batch:
        parser.add_argument('--hard-episode-index', type=int)
        parser.add_argument('--hard-smoke-seconds', type=float, default=0.0, help='Record a startup check only; never an accepted expert episode')

def validate_arguments(parser, args, task):
    if args.hard:
        try:
            hard_lighting_assignment(args.hard_episode_index, args.hard_batch_seed)
            config_for_task(task, args.hard_episode_index)
        except (ValueError, OSError, TypeError) as exc:
            parser.error(str(exc))
    elif args.hard_episode_index is not None or args.hard_batch_seed or args.hard_smoke_seconds:
        parser.error('Hard slot, batch seed and smoke options require --hard')
    if not np.isfinite(args.hard_smoke_seconds) or not 0 <= args.hard_smoke_seconds <= 30:
        parser.error('--hard-smoke-seconds must be in 0..30')

def batch_plan(task, batch_seed):
    plan = build_hard_lighting_schedule(batch_seed)
    if task == 'ICL012_insert_tubes':
        plan.update(task_view_tolerance=dict(max_edge_overflow=0.04, minimum_visible_bbox_fraction=0.9), clutter_distribution_policy='adaptive_visible_free_space_v1', task_layout_policy='open_finger_clearance_visible_8cm_lift_v2')
    plan.update(task=task, scene_policy=POLICY_VERSION, placement_policy=PLACEMENT_POLICY, image_margin=IMAGE_MARGIN, clutter_pool=_public_loads((TASK_POOLS / (task + '.json')).read_text()), asset_partitions=[dict(slots=[0, 49], config=asdict(config_for_task(task, 0))), dict(slots=[50, 74], config=asdict(config_for_task(task, 50)))])
    plan['plan_sha256'] = digest(plan)
    return _public_loads(json.dumps(plan))

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def ensure_batch_plan(directory, task, batch_seed):
    expected = batch_plan(task, batch_seed)
    path = Path(directory) / 'hard_batch_plan.json'
    if path.exists():
        if _public_loads(path.read_text()) != expected:
            raise ValueError('Frozen Hard policy/pool/seed differs; use a new batch directory')
    else:
        with path.open('x') as stream:
            json.dump(expected, stream, indent=2)
            stream.write('\n')
    return expected

def head_rectangle(low, high, camera=None):
    from scipy.spatial.transform import Rotation
    if camera is None:
        from core.common.official_scene import DEFAULT_SCENE_PROFILE
        camera = DEFAULT_SCENE_PROFILE.camera
    points = np.asarray(list(product(*zip(low, high))))
    (w, x, y, z) = camera.quaternion_wxyz
    local = (points - np.asarray(camera.position)) @ Rotation.from_quat([x, y, z, w]).as_matrix()
    depth = -local[:, 2]
    if np.any(depth <= camera.clipping_range_m[0]) or np.any(depth >= camera.clipping_range_m[1]):
        raise ValueError('Object crosses the head camera clipping planes')
    uv = np.column_stack([0.5 + local[:, 0] / depth * camera.focal_length_mm / camera.horizontal_aperture_mm, 0.5 - local[:, 1] / depth * camera.focal_length_mm / camera.vertical_aperture_mm])
    return np.r_[uv.min(0), uv.max(0)]

def require_in_frame(rect, label, *, margin=IMAGE_MARGIN):
    rect = np.asarray(rect)
    if np.any(rect[:2] < margin) or np.any(rect[2:] > 1 - margin):
        raise ValueError(f'Object not completely inside main camera: {label}: {rect.tolist()}')

def require_t12_task_visible(rect, label):
    """Allow small projected-bound clipping, while rejecting substantial exit."""
    rect = np.asarray(rect, dtype=float)
    area = np.prod(np.maximum(0.0, rect[2:] - rect[:2]))
    visible = np.prod(np.maximum(0.0, np.minimum(rect[2:], 1.0) - np.maximum(rect[:2], 0.0)))
    if not np.all(np.isfinite(rect)) or area <= 0 or visible / area < 0.9 or np.any(rect[:2] < -0.04) or np.any(rect[2:] > 1.04):
        raise ValueError(f'T12 task substantially outside main camera: {label}: {rect.tolist()}')

def item_bounds(item):
    size = np.asarray(item['size_m'])
    a = np.radians(item['yaw_deg'])
    (c, s) = (np.cos(a), np.sin(a))
    extent = np.array([abs(c) * size[0] + abs(s) * size[1], abs(s) * size[0] + abs(c) * size[1], size[2]])
    low = np.asarray(item['position_xyz_m']) - np.r_[extent[:2] / 2, 0.0]
    return (low, low + extent)

def overlap_fraction(a, b):
    area = np.prod(np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
    return area / max(1e-12, min(np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2])))

def sample_scene(seed, *, task_bounds=(), camera=None, task=None, task_image_margin=None, require_both_image_halves=True, minimum_projection_cells=5, **kwargs):
    config = kwargs['config']
    bounds = np.asarray(kwargs['table_bounds_xy'])
    regions = [np.asarray(r) for r in kwargs['protected_regions']]
    target_rects = [head_rectangle(*b, camera) for b in task_bounds]
    for (i, rect) in enumerate(target_rects):
        if task == 'ICL012_insert_tubes':
            require_t12_task_visible(rect, f'task_{i}')
        else:
            require_in_frame(rect, f'task_{i}', margin=IMAGE_MARGIN if task_image_margin is None else task_image_margin)
    rng = np.random.default_rng(int(hashlib.sha256(f'{seed}:visible_perimeter_v1'.encode()).hexdigest()[:16], 16))
    accepted = None
    best_count = 0
    for count in range(config.distractor_count[1], config.distractor_count[0] - 1, -1):
        draft = sample_hard_scene(seed, **{**kwargs, 'config': replace(config, distractor_count=(count, count)), 'table_bounds_xy': [-3.0, -3.0, 3.0, 3.0], 'protected_regions': [[-0.01, -0.01, 0.01, 0.01]]})
        items = sorted(draft['distractors'], key=lambda p: p['footprint_radius_m'], reverse=True)
        for _ in range(48):
            (placed, rectangles) = ([], [])
            for item in items:
                radius = item['footprint_radius_m']
                margin = radius + config.clearance_m
                (low, high) = (bounds[:2] + margin, bounds[2:] - margin)
                if np.any(low >= high):
                    raise ValueError('Asset too large for actual table')
                candidates = rng.uniform(low, high, (2000, 2))
                valid = np.ones(len(candidates), dtype=bool)
                for box in regions:
                    valid &= np.linalg.norm(candidates - np.clip(candidates, box[:2], box[2:]), axis=1) > margin
                for other in placed:
                    valid &= np.linalg.norm(candidates - np.asarray(other['position_xyz_m'][:2]), axis=1) > radius + other['footprint_radius_m'] + config.clearance_m
                for center in candidates[valid]:
                    candidate = {**item, 'position_xyz_m': [*center.tolist(), float(kwargs['tabletop_z'])]}
                    rect = head_rectangle(*item_bounds(candidate), camera)
                    try:
                        require_in_frame(rect, item['asset']['id'])
                    except ValueError:
                        continue
                    if any((overlap_fraction(rect, r) > 0.12 for r in target_rects)):
                        continue
                    if any((overlap_fraction(rect, r) > 0.2 for r in rectangles)):
                        continue
                    placed.append(candidate)
                    rectangles.append(rect)
                    break
                else:
                    break
            best_count = max(best_count, len(placed))
            if len(placed) != len(items):
                continue
            centers = np.asarray([[(r[0] + r[2]) / 2, (r[1] + r[3]) / 2] for r in rectangles])
            occupied = set()
            for rect in rectangles:
                for gx in range(4):
                    for gy in range(3):
                        cell = np.asarray([gx / 4, gy / 3, (gx + 1) / 4, (gy + 1) / 3])
                        if overlap_fraction(rect, cell) > 0.05:
                            occupied.add((gx, gy))
            if task != 'ICL012_insert_tubes':
                if require_both_image_halves and (centers[:, 0].min() >= 0.5 or centers[:, 0].max() <= 0.5 or centers[:, 1].min() >= 0.5 or (centers[:, 1].max() <= 0.5)):
                    continue
                if len(occupied) < minimum_projection_cells:
                    continue
            accepted = (draft, placed, rectangles)
            break
        if accepted is not None:
            break
    if accepted is None:
        raise ValueError(f'Cannot fit a visually distributed clutter set: best={best_count}/{count}; assets=' + str([(i['asset']['id'], round(i['footprint_radius_m'], 3)) for i in items]))
    (plan, placed, rectangles) = accepted
    if task == 'ICL012_insert_tubes':
        plan['task_view_tolerance'] = dict(max_edge_overflow=0.04, minimum_visible_bbox_fraction=0.9)
    plan['placement']['table_bounds_xy'] = list(kwargs['table_bounds_xy'])
    plan['placement']['protected_regions'] = list(kwargs['protected_regions'])
    plan['config'] = asdict(config)
    plan.update(distractors=placed, placement_policy=PLACEMENT_POLICY, head_view_validation=dict(status='passed', method='complete_projected_AABBs', image_margin=IMAGE_MARGIN, task_bounds_world_m=[[np.asarray(v).tolist() for v in b] for b in task_bounds], distractors=[dict(id=p['asset']['id'], normalized_image_bounds=r.tolist()) for (p, r) in zip(placed, rectangles)]))
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = digest(plan)
    return plan

def rendered_bounds(stage, path, cache=None):
    """Bounds of visible geometry only; ignore malformed disabled colliders."""
    from pxr import Usd, UsdGeom
    cache = cache or UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
    transforms = UsdGeom.XformCache()
    values = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim) or 'collision' in str(prim.GetPath()).lower():
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == 'invisible' or image.ComputePurpose() == 'proxy':
            continue
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            if not points.size:
                continue
            points = (np.c_[points, np.ones(len(points))] @ np.asarray(transforms.GetLocalToWorldTransform(prim)))[:, :3]
            values.append((points.min(0), points.max(0)))
        else:
            bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not bound.IsEmpty():
                values.append((np.asarray(bound.GetMin()), np.asarray(bound.GetMax())))
    if not values:
        raise ValueError(f'Missing visible geometry: {path}')
    return (np.min([v[0] for v in values], axis=0), np.max([v[1] for v in values], axis=0))

def visible_mesh_points(stage, path, *, local=False):
    """Read visible vertices in world or object-root coordinates."""
    from pxr import Usd, UsdGeom
    transforms = UsdGeom.XformCache()
    values = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim) or 'collision' in str(prim.GetPath()).lower():
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == 'invisible' or image.ComputePurpose() not in ('default', 'render'):
            continue
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            if points.size:
                values.append((np.c_[points, np.ones(len(points))] @ np.asarray(transforms.GetLocalToWorldTransform(prim)))[:, :3])
    if not values:
        raise ValueError('Missing visible mesh for T12 view check: ' + path)
    points = np.concatenate(values)
    if local:
        root_transform = np.asarray(transforms.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
        local_points = np.c_[points, np.ones(len(points))] @ np.linalg.inv(root_transform)
        return local_points[:, :3]
    return points

def points_head_rectangle(points, camera):
    from scipy.spatial.transform import Rotation
    (w, x, y, z) = camera.quaternion_wxyz
    local = (points - np.asarray(camera.position)) @ Rotation.from_quat([x, y, z, w]).as_matrix()
    depth = -local[:, 2]
    if np.any(depth <= camera.clipping_range_m[0]) or np.any(depth >= camera.clipping_range_m[1]):
        raise ValueError('T12 object crosses camera clipping planes')
    uv = np.column_stack([0.5 + local[:, 0] / depth * camera.focal_length_mm / camera.horizontal_aperture_mm, 0.5 - local[:, 1] / depth * camera.focal_length_mm / camera.vertical_aperture_mm])
    return np.r_[uv.min(0), uv.max(0)]

def rendered_head_rectangle(stage, path, camera, pose=None):
    if pose is None:
        points = visible_mesh_points(stage, path)
    else:
        (position, rotation) = pose
        points = visible_mesh_points(stage, path, local=True) @ np.asarray(rotation).T + np.asarray(position)
    return points_head_rectangle(points, camera)

def scene_placement(env):
    from core.common.hard_scene_usd import world_bounds
    stage = env.scene_manager.stage
    (low, high) = world_bounds(stage, env.scene_manager._tables[0].prim_path)
    regions = [[-0.34, float(low[1]), 0.34, 0.08]]
    from core.common.native_x5 import robot_root
    for key in env.robot_manager.robot_key:
        root = robot_root(key, stage)
        for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8'):
            path = root + '/' + link
            if stage.GetPrimAtPath(path):
                (a, b) = world_bounds(stage, path)
                regions.append([a[0] - 0.04, a[1] - 0.04, b[0] + 0.04, b[1] + 0.04])
    objects = {}
    for kind in ('rigid', 'geometry'):
        for (name, obj) in env.scene_manager.get_objects(env_ids=[0], object_type=kind).items():
            label = str(obj.instance_config.get('label', name))
            if label == 'camera_stand' or obj.instance_config.get('category') == 'camera_stand' or '/camera_stand/' in obj.prim_path:
                continue
            objects[label] = obj
    task_bounds = []
    for obj in objects.values():
        (a, b) = rendered_bounds(stage, obj.prim_path)
        task_bounds.append((a, b))
        regions.append([a[0] - 0.07, a[1] - 0.07, b[0] + 0.07, b[1] + 0.07])
    if task_bounds:
        a = np.min([b[0] for b in task_bounds], axis=0)
        b = np.max([b[1] for b in task_bounds], axis=0)
        regions.append([a[0] - 0.1, a[1] - 0.1, b[0] + 0.1, b[1] + 0.1])
    return (dict(table_bounds_xy=np.r_[low[:2], high[:2]].tolist(), tabletop_z=float(high[2]), protected_regions=regions), task_bounds, objects)

def apply_scene(episode, task, visuals):
    from core.common.hard_scene import apply_hard_scene, clear_hard_scene, _hard_visual_metadata
    (args, env) = (episode.args, episode.native_env)
    (placement, task_bounds, objects) = scene_placement(env)
    (args.output_dir / 'hard_placement_preflight.json').write_text(json.dumps(dict(placement=placement, task_bounds_world_m=[[v.tolist() for v in b] for b in task_bounds], object_paths={name: obj.prim_path for (name, obj) in objects.items()}), indent=2) + '\n')
    frozen = args.output_dir.parent / 'hard_batch_plan.json'
    if frozen.exists() and _public_loads(frozen.read_text()) != batch_plan(task, args.hard_batch_seed):
        raise ValueError('Hard batch plan changed')
    camera = env._official_scene_profile.camera
    try:
        plan = apply_hard_scene(env, args.output_dir, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, config=config_for_task(task, args.hard_episode_index), scene_sampler=lambda seed, **kw: sample_scene(seed, task_bounds=task_bounds, camera=camera, task=task, **kw), **placement)
        from core.common.hard_scene_usd import world_bounds
        for item in plan['distractors']:
            require_in_frame(head_rectangle(*world_bounds(env.scene_manager.stage, item['prim_path']), camera), item['asset']['id'])
        plan['placement_policy'] = PLACEMENT_POLICY
        (args.output_dir / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
    except BaseException:
        clear_hard_scene(env)
        (args.output_dir / 'hard_scene.json').unlink(missing_ok=True)
        raise
    episode.result.update(dataset_split='hard', hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed, hard_scene=plan)
    episode.hard_guard = RuntimeGuard(episode, objects, plan, camera, task=task)
    episode.result['hard_runtime_validation'] = episode.hard_guard.report
    episode.hard_guard.check(check_view=True)
    return _hard_visual_metadata(visuals, plan)

class RuntimeGuard:
    """Reject conservative measured AABB intrusion at each physics sample.

    This intentionally rejects possible intersections; it is not an exact mesh
    collision test or a continuous collision certificate. Main-view bounds are
    checked for every rendered observation, including task objects in motion.
    T12 permits limited task-bound clipping; clutter remains fully in frame.
    """

    def __init__(self, episode, objects, plan, camera, task=None):
        self.task = task
        from core.common.native_x5 import robot_root
        (self.episode, self.camera, self.objects) = (episode, camera, objects)
        self.stage = episode.native_env.scene_manager.stage
        self.obstacles = [(p['asset']['id'], np.asarray(p['actual_bounds_world_m'])) for p in plan['distractors']]
        self.paths = [obj.prim_path for obj in objects.values()]
        for key in episode.manager.robot_key:
            root = robot_root(key, self.stage)
            self.paths += [root + '/' + link for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8', 'camera_base', 'camera') if self.stage.GetPrimAtPath(root + '/' + link)]
        from pxr import Usd, UsdGeom
        self.geometry = {}
        for path in self.paths:
            pieces = []
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
                name = str(prim.GetPath())
                if any((name == other or name.startswith(other + '/') for other in self.paths if other != path and other.startswith(path + '/'))):
                    continue
                if not prim.IsA(UsdGeom.Gprim) or 'collision' in name.lower():
                    continue
                image = UsdGeom.Imageable(prim)
                if image.ComputeVisibility() == 'invisible' or image.ComputePurpose() not in ('default', 'render'):
                    continue
                if prim.IsA(UsdGeom.Mesh):
                    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                    if not points.size:
                        continue
                    (a, b) = (points.min(0), points.max(0))
                else:
                    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeLocalBound(prim).ComputeAlignedRange()
                    if bound.IsEmpty():
                        continue
                    (a, b) = (np.asarray(bound.GetMin()), np.asarray(bound.GetMax()))
                    prim = prim.GetParent()
                corners = np.asarray(list(product(*zip(a, b))))
                pieces.append((prim, np.c_[corners, np.ones(8)]))
            if not pieces:
                raise ValueError('No visible geometry for Hard motion guard: ' + path)
            self.geometry[path] = pieces
        self.report = dict(status='pending', method='measured_usd_AABB_rejection_v1', checked_physics_steps=0, checked_view_frames=0, continuous_collision_certified=False)

    def check(self, *, check_view=False):
        from pxr import Usd, UsdGeom
        if self.report['status'] == 'failed':
            raise RuntimeError('Hard runtime guard already failed')
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        transforms = UsdGeom.XformCache()
        measured = {}

        def bounds(path):
            if path not in measured:
                points = np.concatenate([(corners @ np.asarray(transforms.GetLocalToWorldTransform(prim)))[:, :3] for (prim, corners) in self.geometry[path]])
                measured[path] = (points.min(0), points.max(0))
            return measured[path]
        try:
            for path in self.paths:
                (low, high) = bounds(path)
                for (name, (a, b)) in self.obstacles:
                    if np.all(np.minimum(high, b) - np.maximum(low, a) > 0):
                        raise ValueError(f'Clutter enters measured robot/task bounds: {name} / {path}')
            if check_view:
                for (name, obj) in self.objects.items():
                    (low, high) = bounds(obj.prim_path)
                    rect = head_rectangle(low, high, self.camera)
                    if self.task == 'ICL012_insert_tubes':
                        try:
                            require_t12_task_visible(rect, name)
                        except ValueError:
                            require_t12_task_visible(rendered_head_rectangle(self.stage, obj.prim_path, self.camera), name)
                            self.report['precise_view_rechecks'] = self.report.get('precise_view_rechecks', 0) + 1
                    else:
                        require_in_frame(rect, name, margin=0.0)
                self.report['checked_view_frames'] += 1
            self.report['checked_physics_steps'] += 1
            self.report['status'] = 'passed'
        except Exception as exc:
            self.report.update(status='failed', error=str(exc), step=getattr(self.episode, 'step_count', 0))
            raise

def _same_task_config(recorded, expected):
    """Compare every policy field, allowing only aliases of the same catalog."""
    if not isinstance(recorded, dict):
        return False
    (recorded, expected) = (dict(recorded), dict(expected))
    actual_path = recorded.get('catalog_path')
    expected_path = expected.get('catalog_path')
    if actual_path != expected_path:
        if not isinstance(actual_path, str) or not isinstance(expected_path, str):
            return False
        try:
            if not Path(actual_path).samefile(expected_path):
                return False
        except (OSError, ValueError):
            return False
        recorded['catalog_path'] = expected_path
    return recorded == expected

def validate_episode(directory, result, task, episode_index, batch_seed):
    directory = Path(directory)
    plan = _public_loads((directory / 'hard_scene.json').read_text())
    result_plan = _public_loads(json.dumps(result.get('hard_scene')))
    mismatches = []
    checks = (('dataset_split', result.get('dataset_split') == 'hard'), ('scene_manifest', plan == result_plan), ('scene_status', plan.get('status') == 'applied'), ('scene_policy', plan.get('policy_version') == POLICY_VERSION), ('placement_policy', plan.get('placement_policy') == PLACEMENT_POLICY), ('head_view', plan.get('head_view_validation', {}).get('status') == 'passed'), ('lighting_assignment', plan.get('lighting_generalization') == hard_lighting_assignment(episode_index, batch_seed)), ('episode_index', result.get('hard_episode_index') == episode_index), ('batch_seed', result.get('hard_batch_seed') == batch_seed), ('task_config', _same_task_config(plan.get('config'), _public_loads(json.dumps(asdict(config_for_task(task, episode_index)))))), ('runtime_guard', result.get('hard_runtime_validation', {}).get('status') == 'passed'), ('view_frame_count', result.get('hard_runtime_validation', {}).get('checked_view_frames', 0) >= result.get('video_frames', 1)))
    mismatches = [name for (name, passed) in checks if not passed]
    if mismatches:
        raise ValueError('Hard metadata mismatch: ' + ', '.join(mismatches))
    for (filename, key) in [('hard_scene_overrides.usda', 'overrides_sha256'), ('distractor_catalog.json', None)]:
        expected = plan[key] if key else plan['catalog']['sha256']
        if file_sha256(directory / filename) != expected:
            raise ValueError(f'Hard hash mismatch: {filename}')
    texture = plan['table'].get('texture_file')
    if texture and file_sha256(directory / texture) != plan['applied_table']['texture_sha256']:
        raise ValueError('Hard table texture hash mismatch')
    return plan
