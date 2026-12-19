"""Place shared Hard distractors within the head camera's field of view.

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
PLACEMENT_POLICY = 'head_complete_perimeter_arm_corridor_4cm_v1'
IMAGE_MARGIN = 0.02
PLANNER_CLUTTER_TASKS = (
    'ICL014_fasten_screws',
    'ICL015_build_tower_precision',
    'ICL020_press_button_sequence',
)
TASKS = (
    'ICL011_plug_in_charger',
    'ICL012_insert_tubes',
    'ICL035_fill_pen_holder',
    *PLANNER_CLUTTER_TASKS,
)
T15 = 'ICL035_fill_pen_holder'
T15_LAYOUT_POLICY = 't15_random_pen_cup_xy_yaw_v1'
T15_PLACEMENT_POLICY = 't15_visible_richness_perimeter_4cm_v1'
T15_RICHNESS = dict(min_union_area=0.08, min_horizontal_span=0.65, min_vertical_span=0.22, left_center_max=0.4, right_center_min=0.6)

def placement_policy(task):
    return T15_PLACEMENT_POLICY if task == T15 else PLACEMENT_POLICY

def config_for_task(task, episode_index):
    if task not in TASKS:
        raise ValueError(f'Unsupported task: {task}')
    config = clutter_config_for_episode(TASK_POOLS / (task + '.json'), episode_index, catalog_path=_public_path('${ROBODOJO_CLUTTER_CATALOG}'), max_placement_attempts=2000)
    return replace(config, distractor_count=(1, len(config.distractor_asset_ids))) if task == T15 else config

def add_arguments(parser, *, batch=False):
    parser.add_argument('--hard', action='store_true', help='Shared Hard: 75 slots, train50/eval25; task-specific clutter policy')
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
    plan.update(task=task, scene_policy=POLICY_VERSION, placement_policy=placement_policy(task), image_margin=IMAGE_MARGIN, clutter_pool=_public_loads((TASK_POOLS / (task + '.json')).read_text()), asset_partitions=[dict(slots=[0, 49], config=asdict(config_for_task(task, 0))), dict(slots=[50, 74], config=asdict(config_for_task(task, 50)))])
    if task == T15:
        plan.update(task_layout_policy=T15_LAYOUT_POLICY, visual_richness_policy=T15_RICHNESS)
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

def richness_report(rectangles):
    """Exact union of projected AABB rectangles; a composition proxy, not masks."""
    rects = np.asarray(rectangles, dtype=float).reshape(-1, 4)
    if not len(rects) or not np.isfinite(rects).all() or np.any(rects[:, 2:] <= rects[:, :2]):
        raise ValueError('Expected nonempty finite image rectangles')
    xs = sorted(set(rects[:, [0, 2]].ravel()))
    area = 0.0
    for (left, right) in zip(xs, xs[1:]):
        intervals = sorted(((r[1], r[3]) for r in rects if r[0] < right and r[2] > left))
        (end, height) = (-np.inf, 0.0)
        for (low, high) in intervals:
            height += max(0.0, high - max(low, end))
            end = max(end, high)
        area += (right - left) * height
    span = rects[:, 2:].max(0) - rects[:, :2].min(0)
    centers = (rects[:, 0] + rects[:, 2]) / 2
    passed = area >= T15_RICHNESS['min_union_area'] and span[0] >= T15_RICHNESS['min_horizontal_span'] and (span[1] >= T15_RICHNESS['min_vertical_span']) and (centers.min() <= T15_RICHNESS['left_center_max']) and (centers.max() >= T15_RICHNESS['right_center_min'])
    return dict(status='passed' if passed else 'failed', method='projected_AABB_union_v1', union_area=float(area), horizontal_span=float(span[0]), vertical_span=float(span[1]), leftmost_center=float(centers.min()), rightmost_center=float(centers.max()), thresholds=dict(T15_RICHNESS), object_count=len(rects))

def sample_scene(seed, *, task_bounds=(), camera=None, task=None, **kwargs):
    flexible = task == T15
    config = kwargs.get('config')
    draft = dict(kwargs)
    if flexible:
        draft['config'] = replace(config, distractor_count=(len(config.distractor_asset_ids),) * 2)
    plan = sample_hard_scene(seed, **{**draft, 'table_bounds_xy': [-3.0, -3.0, 3.0, 3.0], 'protected_regions': [[-0.01, -0.01, 0.01, 0.01]]})
    if flexible:
        plan['config'] = asdict(config)
    plan['placement']['table_bounds_xy'] = list(kwargs['table_bounds_xy'])
    plan['placement']['protected_regions'] = list(kwargs['protected_regions'])
    bounds = np.asarray(kwargs['table_bounds_xy'])
    regions = [np.asarray(r) for r in kwargs['protected_regions']]
    target_rects = [head_rectangle(*b, camera) for b in task_bounds]
    for (i, rect) in enumerate(target_rects):
        require_in_frame(rect, f'task_{i}')
    rng = np.random.default_rng(int(hashlib.sha256(f'{seed}:visible_perimeter_v1'.encode()).hexdigest()[:16], 16))
    items = sorted(plan['distractors'], key=lambda p: p['footprint_radius_m'], reverse=True)
    for restart in range(32):
        (placed, rectangles) = ([], [])
        for item in items:
            radius = item['footprint_radius_m']
            margin = radius + plan['config']['clearance_m']
            (low, high) = (bounds[:2] + margin, bounds[2:] - margin)
            if np.any(low >= high):
                if flexible:
                    continue
                raise ValueError('Asset too large for actual table')
            candidates = rng.uniform(low, high, (2000, 2))
            valid = np.ones(len(candidates), dtype=bool)
            for box in regions:
                valid &= np.linalg.norm(candidates - np.clip(candidates, box[:2], box[2:]), axis=1) > margin
            for other in placed:
                valid &= np.linalg.norm(candidates - np.asarray(other['position_xyz_m'][:2]), axis=1) > radius + other['footprint_radius_m'] + plan['config']['clearance_m']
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
                if flexible:
                    continue
                break
            if flexible and richness_report(rectangles)['status'] == 'passed':
                break
        if flexible:
            if rectangles and richness_report(rectangles)['status'] == 'passed':
                break
        elif len(placed) == len(items):
            break
    else:
        raise ValueError('Cannot satisfy clutter placement/richness outside arm/task corridors and completely in frame')
    xs = [p['position_xyz_m'][0] for p in placed]
    if min(xs) > -0.1 or max(xs) < 0.1:
        raise ValueError('Clutter must occupy both sides of the main view')
    plan.update(distractors=placed, placement_policy=placement_policy(task), head_view_validation=dict(status='passed', method='complete_projected_AABBs', image_margin=IMAGE_MARGIN, task_bounds_world_m=[[np.asarray(v).tolist() for v in b] for b in task_bounds], distractors=[dict(id=p['asset']['id'], normalized_image_bounds=r.tolist()) for (p, r) in zip(placed, rectangles)]))
    if flexible:
        plan['visual_richness'] = richness_report(rectangles)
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

def scene_placement(env, *, include_articulations=False):
    from core.common.hard_scene_usd import world_bounds
    stage = env.scene_manager.stage
    (low, high) = world_bounds(stage, env.scene_manager._tables[0].prim_path)
    regions = [[-0.34, float(low[1]), 0.34, 0.08]]
    objects = {}
    kinds = ('rigid', 'geometry', 'articulation') if include_articulations else ('rigid', 'geometry')
    for kind in kinds:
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

def apply_scene(episode, task, visuals, *, include_articulations=False):
    from core.common.hard_scene import apply_hard_scene, clear_hard_scene, _hard_visual_metadata
    (args, env) = (episode.args, episode.native_env)
    (placement, task_bounds, objects) = scene_placement(env, include_articulations=include_articulations)
    (args.output_dir / 'hard_placement_preflight.json').write_text(json.dumps(dict(placement=placement, task_bounds_world_m=[[v.tolist() for v in b] for b in task_bounds], object_paths={name: obj.prim_path for (name, obj) in objects.items()}), indent=2) + '\n')
    frozen = args.output_dir.parent / 'hard_batch_plan.json'
    if frozen.exists() and _public_loads(frozen.read_text()) != batch_plan(task, args.hard_batch_seed):
        raise ValueError('Hard batch plan changed')
    camera = env._official_scene_profile.camera
    try:
        plan = apply_hard_scene(env, args.output_dir, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, config=config_for_task(task, args.hard_episode_index), scene_sampler=lambda seed, **kw: sample_scene(seed, task=task, task_bounds=task_bounds, camera=camera, **kw), **placement)
        from core.common.hard_scene_usd import world_bounds
        actual_rectangles = []
        for item in plan['distractors']:
            rect = head_rectangle(*world_bounds(env.scene_manager.stage, item['prim_path']), camera)
            require_in_frame(rect, item['asset']['id'])
            actual_rectangles.append(rect)
        if task == T15:
            plan['visual_richness'] = richness_report(actual_rectangles)
            if plan['visual_richness']['status'] != 'passed':
                raise ValueError('Composed USD clutter fails T15 visual richness')
            plan['visual_richness']['actual_image_bounds'] = [r.tolist() for r in actual_rectangles]
        plan['placement_policy'] = placement_policy(task)
        (args.output_dir / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
    except BaseException:
        clear_hard_scene(env)
        (args.output_dir / 'hard_scene.json').unlink(missing_ok=True)
        raise
    episode.result.update(dataset_split='hard', hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed, hard_scene=plan)
    if task in PLANNER_CLUTTER_TASKS:
        episode.planner_clutter_paths = {
            item['asset']['id']: item['prim_path'] for item in plan['distractors']}
    episode.hard_guard = RuntimeGuard(episode, objects, plan, camera)
    episode.result['hard_runtime_validation'] = episode.hard_guard.report
    episode.hard_guard.check(check_view=True)
    return _hard_visual_metadata(visuals, plan)

class RuntimeGuard:
    """Reject conservative measured AABB intrusion at each physics sample.

    This intentionally rejects possible intersections; it is not an exact mesh
    collision test or a continuous collision certificate. Main-view bounds are
    checked for every rendered observation, including task objects in motion.
    """

    def __init__(self, episode, objects, plan, camera):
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
                    require_in_frame(head_rectangle(low, high, self.camera), name, margin=0.0)
                self.report['checked_view_frames'] += 1
            self.report['checked_physics_steps'] += 1
            self.report['status'] = 'passed'
        except Exception as exc:
            self.report.update(status='failed', error=str(exc), step=getattr(self.episode, 'step_count', 0))
            raise

def validate_episode(directory, result, task, episode_index, batch_seed):
    directory = Path(directory)
    plan = _public_loads((directory / 'hard_scene.json').read_text())
    result_plan = _public_loads(json.dumps(result.get('hard_scene')))
    mismatches = []
    checks = (('dataset_split', result.get('dataset_split') == 'hard'), ('scene_manifest', plan == result_plan), ('scene_status', plan.get('status') == 'applied'), ('scene_policy', plan.get('policy_version') == POLICY_VERSION), ('placement_policy', plan.get('placement_policy') == placement_policy(task)), ('head_view', plan.get('head_view_validation', {}).get('status') == 'passed'), ('lighting_assignment', plan.get('lighting_generalization') == hard_lighting_assignment(episode_index, batch_seed)), ('episode_index', result.get('hard_episode_index') == episode_index), ('batch_seed', result.get('hard_batch_seed') == batch_seed), ('task_config', plan.get('config') == _public_loads(json.dumps(asdict(config_for_task(task, episode_index))))), ('runtime_guard', result.get('hard_runtime_validation', {}).get('status') == 'passed'), ('view_frame_count', result.get('hard_runtime_validation', {}).get('checked_view_frames', 0) >= result.get('video_frames', 1)))
    mismatches = [name for (name, passed) in checks if not passed]
    if task == T15:
        richness = plan.get('visual_richness', {})
        try:
            checked = richness_report(richness.get('actual_image_bounds', []))
            if checked['status'] != 'passed' or checked['object_count'] != len(plan['distractors']) or any((richness.get(k) != v for (k, v) in checked.items())):
                mismatches.append('visual_richness')
        except (ValueError, TypeError):
            mismatches.append('visual_richness')
        if result.get('scene_metadata', {}).get('layout_policy') != T15_LAYOUT_POLICY:
            mismatches.append('random_task_layout')
        layout = _public_loads((directory / 'runtime_layout.json').read_text())
        layout_meta = result.get('scene_metadata', {}).get('hard_layout', {})
        if layout_meta.get('layout_sha256') != digest(layout) or layout_meta.get('seed') != result.get('seed'):
            mismatches.append('random_task_layout_hash')
        if not layout.get('Geometry', {}).get('camera_stand') or result.get('camera_stand_validation', {}).get('status') != 'passed':
            mismatches.append('camera_stand')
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
