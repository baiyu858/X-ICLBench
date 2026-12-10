"""Shared T14 Hard appearance with PushT corridor and online arm protection."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.clutter_selection import clutter_config_for_episode, episode_split
from core.common.hard_camera_layout import HeadCamera, visible_sampler
from core.common.hard_workspace import link_points, clearance_to_distractors
ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'assets/hard/profile.json'
CLEARANCE_M = 0.04

def add_hard_arguments(parser, modes=None):
    parser.add_argument('--scene-mode', choices=('clean', 'hard'), help='Defaults to the selected layout split; hard adds shared appearance/clutter')
    parser.add_argument('--hard-batch-seed', type=int, default=0)
    parser.add_argument('--hard-scene-seed', type=int)
    parser.add_argument('--hard-profile', type=Path, default=PROFILE)
    (modes if modes is not None else parser).add_argument('--hard-preview-only', action='store_true', help='Record one second from all five cameras without pushing')

def resolve_hard_arguments(args):
    args.scene_mode = args.scene_mode or args.split
    if args.hard_batch_seed < 0 or (args.hard_scene_seed is not None and args.hard_scene_seed < 0):
        raise ValueError('Hard seeds must be nonnegative')
    if args.scene_mode != 'hard':
        if args.hard_preview_only or args.hard_scene_seed is not None:
            raise ValueError('Hard preview/scene seed requires --scene-mode hard')
        return
    profile = _public_loads(args.hard_profile.read_text())
    catalog = Path(profile['catalog'])
    if hashlib.sha256(catalog.read_bytes()).hexdigest() != profile['catalog_sha256']:
        raise ValueError('Hard catalog changed: rebuild the task pool explicitly')
    pool = Path(profile['clutter_pool'])
    args.hard_pool = pool if pool.is_absolute() else ROOT / pool
    args.hard_config = clutter_config_for_episode(args.hard_pool, args.layout_episode, catalog_path=catalog)
    if profile.get('quantity_policy') == 'adaptive_visual_coverage_v1':
        args.hard_config = replace(args.hard_config, distractor_count=(0, len(args.hard_config.distractor_asset_ids)))
    args.hard_config_profile = profile

def task_corridor(start, goal):
    """Protect every T yaw along the translation corridor and nearby contacts."""
    (start, goal) = (np.asarray(start, float), np.asarray(goal, float))
    return [*np.minimum(start[:2], goal[:2]) - 0.09, *np.maximum(start[:2], goal[:2]) + 0.09]

def task_image_boxes(episode, camera):
    from core.common.hard_scene_usd import world_bounds
    boxes = []
    for obj in (episode.native_objects['t'], episode.target):
        (lo, hi) = world_bounds(episode.stage, obj.prim_path)
        points = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        pixels = camera.project(points)
        boxes.append([pixels[:, 0].min() - 7, pixels[:, 1].min() - 7, pixels[:, 0].max() + 7, pixels[:, 1].max() + 7])
    return np.asarray(boxes)

def sample_plan(camera, chains, targets, workspace, config, index, batch_seed, first_seed, *, attempts=1, min_visual_coverage=None):
    """A bounded deterministic seed search, keeping slot/pool/light assignment fixed."""
    options = {} if min_visual_coverage is None else dict(min_visual_coverage=min_visual_coverage)
    sampler = visible_sampler(camera, chains, targets, **options)
    errors = []
    for attempt in range(attempts):
        seed = first_seed + 1009 * attempt
        try:
            plan = sampler(seed, episode_index=index, batch_seed=batch_seed, config=config, light_paths=['/World/OfflineAuditLight'], **workspace)
            return (plan, sampler, errors)
        except ValueError as exc:
            errors.append(dict(seed=seed, error=str(exc)))
    raise ValueError(f'No visible Hard layout after {attempts} deterministic seeds: {errors[-2:]}')

def apply_push_t_hard(episode, visuals):
    if episode.args.scene_mode != 'hard':
        return visuals
    from core.common.hard_scene import apply_hard_scene, _hard_visual_metadata
    from core.common.hard_scene_usd import world_bounds
    from core.common.distractor_assets import file_sha256
    args = episode.args
    (lo, hi) = world_bounds(episode.stage, episode.native_env.scene_manager._tables[0].prim_path)
    (start, _) = episode.pose()
    (goal, _) = episode.pose('target_t')
    workspace = dict(table_bounds_xy=[*lo[:2].tolist(), *hi[:2].tolist()], tabletop_z=float(hi[2]), protected_regions=[task_corridor(start, goal)])
    chains = [link_points(a.kine, a.robot.get_joint_positions()[a.arm]) for a in episode.arms]
    camera = HeadCamera.from_episode(episode)
    explicit_seed = args.hard_scene_seed is not None
    first_seed = args.hard_scene_seed if explicit_seed else 59000 + args.layout_episode + args.hard_batch_seed * 100000
    (plan, sampler, rejected) = sample_plan(camera, chains, task_image_boxes(episode, camera), workspace, args.hard_config, args.layout_episode, args.hard_batch_seed, first_seed, attempts=args.hard_config_profile['scene_seed_attempts'], min_visual_coverage=args.hard_config_profile.get('minimum_visual_coverage_fraction'))
    seed = plan['seed']
    plan = apply_hard_scene(episode.native_env, args.output_dir, seed, episode_index=args.layout_episode, batch_seed=args.hard_batch_seed, config=args.hard_config, scene_sampler=lambda *a, **kw: plan, **workspace)
    episode.hard_state = plan
    record = dict(**workspace, head_camera=camera.record(), source='measured initial arms + task corridor', motion_protection='cuRobo clutter cuboids + full timed arm capsule checks before every movement', minimum_motion_clearance_m=CLEARANCE_M, robot_bases=[a.kine.base.tolist() for a in episode.arms], rejected_scene_seeds=rejected, initial_joint_positions=[a.robot.get_joint_positions().tolist() for a in episode.arms])
    (args.output_dir / 'hard_workspace.json').write_text(json.dumps(record, indent=2) + '\n')
    np.savez_compressed(args.output_dir / 'hard_initial_workspace.npz', points=sampler.workspace.points)
    result = episode.result
    result.update(scene_mode='hard', dataset_split='hard', layout_split=args.split, hard_episode_index=args.layout_episode, hard_batch_seed=args.hard_batch_seed, hard_scene_seed=seed, hard_scene=plan, hard_profile_sha256=file_sha256(args.hard_profile), hard_pool_sha256=args.hard_config.clutter_pool_sha256, hard_workspace=dict(minimum_motion_clearance_m=CLEARANCE_M, checked_paths=0, minimum_checked_motion_clearance_m=None))
    result['environment_overrides'].append('shared_hard_table_lighting_visual_clutter')
    return _hard_visual_metadata(visuals, plan)

def add_planner_clutter(episode, model, arm_index):
    state = getattr(episode, 'hard_state', None)
    if state is None:
        return model
    base = episode.arms[arm_index].kine.base
    from core.common.curobo_planning import quaternion
    for (index, item) in enumerate(state['distractors']):
        (low, high) = np.asarray(item['actual_bounds_world_m'], float)
        center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
        model.setdefault('cuboid', {})[f'hard_clutter_{index:03d}'] = dict(dims=(high - low + 2 * CLEARANCE_M).tolist(), pose=center.tolist() + quaternion(base[:3, :3].T))
    episode.result['hard_planner_obstacle_count'] = len(state['distractors'])
    return model

def validate_motion(episode, index, joints, phase):
    state = getattr(episode, 'hard_state', None)
    if state is None:
        return
    points = link_points(episode.arms[index].kine, joints)
    gap = clearance_to_distractors(points, state['distractors'], height_aware=True)
    audit = episode.result['hard_workspace']
    if not np.isfinite(gap) or gap < CLEARANCE_M:
        raise RuntimeError(f'Hard workspace rejected {phase}: arm {index}, {gap:.4f}m < {CLEARANCE_M}m')
    previous = audit['minimum_checked_motion_clearance_m']
    audit['minimum_checked_motion_clearance_m'] = gap if previous is None else min(previous, gap)
    audit['checked_paths'] += 1

def validate_hard_output(directory, result):
    from core.common.distractor_assets import file_sha256
    from core.common.hard_lighting import hard_lighting_assignment
    p = Path(directory)
    plan = _public_loads((p / 'hard_scene.json').read_text())
    (index, batch) = (result['hard_episode_index'], result['hard_batch_seed'])
    if plan.get('status') != 'applied' or plan['policy_version'] != 'shared_hard_scene_v5_icl053_room_lighting':
        raise ValueError('Hard scene was not applied with current shared policy')
    if plan['lighting_generalization'] != hard_lighting_assignment(index, batch):
        raise ValueError('Hard lighting slot changed')
    if plan['config']['clutter_split'] != episode_split(index):
        raise ValueError('Hard train/eval split changed')
    lighting = plan['lighting']
    expected_color = plan['lighting_generalization']['color_rgb'] if plan['lighting_generalization']['enabled'] else [1.0, 1.0, 1.0]
    if plan.get('lighting_profile') != 'icl053_dome1000_preserve_room_v3' or len(lighting) != 1 or lighting[0]['actual_intensity'] != 1000.0 or (lighting[0]['actual_exposure_ev'] != 0.0) or (not np.allclose(lighting[0]['actual_color_rgb'], expected_color)):
        raise ValueError('Hard dome lighting readback differs')
    workspace = _public_loads((p / 'hard_workspace.json').read_text())
    if not workspace.get('protected_regions') or workspace['protected_regions'] != plan['placement']['protected_regions']:
        raise ValueError('Hard workspace does not match placement protection')
    items = plan['distractors']
    if not items or len({x['asset']['id'] for x in items}) != len(items):
        raise ValueError('Hard requires distinct visible distractors')
    if plan['distractor_physics'] != 'visual_only_no_collisions':
        raise ValueError('Hard must preserve task physics')
    if plan['catalog']['sha256'] != file_sha256(p / 'distractor_catalog.json'):
        raise ValueError('Catalog snapshot changed')
    if file_sha256(p / plan['overrides_file']) != plan['overrides_sha256']:
        raise ValueError('Hard USD overrides changed')
    if plan['table']['texture_file'] and file_sha256(p / plan['table']['texture_file']) != plan['applied_table']['texture_sha256']:
        raise ValueError('Hard table texture changed')
    if result['hard_scene']['plan_sha256'] != plan['plan_sha256'] or result['hard_scene_seed'] != plan['seed'] or result['hard_pool_sha256'] != plan['config']['clutter_pool_sha256']:
        raise ValueError('Hard scene provenance differs')
    allowed = set(plan['config']['distractor_asset_ids'])
    if any((x['asset']['id'] not in allowed for x in items)):
        raise ValueError('Distractor outside frozen task pool')
    camera_record = plan['visual_layout']['head_camera']
    camera = HeadCamera(camera_record['camera_to_world'], camera_record['fx'], camera_record['fy'], *camera_record['resolution'])
    occupied = np.zeros((camera.height, camera.width), bool)
    for item in items:
        (lo, hi) = item['actual_bounds_world_m']
        pixels = camera.project(np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))
        if pixels[:, 2].min() <= 0.03 or pixels[:, :2].min() < 0 or pixels[:, 0].max() > camera.width or (pixels[:, 1].max() > camera.height):
            raise ValueError('Distractor outside head frame: ' + item['asset']['id'])
        (x0, y0) = np.floor(pixels[:, :2].min(0)).astype(int)
        (x1, y1) = np.ceil(pixels[:, :2].max(0)).astype(int)
        occupied[y0:y1, x0:x1] = True
    minimum = plan['visual_layout'].get('minimum_coverage_fraction', 0.0)
    if occupied.mean() < minimum:
        raise ValueError(f'Hard visual coverage {occupied.mean():.1%} below {minimum:.1%}')
    audit = result['hard_workspace']
    if result.get('complete_curobo_route_executed') and (audit['checked_paths'] <= 0 or audit['minimum_checked_motion_clearance_m'] < CLEARANCE_M or result.get('hard_planner_obstacle_count') != len(items)):
        raise ValueError('Missing hard clutter motion protection')
    return dict(passed=True, episode_index=index, batch_seed=batch, scene_seed=plan['seed'], distractor_count=len(items), clutter_split=episode_split(index), full_head_frame_visibility_checked=True)
