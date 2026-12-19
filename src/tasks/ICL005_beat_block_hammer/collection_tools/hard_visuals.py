"""T05 adapter for shared fixed-count, camera-visible Hard clutter."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.hard_camera_layout import HeadCamera, visible_sampler
from core.common.hard_workspace import link_points, clearance_to_distractors
from core.common.clutter_selection import clutter_config_for_episode
from .t05_assets import ASSET_ROOT
POOL = ASSET_ROOT / 'hard/clutter_pool.json'
MIN_COVERAGE = 0.18

def placement(layout, table):
    from .hard_runtime import hard_placement
    original = hard_placement(layout, table)
    original['protected_regions'] = original['protected_regions'][1:]
    return original

def task_boxes(camera, layout):
    from .manipulation_geometry import TABLE_Z, hammer_collision_vertices
    from itertools import product
    boxes = []
    for name in ('hammer', 'block'):
        obj = layout[name]
        vertices = hammer_collision_vertices() if name == 'hammer' else np.array(list(product(*[(-x / 2, x / 2) for x in obj['extents_m']])))
        rot = Rotation.from_quat(np.roll(obj['orientation_wxyz'], -1)).as_matrix() if 'orientation_wxyz' in obj else Rotation.from_euler('z', obj['yaw_deg'], degrees=True).as_matrix()
        z = obj.get('initial_z', TABLE_Z + obj['extents_m'][2] / 2)
        pixels = camera.project(vertices @ rot.T + [*obj['initial_xy'], z])
        boxes.append([pixels[:, 0].min() - 8, pixels[:, 1].min() - 8, pixels[:, 0].max() + 8, pixels[:, 1].max() + 8])
    return np.asarray(boxes)

def sample_visible(camera, chains, layout, table, config, seed, index, batch, light_paths):
    options = placement(layout, table)
    sampler = visible_sampler(camera, chains, task_boxes(camera, layout), restarts=12)
    rejected = []
    clutter_seed_offset = int(layout.get('hard_clutter_repair', {}).get('clutter_seed_offset', 0))
    if not 0 <= clutter_seed_offset <= 10000:
        raise ValueError('Invalid Hard clutter seed offset')
    for attempt in range(64):
        sampling_seed = seed + 1009 * (clutter_seed_offset + attempt)
        try:
            plan = sampler(sampling_seed, episode_index=index, batch_seed=batch, light_paths=light_paths, config=config, **options)
            coverage = plan['visual_layout']['projected_bbox_union_fraction']
            if coverage >= MIN_COVERAGE:
                break
            rejected.append(dict(sampling_seed=sampling_seed, coverage=coverage))
        except ValueError as exc:
            rejected.append(dict(sampling_seed=sampling_seed, error=str(exc)))
    else:
        raise ValueError(f'No rich visible Hard plan after 64 deterministic attempts: {rejected[-2:]}')
    from dataclasses import replace
    from core.common.hard_scene import sample_hard_scene
    base = sample_hard_scene(seed, episode_index=index, batch_seed=batch, light_paths=light_paths, config=replace(config, distractor_count=(0, 0)), **options)
    plan.update(seed=seed, table=base['table'], lighting=base['lighting'])
    plan['visual_layout'].update(clutter_sampling_seed=sampling_seed, clutter_seed_offset=clutter_seed_offset, rejected_layouts=rejected)
    if not 9 <= len(plan['distractors']) <= 11:
        raise ValueError('Hard requires exactly 9–11 unique clutter assets')
    coverage = plan['visual_layout']['projected_bbox_union_fraction']
    if coverage < MIN_COVERAGE:
        raise ValueError(f'Hard image too sparse: projected bbox coverage {coverage:.1%} < {MIN_COVERAGE:.0%}')
    plan['visual_layout']['minimum_bbox_union_fraction'] = MIN_COVERAGE
    plan['swept_workspace']['source'] = 'initial measured full arms; each complete planned path checked before execution'
    import hashlib
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return (plan, sampler)

def apply(episode, table):
    from core.common.hard_scene import apply_hard_scene, _hard_visual_metadata
    camera = HeadCamera.from_episode(episode)
    chains = [link_points(a.kine, a.robot.get_joint_positions()[a.arm]) for a in episode.arms]
    args = episode.args
    config = clutter_config_for_episode(args.output_dir / 'hard_clutter_pool.json', args.episode_index, catalog_path=_public_path('${ROBODOJO_CLUTTER_CATALOG}'))

    def sampler(seed, **kw):
        (plan, _) = sample_visible(camera, chains, episode.layout, table, config, seed, args.episode_index, args.batch_seed, kw['light_paths'])
        return plan
    plan = apply_hard_scene(episode.native_env, args.output_dir, args.seed, episode_index=args.episode_index, batch_seed=args.batch_seed, config=config, scene_sampler=sampler, **placement(episode.layout, table))
    episode.hard_state = plan
    for arm in episode.arms:
        original = arm.command

        def guarded(joints, grip=0.044, *, _arm=arm, _command=original):
            current = _arm.robot.get_joint_positions()[_arm.arm]
            goal = np.asarray(joints, float)
            n = max(2, int(np.ceil(np.max(np.abs(goal - current)) / 0.02)) + 1)
            validate_path(episode, _arm.index, np.linspace(current, goal, n), _arm.phase)
            return _command(joints, grip)
        arm.command = guarded
    episode.result.update(hard_scene=plan, dataset_split='hard', hard_motion_audit=dict(checked_paths=0, minimum_clearance_m=None))
    episode.result['visual_overrides'] = _hard_visual_metadata(episode.result['visual_overrides'], plan)

def planner_scene(episode, index, model):
    from core.common.curobo_planning import quaternion
    state = getattr(episode, 'hard_state', None)
    if state is None:
        return model
    base = episode.arms[index].kine.base
    for (i, item) in enumerate(state['distractors']):
        (lo, hi) = np.asarray(item['actual_bounds_world_m'], float)
        center = base[:3, :3].T @ ((lo + hi) / 2 - base[:3, 3])
        model.setdefault('cuboid', {})[f'hard_clutter_{i:03d}'] = dict(dims=(hi - lo + 0.08).tolist(), pose=center.tolist() + quaternion(base[:3, :3].T))
    return model

def validate_path(episode, index, path, phase, relative=None):
    state = getattr(episode, 'hard_state', None)
    if state is None:
        return
    arm = episode.arms[index]
    gap = clearance_to_distractors(link_points(arm.kine, path), state['distractors'], height_aware=True)
    if not np.isfinite(gap) or gap < 0.04:
        raise RuntimeError(f'Hard arm clearance failed for {phase}: {gap:.4f}m')
    if relative is not None:
        from core.common.curobo_scene import boxes_overlap
        from .manipulation_geometry import hammer_collision_vertices
        v = hammer_collision_vertices()
        bounds = np.array([v.min(0), v.max(0)])
        for q in path:
            pose = arm.kine.fk(q)
            hp = pose[:3, 3] + pose[:3, :3] @ relative[0]
            hr = pose[:3, :3] @ relative[1]
            for item in state['distractors']:
                (lo, hi) = np.asarray(item['actual_bounds_world_m'], float)
                if boxes_overlap(hp, hr, bounds, (lo + hi) / 2, np.eye(3), np.array([-(hi - lo) / 2 - 0.04, (hi - lo) / 2 + 0.04])):
                    raise RuntimeError(f'Hard held hammer clearance failed for {phase}')
    audit = episode.result['hard_motion_audit']
    audit['checked_paths'] += 1
    audit['minimum_clearance_m'] = gap if audit['minimum_clearance_m'] is None else min(gap, audit['minimum_clearance_m'])
