"""T13 integration for the shared, fixed-slot Hard scene policy."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
TASK = 'ICL013_insert_key_turn'

def config_for_slot(slot):
    from core.common.task_hard import config_for_task
    return config_for_task(TASK, slot)

def batch_plan(batch_seed):
    from . import unified_assets
    if unified_assets.enabled():
        return unified_assets.plan(batch_seed)
    from core.common.task_hard import PLACEMENT_POLICY, IMAGE_MARGIN, digest
    from core.common.hard_lighting import build_hard_lighting_schedule
    from core.common.clutter_selection import TASK_POOLS
    plan = build_hard_lighting_schedule(batch_seed)
    pool = _public_loads((TASK_POOLS / (TASK + '.json')).read_text())
    plan.update(task=TASK, scene_policy=_scene_policy(), placement_policy=PLACEMENT_POLICY, image_margin=IMAGE_MARGIN, clutter_pool=pool, asset_partitions=[dict(slots=[0, 49], config=asdict(config_for_slot(0))), dict(slots=[50, 74], config=asdict(config_for_slot(50)))])
    plan['plan_sha256'] = digest(plan)
    return _public_loads(json.dumps(plan))

def _scene_policy():
    from core.common.hard_scene import POLICY_VERSION
    return POLICY_VERSION

def validate_batch_plan(directory, batch_seed):
    path = Path(directory) / 'hard_batch_plan.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = batch_plan(batch_seed)
    if path.exists():
        if _public_loads(path.read_text()) != expected:
            raise ValueError('Frozen T13 Hard plan differs; preserve batch seed, pool and policy')
    else:
        with path.open('x') as stream:
            json.dump(expected, stream, indent=2)
            stream.write('\n')
    return expected

def _placement(episode):
    from core.common.hard_scene_usd import world_bounds
    env = episode.native_env
    stage = env.scene_manager.stage
    table = env.scene_manager._tables[0]
    (low, high) = world_bounds(stage, table.prim_path)
    objects = dict(episode.native_objects)
    for (index, path) in enumerate(env.key_stand_paths):
        objects[f'key_stand_{index}'] = SimpleNamespace(prim_path=path)
    task_bounds = []
    regions = []
    for (label, obj) in objects.items():
        if label.startswith('key_stand_') or label in ('key', 'slot', 'lock_core', 'shackle'):
            (lo, hi) = world_bounds(stage, obj.prim_path)
            task_bounds.append((lo, hi))
            regions.append([lo[0] - 0.07, lo[1] - 0.07, hi[0] + 0.07, hi[1] + 0.07])
    all_low = np.min([pair[0] for pair in task_bounds], axis=0)
    all_high = np.max([pair[1] for pair in task_bounds], axis=0)
    regions.append([all_low[0] - 0.12, all_low[1] - 0.12, all_high[0] + 0.12, all_high[1] + 0.12])
    from core.common.native_x5 import robot_root
    for key in episode.manager.robot_key:
        root = robot_root(key, stage)
        for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8'):
            path = root + '/' + link
            if stage.GetPrimAtPath(path):
                (lo, hi) = world_bounds(stage, path)
                margin = 0.12 if link == 'base_link' else 0.04
                regions.append([lo[0] - margin, lo[1] - margin, hi[0] + margin, hi[1] + margin])
    return (dict(table_bounds_xy=np.r_[low[:2], high[:2]].tolist(), tabletop_z=float(high[2]), protected_regions=regions), objects, task_bounds)

def apply_scene(episode, visuals):
    from core.common.hard_scene import apply_hard_scene, clear_hard_scene, _hard_visual_metadata
    from core.common.task_hard import sample_scene, RuntimeGuard, head_rectangle, require_in_frame
    from core.common.hard_scene_usd import world_bounds
    (args, env) = (episode.args, episode.native_env)
    slot = args.hard_episode_index
    config = config_for_slot(slot)
    (placement, objects, task_bounds) = _placement(episode)
    camera = env._official_scene_profile.camera
    preflight = dict(placement=placement, task_bounds_world_m=[[lo.tolist(), hi.tolist()] for (lo, hi) in task_bounds], object_paths={name: obj.prim_path for (name, obj) in objects.items() if name in ('key', 'slot', 'lock_core', 'shackle') or name.startswith('key_stand_')})
    (args.output_dir / 'hard_placement_preflight.json').write_text(json.dumps(preflight, indent=2) + '\n')
    validate_batch_plan(args.output_dir.parent, args.hard_batch_seed)
    from . import unified_assets
    if unified_assets.enabled():
        from .clutter_search import apply_candidates
        return apply_candidates(episode, visuals, config, placement, objects, task_bounds, camera)
    try:
        plan = apply_hard_scene(env, args.output_dir, args.seed, episode_index=slot, batch_seed=args.hard_batch_seed, config=config, scene_sampler=lambda seed, **kwargs: sample_scene(seed, task_bounds=task_bounds, camera=camera, **kwargs), **placement)
        for item in plan['distractors']:
            (lo, hi) = world_bounds(env.scene_manager.stage, item['prim_path'])
            require_in_frame(head_rectangle(lo, hi, camera), item['asset']['id'])
        from core.common.task_hard import PLACEMENT_POLICY
        plan['placement_policy'] = PLACEMENT_POLICY
        plan['head_view_validation'] = dict(status='passed', method='complete_projected_AABBs', image_margin=0.02, task_bounds_world_m=[[lo.tolist(), hi.tolist()] for (lo, hi) in task_bounds], distractors=[dict(id=item['asset']['id'], actual_bounds_world_m=item['actual_bounds_world_m']) for item in plan['distractors']])
        (args.output_dir / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
    except BaseException:
        clear_hard_scene(env)
        (args.output_dir / 'hard_scene.json').unlink(missing_ok=True)
        raise
    episode.result.update(dataset_split='hard', hard_episode_index=slot, hard_batch_seed=args.hard_batch_seed, hard_scene=plan)
    episode.hard_guard = RuntimeGuard(episode, objects, plan, camera)
    episode.hard_guard.check()
    episode.result['hard_runtime_validation'] = episode.hard_guard.report
    applied = plan['applied_table']
    episode.result['table_material_validation'] = dict(passed=bool(applied.get('verified_geometry_count')), table_path=applied['table_path'], color_rgb=plan['table']['base_color_rgb'], checked_prims=applied.get('verified_geometry_count'), source='shared Hard material application')
    return _hard_visual_metadata(visuals, plan)

def check_episode(directory, result, slot, batch_seed):
    from core.common.task_hard import validate_episode
    return validate_episode(directory, result, TASK, slot, batch_seed)

def ensure_batch_plan(directory, batch_seed):
    return validate_batch_plan(directory, batch_seed)

def check_frame(episode):
    guard = getattr(episode, 'hard_guard', None)
    if guard is not None:
        guard.check(check_view=True)

def check_step(episode):
    guard = getattr(episode, 'hard_guard', None)
    if guard is not None:
        guard.check()
