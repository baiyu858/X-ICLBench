"""Train50 reference geometry; eval25 independent seeded shared-Hard scenes."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.hard_lighting import build_hard_lighting_schedule, hard_lighting_assignment
from core.common.table_appearance import HARD_TABLE_STYLES, sample_table_appearance
from .hard_reference_runtime import ROOT, digest, prepare_hard_episode
POLICY = 'icl060_reference50_generated25_balanced_appearance_v1'
SHARED = Path(_public_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime'))
POOL = ROOT / 'assets/seeded_hard_clutter_pool.json'
CATALOG = Path(_public_path('${ROBODOJO_CLUTTER_CATALOG}'))

def rng_for(seed, stream):
    if type(seed) is not int or seed < 0:
        raise ValueError('Seed must be a nonnegative integer')
    h = hashlib.sha256(f'{POLICY}:{seed}:{stream}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:16], 'little'))

def batch_plan(batch_seed):
    lighting = build_hard_lighting_schedule(batch_seed)
    assignments = []
    groups = {}
    for (split, offset, count) in [('train', 0, 50), ('eval', 50, 25)]:
        rng = rng_for(batch_seed, split + ':table')
        palette = list(rng.permutation(HARD_TABLE_STYLES))
        styles = [palette[i % 6] for i in range(count)]
        rng.shuffle(styles)
        split_colors = [a['color_name'] for a in lighting['assignments'][offset:offset + count]]
        native = split_colors.count('native')
        groups[split] = dict(count=count, table_counts={s: styles.count(s) for s in HARD_TABLE_STYLES},
                             lighting=dict(total=count, native=native, colored=count - native,
                                           color_counts={c: split_colors.count(c) for c in lighting['color_counts']}))
        for (index, style) in enumerate(styles, offset):
            assignments.append(dict(episode_index=index, partition=split, scene_mode='shared_generated', table_style=str(style), lighting=hard_lighting_assignment(index, batch_seed)))
    result = dict(policy=POLICY, batch_seed=batch_seed, partitions=groups, assignments=assignments)
    result['plan_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result

def assignment(index, batch_seed):
    if type(index) is not int or not 0 <= index < 75:
        raise ValueError('Hard slot must be in 0..74')
    return batch_plan(batch_seed)['assignments'][index]

def eval_layout(seed):
    """Generate task poses without opening any fixed session layout."""
    layout = _public_loads((ROOT / 'assets/hard_eval_task_template.json').read_text())
    rng = rng_for(seed, 'eval_task_poses')
    top = layout['Table']['default_pos'][2] + layout['Table']['scale'][2] / 2
    for (obj, sign) in zip(layout['Rigid']['bottle'], [-1.0, 1.0]):
        x = sign * float(rng.uniform(0.23, 0.28))
        y = float(rng.uniform(-0.12, -0.05))
        yaw = float(rng.uniform(-20.0, 20.0))
        r = Rotation.from_euler('z', yaw, degrees=True) * Rotation.from_euler('x', 90, degrees=True)
        q = np.roll(r.as_quat(), 1).tolist()
        obj.update(default_pos=[x, y, top + 0.035], default_ori=q, qpos=q, xlim=[x, x], ylim=[y, y], zlim=[top + 0.035] * 2)
    obj = layout['Geometry']['dustbin'][0]
    (x, y) = (float(rng.uniform(-0.025, 0.025)), float(rng.uniform(0.015, 0.055)))
    q = np.roll(Rotation.from_euler('z', float(rng.uniform(-12.0, 12.0)), degrees=True).as_quat(), 1).tolist()
    obj.update(default_pos=[x, y, top + 0.0825], scale=[0.88, 0.88, 0.75], default_ori=q, qpos=q, xlim=[x, x], ylim=[y, y], zlim=[top + 0.0825] * 2)
    return layout

def prepare_episode(index, batch_seed, seed, output, layout_file=None):
    from .expert.scene import prepare_episode as prepare_clean
    item = assignment(index, batch_seed)
    layout, metadata = prepare_clean(None, seed, output, layout_file=layout_file)
    metadata.update(hard=True, hard_partition=item['partition'], hard_scene_mode='shared_generated',
                    hard_policy=POLICY, hard_assignment=item, table_style=item['table_style'],
                    generated_scene_seed=seed, layout_session=index, seed=seed,
                    clutter_physics_mode='visual_only_noncolliding')
    output = Path(output)
    (output / 'scene_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (output / 'hard_batch_plan.json').write_text(json.dumps(batch_plan(batch_seed), indent=2) + '\n')
    return layout, metadata

def eval_config(slot):
    from core.common.clutter_selection import clutter_config_for_episode
    return clutter_config_for_episode(POOL, slot, catalog_path=CATALOG, max_placement_attempts=2000)

def sample_eval_scene(seed, *, item, task_bounds, camera, **kwargs):
    from core.common.task_hard import sample_scene, T15
    from core.common.table_appearance import sample_table_appearance
    last = None
    for attempt in range(32):
        candidate_seed = int(rng_for(seed, f'clutter:{attempt}').integers(0, 2 ** 32))
        try:
            plan = sample_scene(candidate_seed, task=T15, task_bounds=task_bounds, camera=camera, **kwargs)
            break
        except ValueError as exc:
            last = exc
    else:
        raise ValueError(f'Eval clutter cannot satisfy shared placement/richness: {last}')
    plan.update(collection_policy=POLICY, dataset_partition=item['partition'], scene_seed=seed, clutter_sampling_attempt=attempt, table=sample_table_appearance(seed, {'styles': [item['table_style']]}))
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan

def create_scene(repo, task_name, gpu, seed, app, layout, *, appearance_output_dir, hard_index, hard_batch_seed, scene_seed, **kwargs):
    item = assignment(hard_index, hard_batch_seed)
    from core.common.official_scene import create_official_scene
    from core.common.hard_scene import apply_hard_scene
    from core.common.task_hard import scene_placement, head_rectangle, require_in_frame, richness_report
    from core.common.hard_scene_usd import world_bounds
    from .hard_initial_clearance import hard_initial_contact_margin
    with hard_initial_contact_margin():
        (env, cfg, visuals) = create_official_scene(repo, task_name, gpu, seed, app, layout, **kwargs)
    try:
        (placement, bounds, _) = scene_placement(env)
        camera = env._official_scene_profile.camera
        plan = apply_hard_scene(env, appearance_output_dir, scene_seed, episode_index=hard_index, batch_seed=hard_batch_seed, config=eval_config(hard_index), scene_sampler=lambda s, **kw: sample_eval_scene(s, item=item, task_bounds=bounds, camera=camera, **kw), **placement)
        rects = []
        for obj in plan['distractors']:
            rect = head_rectangle(*world_bounds(env.scene_manager.stage, obj['prim_path']), camera)
            require_in_frame(rect, obj['asset']['id'])
            rects.append(rect)
        report = richness_report(rects)
        if report['status'] != 'passed':
            raise ValueError('Actual eval clutter fails shared visual richness')
        plan['actual_visual_richness'] = report
        (Path(appearance_output_dir) / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
        visuals['hard_collection_scene'] = dict(policy=POLICY, partition=item['partition'], assignment=item, clutter=plan, table=plan['applied_table'], lighting=plan['lighting'], clutter_physics_mode='visual_only_noncolliding')
    except BaseException:
        from core.common.hard_scene import close_hard_environment
        close_hard_environment(env)
        raise
    from .hard_initial_clearance import audit_environment
    try:
        visuals['initial_clearance'] = audit_environment(env)
        visuals['initial_contact_policy'] = dict(bottle_rest_offset_m=0.003, minimum_contact_offset_m=0.006)
    except BaseException:
        env.close()
        raise
    return (env, cfg, visuals)
