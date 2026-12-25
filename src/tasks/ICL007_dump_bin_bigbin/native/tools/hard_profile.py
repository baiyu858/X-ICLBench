"""Apply the shared native-table Hard scene to the ICL007 human reference."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json
import math
import os

import numpy as np

import shared_runtime.hard_scene as shared
import shared_runtime.table_appearance as table_appearance
from shared_runtime.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M
from shared_runtime.hard_lighting import ICL053_DOME_PATH, hard_lighting_assignment
from shared_runtime.task_hard import (
    PLACEMENT_POLICY, RuntimeGuard, digest, head_rectangle, item_bounds, overlap_fraction,
    rendered_bounds, require_in_frame, sample_scene, scene_placement, visible_mesh_points,
)
from scene_layout import ROOT
from clutter_resize import POLICY as CLUTTER_SIZE_POLICY, SCALE_RANGE, resize_plan
from clutter_surround import (
    COMPACT_BATCH, COMPACT_POLICY, COMPACT_SCALE_RANGE, SURROUND_BATCHES,
    POLICY as CLUTTER_SURROUND_POLICY, compact_scale, coverage, proximal_link_geometry,
    recorded_motion_bounds, surround,
    wrist_mesh_points,
)

CATALOG = Path(shared.__file__).parent / 'assets/distractors/unified/catalog.json'
BATCH_SEED = 71000
TRAIN = ('starfruit', 'mandarin', 'peach', 'pear', 'mango', 'pumpkin', 'onion',
         'potato', 'green_long_pepper', 'button_green', 'wood_block', 'strawberry',
         'lemon', 'xylophone', 'pink_clip')
EVAL = ('mandarin', 'peach', 'mango', 'pumpkin', 'onion', 'strawberry',
        'potato', 'xylophone', 'green_long_pepper', 'calculator', 'toy_car',
        'gamepad', 'mouse', 'rubiks_cube', 'scissors')

TABLE_STYLE_MAP = {}


def align_clutter(plan, evidence, task_bounds, camera, registration_scale):
    """Move shared clutter toward distinct observed positions when there is clearance."""
    scale = np.asarray(registration_scale)
    origin_y = scene_origin_y()
    anchors = [np.asarray(row['xy_m']) * scale + [0., origin_y]
               for row in evidence['observations']]
    regions = [np.asarray(box) for box in plan['placement']['protected_regions']]
    table = np.asarray(plan['placement']['table_bounds_xy'])
    clearance = plan['config']['clearance_m']
    targets = [head_rectangle(*bound, camera) for bound in task_bounds]
    items = plan['distractors']
    available = set(range(len(anchors)))
    for item in items:
        xy = np.asarray(item['position_xyz_m'][:2])
        radius = item['footprint_radius_m']
        margin = radius + clearance
        original_rect = head_rectangle(*item_bounds(item), camera)
        original_half = (original_rect[:2] + original_rect[2:]) < 1.
        others = [other for other in items if other is not item]
        projections = [head_rectangle(*item_bounds(other), camera) for other in others]
        for index in sorted(available, key=lambda i: math.dist(xy, anchors[i])):
            anchor = anchors[index]
            for fraction in (1., .8, .6):
                center = xy + fraction * (anchor - xy)
                if (np.any(center < table[:2] + margin) or np.any(center > table[2:] - margin)
                        or any(math.dist(center, np.clip(center, box[:2], box[2:])) <= margin
                               for box in regions)
                        or any(math.dist(center, other['position_xyz_m'][:2])
                               <= margin + other['footprint_radius_m'] for other in others)):
                    continue
                position = [*center.tolist(), item['position_xyz_m'][2]]
                candidate = {**item, 'position_xyz_m': position}
                rect = head_rectangle(*item_bounds(candidate), camera)
                try:
                    require_in_frame(rect, item['asset']['id'])
                except ValueError:
                    continue
                if np.any(((rect[:2] + rect[2:]) < 1.) != original_half):
                    continue
                if (any(overlap_fraction(rect, target) > .12 for target in targets)
                        or any(overlap_fraction(rect, other) > .20 for other in projections)):
                    continue
                item.update(position_xyz_m=position, human_clutter_observation=index,
                            human_clutter_offset_m=math.dist(center, anchor))
                available.remove(index)
                break
            if 'human_clutter_observation' in item:
                break
        if not available:
            break
    plan['human_clutter_reference'] = evidence
    plan['human_clutter_registration_xy_scale'] = scale.tolist()
    plan['head_view_validation']['distractors'] = [
        dict(id=item['asset']['id'], normalized_image_bounds=head_rectangle(*item_bounds(item), camera).tolist())
        for item in items]
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = digest(plan)
    return plan


def scene_origin_y():
    from shared_runtime.camera_profile import (
        OFFICIAL_CAMERA_BACK_M, OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG,
        OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M,
    )

    return (OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M
            * math.tan(math.radians(OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG))
            - OFFICIAL_CAMERA_BACK_M)


class ClutterRuntimeGuard(RuntimeGuard):
    """Keep the measured blocked geometry for the next layout attempt."""

    def __init__(self, episode, objects, plan, camera, output):
        super().__init__(episode, objects, plan, camera)
        self.output = output

    def check(self, *, check_view=False):
        try:
            return super().check(check_view=check_view)
        except ValueError as error:
            detail = str(error).removeprefix('Clutter enters measured robot/task bounds: ')
            obstacle, _, path = detail.partition(' / ')
            if path in self.paths:
                bounds = np.asarray(rendered_bounds(self.stage, path))
                evidence = dict(obstacle=obstacle, prim_path=path, bounds_world_m=bounds.tolist())
                (self.output / 'clutter_clearance_failure.json').write_text(json.dumps(evidence) + '\n')
            raise


def prior_clearance_bounds(output, scene, replay_trajectory=None):
    attempts = output.parent
    history_path = attempts.parent / 'history.json'
    if not history_path.is_file():
        return [], set()
    history = json.loads(history_path.read_text()).get(scene['session_id'], [])
    exclusions = []
    replay_exclusions = []
    replay_links = set()
    for row in reversed(history):
        directory = Path(row['directory'])
        evidence = directory / 'clutter_clearance_failure.json'
        captured_scene = directory / 'scene_smoke.json'
        if directory.parent != attempts or not evidence.is_file() or not captured_scene.is_file():
            continue
        if json.loads(captured_scene.read_text())['native_layout'] != scene['native_layout']:
            continue
        conflict = json.loads(evidence.read_text())
        low, high = np.asarray(conflict['bounds_world_m'])
        bounds = [low - .012, high + .012]
        if replay_trajectory is not None and str(replay_trajectory.parent) in row.get('options', []):
            replay_exclusions.append(bounds)
            replay_links.add(conflict['prim_path'])
        elif len(exclusions) < 4:
            exclusions.append(bounds)
        if len(replay_exclusions) >= 12 or (replay_trajectory is None and len(exclusions) >= 4):
            break
    return replay_exclusions + exclusions, replay_links


def prior_clutter_plan(output, scene, table_style, expected_assets):
    """Reuse a failed layout's asset choices and positions for minimal repair."""
    attempts = Path(output).parent
    history_path = attempts.parent / 'history.json'
    if not history_path.is_file():
        return None
    try:
        history = json.loads(history_path.read_text()).get(scene['session_id'], [])
    except (OSError, json.JSONDecodeError):
        return None
    for row in reversed(history):
        directory = Path(row.get('directory', ''))
        if directory.parent != attempts:
            continue
        evidence = directory / 'clutter_clearance_failure.json'
        source = directory / 'hard_scene.json'
        captured_scene = directory / 'scene_smoke.json'
        if not evidence.is_file() or not source.is_file() or not captured_scene.is_file():
            continue
        try:
            old_scene = json.loads(captured_scene.read_text())
            old_plan = json.loads(source.read_text())
            items = old_plan['distractors']
            ids = [item['asset']['id'] for item in items]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            continue
        if (old_scene.get('native_layout') != scene['native_layout']
                or old_plan.get('table', {}).get('style') != table_style
                or not 9 <= len(items) <= 11
                or not set(ids).issubset(expected_assets)):
            continue
        return old_plan
    return None


def apply_profile(env, output, scene, *, clutter_retry=0, replay_plan_path=None, allow_original=True, placement_variant=0, replay_trajectory=None):
    reference = scene['human_reference']
    index = reference['episode_index']
    placement, bounds, objects = scene_placement(env)
    if abs(placement['tabletop_z'] - OFFICIAL_TABLETOP_HEIGHT_M) > .002:
        raise ValueError(f'Unexpected native tabletop height: {placement["tabletop_z"]}')
    split = 'train' if index < 50 else 'eval'
    batch_tag = os.environ.get('ICL007_BATCH_TAG')
    four_sides = batch_tag in SURROUND_BATCHES
    compact = batch_tag == COMPACT_BATCH
    size_policy = COMPACT_POLICY if compact else CLUTTER_SIZE_POLICY
    enlarge = four_sides or batch_tag == 'fast30_clutter'
    table_style = TABLE_STYLE_MAP.get(reference['table_style'], reference['table_style'])
    cfg = shared.HardSceneConfig(
        table_styles=(table_style,), distractor_count=(9, 11),
        distractor_asset_ids=TRAIN if split == 'train' else EVAL,
        clutter_split=split, distractor_scale=(.65, .85), clearance_m=.04,
        catalog_path=str(CATALOG))
    camera = env._official_scene_profile.camera
    if four_sides:
        # Replace the broad sampler exclusion for the entire workspace with
        # the existing link and bowl exclusions. RuntimeGuard checks actual
        # robot and bowl geometry along the executed trajectory.
        robot_regions = placement['protected_regions'][1:-(len(bounds) + 1)]
        def with_bowl_margin(margin):
            bowl_regions = [np.r_[np.asarray(low)[:2] - margin,
                                  np.asarray(high)[:2] + margin].tolist() for low, high in bounds]
            return {**placement, 'protected_regions': [*robot_regions, *bowl_regions]}

        surround_placement = with_bowl_margin(.07)
        # The compact ICL007 clutter is intentionally close to the bowls.
        # Keep a 2 cm physical gap for this last-resort packing region while
        # leaving the wider 7 cm placement preferred for ordinary layouts.
        compact_fallback = with_bowl_margin(.020)
        # A measured conflict's world coordinates are meaningful for the same
        # bowl layout. An actual replay also provides its own motion envelope.
        # A trajectory with different joint commands can cross different areas.
        exclusions, replay_links = (
            prior_clearance_bounds(Path(output), scene, replay_trajectory) if compact else ([], set()))
        clearance_trajectory = replay_trajectory
        if clearance_trajectory is not None:
            from shared_runtime.native_x5 import robot_root
            from shared_runtime.x5_kinematics import X5Kinematics

            stage = env.scene_manager.stage
            bowl_points = {label: visible_mesh_points(stage, objects[label].prim_path)
                           for label in ('bottle', 'cup')}
            roots = [robot_root(key, stage) for key in env.robot_manager.robot_key]
            wrist_parts = [wrist_mesh_points(stage, root) for root in roots]
            urdf = ROOT / 'assets/Robots/x5/X5A.urdf'
            proximal_geometry = chain = None
            if any(f'{root}/link{link}' in replay_links for root in roots for link in range(1, 6)):
                chain = X5Kinematics(urdf, (0., 0., 0.), (1., 0., 0., 0.))
                proximal_geometry = proximal_link_geometry(env, stage, roots, chain, replay_links)
            swept = recorded_motion_bounds(
                clearance_trajectory, urdf, placement['tabletop_z'], bowl_points,
                wrist_parts=wrist_parts, proximal_geometry=proximal_geometry, chain=chain)
            exclusions.extend(swept)
        if exclusions:
            surround_placement['motion_swept_bounds'] = exclusions
            compact_fallback['motion_swept_bounds'] = exclusions

    def place_around_bowls(plan, packing_seed, *, tight=False, outside_outline=True):
        placement_seed = packing_seed + 10007 * placement_variant
        regions = compact_fallback if tight else surround_placement
        options = dict(compact=compact, prioritize_visible_edges=placement_variant >= 8)
        if not outside_outline:
            return surround(plan, regions, bounds, camera, placement_seed, **options)
        try:
            return surround(plan, regions, bounds, camera, placement_seed,
                            outside_outline=True, **options)
        except ValueError:
            return surround(plan, regions, bounds, camera, placement_seed, **options)

    seed = scene['seed'] + 1000 * clutter_retry
    evidence = json.loads((ROOT / 'layouts/human_hard_clutter.json').read_text())[scene['session_id']]

    def sampler(s, **kwargs):
        if not enlarge:
            plan = sample_scene(s, task_bounds=bounds, camera=camera, **kwargs)
        else:
            packing_config = replace(kwargs.pop('config'), distractor_scale=SCALE_RANGE,
                                     clearance_m=.010 if compact else .022)
            packing_seeds = [s, s + 1000003, s + 2000006]
            if compact:
                packing_seeds.extend((s + 3000009, s + 4000012))
                packing_seeds = [seed + 100003 * placement_variant for seed in packing_seeds]
            previous = prior_clutter_plan(
                Path(output), scene, table_style,
                set(TRAIN if split == 'train' else EVAL)) if compact else None
            for attempt, packing_seed in enumerate(packing_seeds):
                # When large, four-sided Hard props repeatedly cannot fit in
                # the measured clearance regions, keep the final compact
                # searches at the supported low end of the requested count.
                # Nine remains within the task's "about ten" props per
                # episode, while retaining the same asset pool and metric size.
                config = (replace(packing_config, distractor_count=(9, 9))
                          if compact and attempt >= 2 else packing_config)
                tight = compact and attempt >= 2
                # Only the initial draft uses the shared broad pickup corridor.
                # Difficult layouts use the same local regions for the draft
                # and for the final four-sided placement. Swept checks still
                # apply to the final placement, including on replay.
                draft_kwargs = (dict(kwargs, protected_regions=compact_fallback['protected_regions'])
                                if tight else kwargs)
                try:
                    plan = sample_scene(packing_seed, task_bounds=bounds, camera=camera,
                                        config=config, **draft_kwargs)
                    plan = align_clutter(plan, evidence, bounds, camera,
                                         scene['human_table_registration_xy_scale'])
                    if four_sides:
                        if previous is not None and attempt == 0:
                            plan['distractors'] = json.loads(json.dumps(previous['distractors']))
                            plan['clutter_repair_source_sha256'] = previous['plan_sha256']
                        plan = place_around_bowls(plan, packing_seed, tight=tight)
                    break
                except ValueError as error:
                    if not str(error).startswith(('Cannot fit a visually distributed clutter set',
                                                  'Cannot fit four-sided clutter',
                                                  'Four-sided placement',
                                                  'Hard clutter requires four distinct objects')):
                        raise
                    if packing_seed == packing_seeds[-1]:
                        raise
            plan.update(seed=s, clutter_packing_seed=packing_seed,
                        clutter_size_policy=size_policy)
            if packing_seed != s:
                plan['table'] = table_appearance.sample_table_appearance(s, {'styles': [table_style]})
            plan.pop('plan_sha256', None)
            plan['plan_sha256'] = digest(plan)
            return plan
        return align_clutter(plan, evidence, bounds, camera,
                             scene['human_table_registration_xy_scale'])

    if allow_original and replay_plan_path is None and scene['source_shift_xy_m'] == [0., 0.] and scene['target_shift_xy_m'] == [0., 0.]:
        original = ROOT / 'hard_collection/episodes' / scene['session_id'] / 'hard_scene.json'
        if original.is_file():
            prior = json.loads(original.read_text())
            original_episode = json.loads(original.with_name('episode.json').read_text())
            if (prior['seed'] == seed and prior['table']['style'] == table_style
                    and original_episode['human_table_registration_xy_scale'] == scene['human_table_registration_xy_scale']
                    and original_episode.get('target_shift_xy_m') == scene['target_shift_xy_m']
                    and prior['catalog']['sha256'] == sha256(CATALOG.read_bytes()).hexdigest()
                    and prior['config']['distractor_asset_ids'] == list(TRAIN if split == 'train' else EVAL)
                    and prior['config']['distractor_scale'] == [.65,.85]
                    and prior['policy_version'] == shared.POLICY_VERSION
                    and prior['placement_policy'] == PLACEMENT_POLICY):
                replay_plan_path = original
    if replay_plan_path is None:
        plan = shared.apply_hard_scene(
            env, output, seed, episode_index=index, batch_seed=BATCH_SEED, config=cfg,
            scene_sampler=sampler,
            preserve_failed_layer=True, **placement)
    else:
        plan = json.loads(Path(replay_plan_path).read_text())
        if plan['table']['style'] != table_style:
            plan['table'] = table_appearance.sample_table_appearance(
                plan['table']['seed'], {'enabled': True, 'styles': [table_style]})
        plan['config']['table_styles'] = [table_style]
        plan['human_clutter_registration_xy_scale'] = scene['human_table_registration_xy_scale']
        plan['lighting_generalization'] = hard_lighting_assignment(index, BATCH_SEED)
        if enlarge and not four_sides and plan.get('clutter_size_policy') != CLUTTER_SIZE_POLICY:
            try:
                plan = resize_plan(plan, placement, bounds, camera, seed)
            except ValueError:
                # Some densely packed scenes need new clutter positions to
                # accommodate larger props. Reuse the shared scene sampler.
                return apply_profile(env, output, scene, clutter_retry=clutter_retry,
                                     allow_original=False, placement_variant=placement_variant,
                                     replay_trajectory=replay_trajectory)
        if four_sides:
            try:
                # Replay variants after the initial placement use the compact
                # four-sided packing region. This keeps the required clutter
                # close to both bowls while avoiding the overly broad margin
                # that can make otherwise valid layouts impossible to pack.
                plan = place_around_bowls(
                    plan, seed, tight=placement_variant >= 1,
                    outside_outline=not compact)
                plan['clutter_size_policy'] = size_policy
            except ValueError:
                return apply_profile(env, output, scene, clutter_retry=clutter_retry,
                                     allow_original=False, placement_variant=placement_variant,
                                     replay_trajectory=replay_trajectory)
        plan.pop('plan_sha256', None)
        plan['plan_sha256'] = digest(plan)
        replay_config = shared.HardSceneConfig(
            table_styles=(table_style,),
            distractor_count=tuple(plan['config']['distractor_count']),
            distractor_scale=tuple(plan['config']['distractor_scale']),
            distractor_asset_ids=tuple(plan['config']['distractor_asset_ids']),
            clutter_split=plan['config']['clutter_split'],
            clearance_m=plan['config']['clearance_m'],
            catalog_path=plan['config']['catalog_path'])

        def replay_sampler(seed, **kwargs):
            if seed != plan['seed']:
                raise ValueError('Replay plan seed differs from the human episode seed')
            return json.loads(json.dumps(plan))

        plan = shared.apply_hard_scene(
            env, output, seed, episode_index=index, batch_seed=BATCH_SEED,
            config=replay_config, scene_sampler=replay_sampler,
            preserve_failed_layer=True, **placement)
    if four_sides:
        target_rectangles = [head_rectangle(*bound, camera) for bound in bounds]
        actual = [head_rectangle(*item['actual_bounds_world_m'], camera) for item in plan['distractors']]
        if compact:
            for a, b in combinations(plan['distractors'], 2):
                low_a, high_a = np.asarray(a['actual_bounds_world_m'])
                low_b, high_b = np.asarray(b['actual_bounds_world_m'])
                if np.all(np.minimum(high_a, high_b) > np.maximum(low_a, low_b)):
                    raise ValueError(f"Compact clutter meshes overlap: {a['asset']['id']} and {b['asset']['id']}")
        for rect, item in zip(actual, plan['distractors']):
            require_in_frame(rect, item['asset']['id'], margin=0.)
        try:
            plan['clutter_surround'] = coverage(actual, target_rectangles, outside_outline=True, nearest=compact)
        except ValueError:
            plan['clutter_surround'] = coverage(actual, target_rectangles, nearest=compact)
            plan['clutter_outside_bowl_outline'] = False
        plan['clutter_placement_variant'] = placement_variant
        (Path(output) / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
    scene.update(hard_scene=plan, dataset_split='hard', hard_episode_index=index,
                 hard_clutter_seed=seed, hard_table_style=table_style,
                 hard_visual_policy=size_policy if enlarge else 'icl007_nas_original_v1',
                 hard_replay_preserved_clutter_layout=(replay_plan_path is not None and all(
                     item.get('resize_offset_m', 0.) == 0. and item.get('surround_offset_m', 0.) == 0.
                     for item in plan['distractors']
                 )))


def validate_hard_profile(episode, plan, record):
    index = record['episode_index']
    split = 'train' if index < 50 else 'eval'
    expected_assets = TRAIN if split == 'train' else EVAL
    recorded_pool = tuple(plan['config']['distractor_asset_ids'])
    batch_tag = os.environ.get('ICL007_BATCH_TAG')
    scaled = batch_tag in ('fast30_clutter', *SURROUND_BATCHES)
    compact = batch_tag == COMPACT_BATCH
    expected_scale = SCALE_RANGE if scaled else (.65, .85)
    if compact:
        expected_scale = COMPACT_SCALE_RANGE
    allowed_pools = (expected_assets,)
    if compact and split == 'eval':
        # A previous compact-worker revision omitted the xylophone.
        allowed_pools += (tuple(asset for asset in EVAL if asset != 'xylophone'),)
    if scaled:
        if plan.get('clutter_size_policy') != (COMPACT_POLICY if compact else CLUTTER_SIZE_POLICY) or any(
                not np.allclose(item['size_m'], np.asarray(item['asset']['size_m']) * item['scale'])
                or (compact and not np.isclose(item['scale'], compact_scale(item['asset'])))
                or len(item.get('actual_bounds_world_m', [])) != 2
                for item in plan['distractors']):
            raise ValueError('Hard clutter dimensions differ from the size revision')
    if batch_tag in SURROUND_BATCHES:
        if plan.get('clutter_surround_policy') != CLUTTER_SURROUND_POLICY:
            raise ValueError('Hard clutter requires coverage on all four sides')
        targets = [head_rectangle(*bound) for bound in plan['head_view_validation']['task_bounds_world_m']]
        actual = [head_rectangle(*item['actual_bounds_world_m']) for item in plan['distractors']]
        for rect, item in zip(actual, plan['distractors']):
            require_in_frame(rect, item['asset']['id'], margin=0.)
        coverage(actual, targets)
    assets = [item['asset']['id'] for item in plan['distractors']]
    assignment = hard_lighting_assignment(index, BATCH_SEED)
    expected_color = assignment['color_rgb'] or [1., 1., 1.]
    lights = plan['lighting']
    if (episode['hard_episode_index'] != index or plan['policy_version'] != shared.POLICY_VERSION
            or plan['placement_policy'] != PLACEMENT_POLICY
            or plan['head_view_validation']['status'] != 'passed'):
        raise ValueError('Hard scene or placement policy differs from shared runtime')
    if (plan['lighting_generalization'] != assignment or len(lights) != 1
            or lights[0]['prim_path'] != ICL053_DOME_PATH
            or lights[0]['actual_color_rgb'] != expected_color
            or lights[0]['actual_intensity'] != 1000. or lights[0]['actual_exposure_ev'] != 0.):
        raise ValueError('Hard lighting differs from the fixed shared schedule')
    if (abs(plan['placement']['tabletop_z'] - OFFICIAL_TABLETOP_HEIGHT_M) > .002
            or plan['applied_table']['physics_modified'] is not False
            or not plan['applied_table']['table_path'].startswith('/World/envs/env_0/Table/')):
        raise ValueError('Hard tabletop is not the native table at the shared height')
    expected_table_style = TABLE_STYLE_MAP.get(record['table_style'], record['table_style'])
    allowed_table_styles = (
        'red_white_diamond', 'sage_white_woven', 'yellow_white_woven',
        'beige', 'purple', 'blue',
    )
    if (plan['table']['style'] != expected_table_style
            or plan['table']['style'] not in allowed_table_styles
            or plan['config']['clutter_split'] != split
            or tuple(plan['config']['distractor_scale']) != expected_scale
            or recorded_pool not in allowed_pools
            or not 9 <= len(assets) <= 11 or len(set(assets)) != len(assets)
            or not set(assets).issubset(recorded_pool)
            or plan['distractor_physics'] != 'visual_only_no_collisions'):
        raise ValueError('Hard distractors differ from the shared placement and task pool')
    if any(not expected_scale[0] <= float(item['scale']) <= expected_scale[1] for item in plan['distractors']):
        raise ValueError('ICL007 distractor scale is outside its task-specific range')


def make_table_texture_portable(output, plan):
    """Make the exported layer resolve the texture next to it after copying."""
    filename = plan['table']['texture_file']
    if not filename:
        return
    path = output / plan['overrides_file']
    relative = f'@./{filename}@'
    layer = path.read_text().replace(f'@{(output / filename).resolve()}@', relative)
    layer = layer.replace(f'@{filename}@', relative)
    if relative not in layer:
        raise ValueError('Hard scene layer has no episode-relative table texture')
    path.write_text(layer)
    plan['overrides_sha256'] = sha256(path.read_bytes()).hexdigest()
    (output / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
