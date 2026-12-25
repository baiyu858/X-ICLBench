"""ICL037 Hard scenes built on the shared RoboDojo runtime."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from expert import TARGETS
from shared_runtime import hard_scene
from shared_runtime.clutter_selection import build_task_clutter_pool, clutter_config_for_episode, episode_split
from shared_runtime.distractor_assets import file_sha256, load_distractor_catalog
from shared_runtime.hard_camera_layout import HeadCamera, ReferenceWorkspace, _overlap
from shared_runtime.hard_quality import QualityLimits, assess_rendered_layout, require_asset_quality
from shared_runtime.hard_workspace import link_points

POLICY = 'icl037_solid_native_table_surround_v2'
CATALOG = Path(hard_scene.__file__).parent / 'assets/distractors/unified/catalog.json'
BATCH_SEED = 370437
TRAIN = ('notebook', 'phone', 'key', 'starfruit', 'mandarin', 'pink_cup', 'mango',
         'green_pepper', 'building_block_blue', 'plug', 'ceramic_cup', 'tape_roll',
         'remote_control', 'earbud_case', 'carrot')
EVAL = ('calculator', 'toy_car', 'alarm_clock', 'stapler', 'screwdriver', 'milk_carton',
        'rubiks_cube', 'mouse', 'perfume', 'gamepad', 'scissors', 'pencil_case',
        'headphones', 'glasses', 'green_long_pepper')
EXCLUDED = ('toaster', 'plate_pale_green', 'plate_blue')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pool():
    return build_task_clutter_pool('ICL037', train_ids=TRAIN, eval_ids=EVAL,
                                  exclude_ids=EXCLUDED, seed=BATCH_SEED, catalog_path=CATALOG)


def slot_count(slot, seed):
    # Evaluation is deliberately denser across otherwise identical protocols.
    return (10 if episode_split(slot) == 'eval' else 9) + int(digest([slot, seed])[:8], 16) % 2


def source_chains(episode, source):
    positions = [[], []]
    trajectory = source / 'trajectory.jsonl'
    if trajectory.is_file():
        with trajectory.open() as stream:
            for index, line in enumerate(stream):
                if index % 8 == 0:
                    for samples, robot in zip(positions, json.loads(line)['robots'], strict=True):
                        samples.append(robot['positions'][:6])
    else:
        # A new cuRobo plan writes commands before its first RGB/PhysX replay.
        with (source / 'commands.jsonl').open() as stream:
            for index, line in enumerate(stream):
                if index % 8 == 0:
                    controls = json.loads(line)
                    for arm, samples in zip(('left', 'right'), positions, strict=True):
                        samples.append(controls[f'{arm}_arm_joint_state']['position'])
    return [link_points(arm.kine, q) for arm, q in zip(episode.arms, positions, strict=True)]


def target_rectangles(camera, objects):
    rectangles = []
    for obj in objects.values():
        lo, hi = np.asarray(obj['low']), np.asarray(obj['high'])
        center = (lo + hi) / 2
        center[2] = lo[2]
        visible, _ = camera.boxes(center[None, :], hi - lo, np.zeros(1))
        rectangles.append(visible[0])
    return np.asarray(rectangles)


def sectors(offsets):
    horizontal = np.abs(offsets[:, 0]) >= np.abs(offsets[:, 1])
    return np.where(horizontal, np.where(offsets[:, 0] < 0, 0, 1),
                    np.where(offsets[:, 1] < 0, 2, 3))


def surrounding(centers, target):
    offsets = np.asarray(centers, dtype=float).reshape(-1, 2) - target
    distances = np.linalg.norm(offsets, axis=1)
    # The wide left layouts place the rack by the image boundary and the left
    # X5 base. Evaluate the open tabletop arc without demanding objects under it.
    edge = bool(target[0] <= 110 or target[0] >= 530 or target[1] >= 365)
    radius, close_radius, empty_limit = (230, 165, 235) if edge else (190, 162, 225)
    nearby = (distances >= 25) & (distances <= radius)
    counts = np.bincount(sectors(offsets[nearby]), minlength=4).tolist()
    azimuth = np.arctan2(offsets[nearby, 1], offsets[nearby, 0])
    angles = np.sort(azimuth)
    gap = float(np.rad2deg(np.diff(np.r_[angles, angles[:1]+2*np.pi]).max())) if len(angles) else 360.
    octants = np.unique(np.floor((azimuth + np.pi/8)/(np.pi/4)) % 8)
    close = int(np.count_nonzero(nearby & (distances <= close_radius)))
    if edge:
        directions = len(octants) >= 3 and sum(bool(count) for count in counts) >= 2
    else:
        directions = sum(bool(count) for count in counts) >= 3
    passed = sum(counts) >= 4 and directions and gap <= empty_limit and close >= 2
    return dict(passed=passed, target_center_xy=target.tolist(), nearby_count=sum(counts),
                nearby_by_direction=dict(zip(('left', 'right', 'above', 'below'), counts, strict=True)),
                octants=len(octants), close_count=close, maximum_empty_angle_deg=gap,
                nearby_radius_px=radius, close_radius_px=close_radius, allowed_empty_angle_deg=empty_limit,
                table_edge_arc=edge)


def sampler(camera, chains, objects, count):
    """Pack certified metric assets with the shared swept-link and projection checks."""
    targets = target_rectangles(camera, objects)
    bread_boxes = target_rectangles(camera, {key: objects[key] for key in TARGETS})
    bread_center = (bread_boxes[:, :2] + bread_boxes[:, 2:]).mean(axis=0) / 2
    target_area = np.prod(targets[:, 2:] - targets[:, :2], axis=1)
    nearby_px = surrounding([], bread_center)['nearby_radius_px'] - 12

    def sample(seed, *, episode_index, batch_seed, table_bounds_xy, tabletop_z,
               protected_regions, light_paths, config):
        catalog = load_distractor_catalog(config.catalog_path)
        assets = [item for item in catalog['assets'] if item['id'] in config.distractor_asset_ids]
        bounds = np.asarray(table_bounds_xy)
        boxes = np.asarray(protected_regions)
        workspace = ReferenceWorkspace(chains, bounds, tabletop_z,
                                       max(a['size_m'][2] for a in assets) * config.distractor_scale[1])
        rng = hard_scene._rng(seed, POLICY + '_packing')
        best = None
        best_length = 0
        best_surrounding = None
        for draw in range(80):
            focused = draw >= 20
            selection = rng.choice(len(assets), count, replace=False)
            specs = [(assets[i], float(rng.uniform(*config.distractor_scale))) for i in selection]
            specs.sort(key=lambda pair: np.prod(np.asarray(pair[0]['size_m'])[:2]) * pair[1]**2,
                       reverse=True)
            if focused and draw % 2:
                # In a tight scene put compact objects in its few close gaps
                # before filling the surrounding open table with wider assets.
                specs = specs[-4:][::-1] + specs[:-4]
            placed, image_boxes, world_boxes = [], [], []
            for asset, scale in specs:
                size = np.asarray(asset['size_m']) * scale
                radius = float(np.linalg.norm(size[:2]) / 2)
                centers = np.column_stack([rng.uniform(bounds[:2], bounds[2:], (1100, 2)),
                                           np.full(1100, tabletop_z)])
                yaw = rng.uniform(-180, 180, len(centers))
                image, depth = camera.boxes(centers, size, yaw)
                image_area = np.prod(image[:, 2:] - image[:, :2], axis=1)
                angle = np.deg2rad(yaw)
                c, s = np.abs(np.cos(angle)), np.abs(np.sin(angle))
                half = np.column_stack([c*size[0]+s*size[1], s*size[0]+c*size[1]]) / 2
                lo, hi = centers[:, :2] - half, centers[:, :2] + half
                valid = (depth > .04) & np.all(image[:, :2] >= 10, axis=1)
                valid &= np.all(image[:, 2:] <= [camera.width - 10, camera.height - 10], axis=1)
                valid &= image_area >= 180
                valid &= np.all(lo >= bounds[:2]+.018, axis=1) & np.all(hi <= bounds[2:]-.018, axis=1)
                previous = np.asarray([*boxes, *world_boxes])
                gap = np.maximum(np.maximum(previous[None, :, :2] - hi[:, None, :],
                                            lo[:, None, :] - previous[None, :, 2:]), 0)
                valid &= np.all(np.linalg.norm(gap, axis=2) > config.clearance_m, axis=1)
                target_overlap = _overlap(image, targets)
                valid &= np.all(target_overlap <= .16*np.minimum(image_area[:, None], target_area), axis=1)
                if image_boxes:
                    prior = np.asarray(image_boxes)
                    prior_area = np.prod(prior[:, 2:] - prior[:, :2], axis=1)
                    valid &= np.all(_overlap(image, prior) <= .23*np.minimum(image_area[:, None], prior_area), axis=1)
                candidates = np.flatnonzero(valid)
                if not len(candidates):
                    break
                offsets = (image[:, :2] + image[:, 2:])/2 - bread_center
                distances = np.linalg.norm(offsets, axis=1)
                near = (distances >= 27) & (distances <= nearby_px)
                center_sides = sectors(offsets)
                previous_centers = [(box[:2]+box[2:])/2 for box in image_boxes]
                sides = tuple(surrounding(previous_centers, bread_center)['nearby_by_direction'].values())
                mark = np.asarray(sides)[center_sides]
                # Favor the unoccupied sides of the pickup region while leaving
                # room for smaller objects to fill constrained spaces later.
                score = 1300*np.log1p(image_area/700) + 3100*near/(1.+mark)
                score += 650*(distances < 140) - 3*distances + rng.uniform(0, 1300, len(centers))
                if focused:
                    score += near * (3200 - distances*11) + 1000*(distances < 134)
                    if previous_centers:
                        relative = np.asarray(previous_centers) - bread_center
                        local = relative[np.linalg.norm(relative, axis=1) <= nearby_px]
                        if len(local):
                            angles = np.arctan2(offsets[:, 1], offsets[:, 0])
                            previous_angles = np.arctan2(local[:, 1], local[:, 0])
                            separation = np.abs((angles[:, None] - previous_angles + np.pi) % (2*np.pi) - np.pi)
                            score += 2200*near*np.minimum(separation.min(axis=1), 2.)
                order = candidates[np.argsort(-score[candidates])]
                feasible = None
                for group in np.array_split(order, max(1, (len(order) + 19) // 20)):
                    clear = workspace.candidate_clearance(centers[group], size, radius, yaw[group])
                    good = np.flatnonzero(clear >= config.clearance_m+.035)
                    if len(good):
                        feasible = int(group[good[0]]), min(1., float(clear[good[0]]))
                        break
                if feasible is None:
                    break
                index, clearance = feasible
                placed.append(dict(asset=asset, scale=scale, size_m=size.tolist(),
                                   position_xyz_m=centers[index].tolist(), yaw_deg=float(yaw[index]),
                                   footprint_radius_m=radius, workspace_clearance_lower_bound_m=clearance))
                image_boxes.append(image[index])
                world_boxes.append(np.r_[lo[index], hi[index]])
            best_length = max(best_length, len(placed))
            if len(placed) == count:
                placement = surrounding([(box[:2]+box[2:])/2 for box in image_boxes], bread_center)
                if best_surrounding is None or (
                        placement['nearby_count'], -placement['maximum_empty_angle_deg']) > (
                        best_surrounding['nearby_count'], -best_surrounding['maximum_empty_angle_deg']):
                    best_surrounding = placement
                if not placement['passed']:
                    continue
                score = sum(float(np.prod(b[2:] - b[:2])) for b in image_boxes)
                score += 1700 * placement['nearby_count'] + 1000 * placement['close_count']
                if best is None or score > best[0]:
                    best = score, placed, draw, placement
                if draw >= 4:
                    break
        if best is None:
            raise ValueError(f'Hard slot {episode_index}: wanted {count} items, placed up to {best_length}; '
                             f'last complete surrounding assessment: {best_surrounding}')
        plan = hard_scene.sample_hard_scene(seed, episode_index=episode_index, batch_seed=batch_seed,
            table_bounds_xy=table_bounds_xy, tabletop_z=tabletop_z, protected_regions=protected_regions,
            light_paths=light_paths, config=replace(config, distractor_count=(0, 0)))
        table = plan['table']
        table['palette_source'] = table['style']
        plan.update(config=vars(config), distractors=best[1], placement_policy=POLICY,
                    catalog={key: catalog[key] for key in ('path', 'sha256', 'schema_version')},
                    head_camera=camera.record(), clearance_point_count=len(workspace.points),
                    requested_distractor_count=count, selected_pool_draw=best[2], projected_surrounding=best[3])
        plan.pop('plan_sha256')
        plan['plan_sha256'] = digest(plan)
        return plan
    return sample


def applied(episode, scene, source, slot, seed, preflight=None):
    from shared_runtime.hard_scene_usd import world_bounds
    output = episode.args.output_dir
    env = episode.native_env
    table = env.scene_manager._tables[0].prim_path
    low, high = world_bounds(episode.stage, table)
    previous_plan = (preflight or source) / 'hard_scene.json'
    slot_config = clutter_config_for_episode(pool(), slot, catalog_path=CATALOG,
                                              clearance_m=.023, distractor_scale=(.90, 1.08))
    objects = scene['objects']
    regions = [np.r_[obj['low'][:2], obj['high'][:2]].tolist() for obj in objects.values()]
    episode.result['camera_profile'] = episode.result['scene_profile']['camera_profile']
    camera = HeadCamera.from_episode(episode)
    if previous_plan.is_file():
        stored = json.loads(previous_plan.read_text())
        fields = ('applied_table', 'catalog', 'distractors', 'lighting', 'overrides_file', 'overrides_sha256')
        def resample(_seed, **_parameters):
            plan = {k: v for k, v in stored.items() if k not in fields}
            style = plan['table'].get('palette_source', plan['table']['style'])
            allowed_styles = ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven',
                              'beige', 'purple', 'blue')
            if style not in allowed_styles:
                raise ValueError(f'Unsupported Hard tabletop style: {style}')
            from shared_runtime.table_appearance import sample_table_appearance
            appearance = sample_table_appearance(seed, {'styles': [style]})
            appearance['palette_source'] = style
            for key in ('texture_seed', 'base_color_rgb'):
                appearance[key] = plan['table'][key]
            plan['table'] = appearance
            plan['distractors'] = [{k: v for k, v in item.items() if k not in ('prim_path', 'actual_bounds_world_m')}
                                   for item in stored['distractors']]
            plan['catalog'] = {k: v for k, v in stored['catalog'].items() if k != 'snapshot_file'}
            plan.pop('plan_sha256', None)
            plan['plan_sha256'] = digest(plan)
            return plan
    else:
        resample = sampler(camera, source_chains(episode, source), objects, slot_count(slot, BATCH_SEED))
    plan = hard_scene.apply_hard_scene(env, output, seed, episode_index=slot, batch_seed=BATCH_SEED,
        table_bounds_xy=np.r_[low[:2], high[:2]].tolist(), tabletop_z=float(high[2]),
        protected_regions=regions, config=slot_config, scene_sampler=resample, preserve_failed_layer=True)
    new_low, new_high = world_bounds(episode.stage, table)
    if not (np.array_equal(low, new_low) and np.array_equal(high, new_high)):
        raise ValueError('Native table geometry changed')
    if previous_plan.is_file():
        if (plan['table']['style'] != stored['table'].get('palette_source', stored['table']['style'])
                or plan['lighting_generalization'] != stored['lighting_generalization']
                or plan['catalog']['sha256'] != stored['catalog']['sha256']):
            raise ValueError('Replayed Hard scene changed its palette, lighting or clutter catalog')
    if previous_plan.is_file() and preflight is None:
        workspace = ReferenceWorkspace(source_chains(episode, source), plan['placement']['table_bounds_xy'],
                                       float(high[2]), max(item['size_m'][2] for item in plan['distractors']))
        clearances = {}
        for item in plan['distractors']:
            clearance, = workspace.candidate_clearance(np.asarray([item['position_xyz_m']]),
                item['size_m'], item['footprint_radius_m'], np.asarray([item['yaw_deg']]))
            clearances[item['asset']['id']] = min(1., float(clearance))
        minimum = min(clearances.values())
        if minimum < .052:
            raise ValueError(f'Recorded Hard robot motion approached clutter within {minimum:.3f} m')
        episode.result['hard_recorded_motion_clearance'] = dict(
            method='captured_joint_trajectory_link_capsules', minimum_m=minimum, per_asset_m=clearances)
    episode.result.update(hard_slot=slot, hard_seed=seed, hard_split=episode_split(slot),
                          hard_policy=POLICY, hard_scene_sha256=file_sha256(output/'hard_scene.json'),
                          hard_plan_sha256=plan['plan_sha256'], tabletop_z_m=float(high[2]),
                          hard_clutter_count=len(plan['distractors']),
                          hard_table_palette=plan['table']['palette_source'],
                          hard_lighting=plan['lighting_generalization']['color_name'])
    if not episode.capture:
        measure(episode, plan, objects, table)


def measure(episode, plan, objects, table):
    import imageio.v2 as imageio
    import omni.replicator.core as rep
    from isaacsim.core.utils.semantics import add_update_semantics
    from pxr import Usd, UsdGeom
    from shared_runtime.hard_scene_usd import exact_visible_bounds

    env, stage = episode.native_env, episode.stage
    output = episode.args.output_dir
    clutter = plan['distractors']
    groups = [('table', table)]
    groups.extend(('task_'+key, obj['prim_path']) for key, obj in objects.items())
    groups.extend(('clutter_'+str(i), item['prim_path']) for i, item in enumerate(clutter))
    with Usd.EditContext(stage, env._shared_hard_layer[1]):
        for label, path in groups:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if prim.IsA(UsdGeom.Gprim) and not prim.IsInstanceProxy():
                    add_update_semantics(prim, label, type_label='icl037_hard', suffix='ICL037Hard')
    index = env.camera_manager.camera_names[0].index('cam_head')
    camera = env.camera_manager.cameras[0][index]
    product = rep.create.render_product(camera.prim_path, (640, 480))
    color = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu', do_array_copy=True)
    semantics = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', device='cpu', do_array_copy=True,
                    init_params=dict(semanticTypes=['icl037_hard'], colorize=False))
    color.attach(product)
    semantics.attach(product)
    try:
        # Match the recorder's render-only warmup; do not advance physics.
        for _ in range(12):
            env.render()
        rgb = np.asarray(color.get_data())
        payload = semantics.get_data()
        mask = np.asarray(payload['data']).squeeze()
        if rgb.shape[:2] != (480, 640) or mask.shape != (480, 640):
            raise ValueError(f'Hard RGB and semantic dimensions: {rgb.shape}, {mask.shape}')
        labels = payload['info']['idToLabels']
        def pixels(label):
            return np.isin(mask, [int(key) for key, value in labels.items()
                                  if isinstance(value, dict) and value.get('icl037_hard') == label])
        masks = [pixels('clutter_'+str(i)) for i in range(len(clutter))]
        union = np.logical_or.reduce(masks)
        table_mask = pixels('table') | union
        task_px = {key: int(pixels('task_'+key).sum()) for key in objects}
        limits = QualityLimits(max_count=11, min_table_coverage=.035, min_occupied_grid_cells=4)
        occupied = sum(np.count_nonzero(part) >= limits.min_object_pixels
                       for row in np.array_split(union, 3) for part in np.array_split(row, 4, axis=1))
        bounds, contacts, materials = [], [], []
        for item in clutter:
            asset = item['asset']
            sha = file_sha256(asset['resolved_path'])
            require_asset_quality(asset['quality_certificate'], current_sha256=sha)
            low, high = exact_visible_bounds(stage, item['prim_path'])
            bounds.append((low, high))
            contacts.append(dict(id=asset['id'],
                                 minimum_mesh_above_table_m=float(low[2]-plan['placement']['tabletop_z'])))
            materials.append(dict(id=asset['id'], sha256=sha, certificate=asset['quality_certificate']))
        evidence = dict(measurement='actual_rendered_semantic_masks', object_count=len(clutter),
            visible_pixels_per_object={item['asset']['id']: int(p.sum()) for item, p in zip(clutter, masks)},
            visible_pixels_task_objects=task_px,
            clutter_coverage_of_table=float(union.sum()/max(1, table_mask.sum())),
            occupied_grid_cells=int(occupied), mesh_table_contacts=contacts, materials=materials,
            robot_geometry=dict(passed=all(item['workspace_clearance_lower_bound_m'] >= .058
                                           for item in clutter)),
            geometry=dict(passed=all(not np.all(np.minimum(a[1], b[1]) > np.maximum(a[0], b[0]))
                                     for i, a in enumerate(bounds) for b in bounds[i+1:])))
        bread = np.logical_or.reduce([pixels('task_'+key) for key in TARGETS])
        if bread.any() and all(p.any() for p in masks):
            center = np.argwhere(bread).mean(axis=0)[::-1]
            clutter_centers = [np.argwhere(p).mean(axis=0)[::-1] for p in masks]
            evidence['surrounding'] = surrounding(clutter_centers, center)
        else:
            evidence['surrounding'] = dict(passed=False)
        evidence['assessment'] = assess_rendered_layout(evidence, limits=limits)
        if not evidence['surrounding']['passed']:
            evidence['assessment']['issues'].append('clutter_does_not_surround_pickup')
            evidence['assessment']['passed'] = False
        if min(task_px.values()) < limits.min_object_pixels:
            evidence['assessment']['issues'].append('task_object_occluded_or_tiny')
            evidence['assessment']['passed'] = False
        imageio.imwrite(output/'hard_head_rgb.png', rgb[..., :3])
        np.savez_compressed(output/'hard_head_masks.npz', clutter=np.asarray(masks), table=table_mask, labels=mask)
        (output/'hard_layout_quality.json').write_text(json.dumps(evidence, indent=2)+'\n')
        if not evidence['assessment']['passed']:
            raise ValueError(f"Hard visibility rejected: {evidence['assessment']['issues']}, task pixels {task_px}")
        episode.result['hard_quality_passed'] = True
        episode.result['hard_coverage'] = evidence['clutter_coverage_of_table']
    finally:
        color.detach(product)
        semantics.detach(product)
        product.destroy()
