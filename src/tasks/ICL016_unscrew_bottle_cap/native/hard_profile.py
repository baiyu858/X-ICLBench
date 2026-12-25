"""Bind the shared Hard profile to reviewed ICL016 layouts and measured X5 paths."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
import json
from math import tau

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from install_replay import ROOT, read, sha
from scene import ASSETS, REPO
from shared_runtime.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M
from shared_runtime.clutter_selection import build_task_clutter_pool, clutter_config_for_episode
from shared_runtime.hard_scene import POLICY_VERSION, apply_hard_scene, sample_hard_scene
from shared_runtime.hard_lighting import hard_lighting_assignment
from shared_runtime.hard_workspace import LINK_RADIUS_M, clearance_to_distractors, link_points
from shared_runtime.task_hard import digest, head_rectangle, item_bounds, overlap_fraction, scene_placement
from shared_runtime.x5_kinematics import X5Kinematics


BATCH_SEED = 16100
PROFILE = 'icl016_shared_hard'
TRAIN = ('banana', 'lemon', 'pumpkin', 'pink_clip', 'earbud_case', 'coaster', 'eraser',
         'mandarin', 'mango', 'key', 'plug', 'potato', 'strawberry', 'tape_roll', 'wood_block')
EVAL = ('banana', 'lemon', 'pumpkin', 'pink_clip', 'alarm_clock', 'gamepad', 'mouse',
        'rubiks_cube', 'scissors', 'stapler', 'toy_car', 'peach', 'green_long_pepper',
        'earbud_case', 'pen')


@lru_cache(maxsize=1)
def clutter_pool():
    return build_task_clutter_pool(
        'ICL016_unscrew_bottle_cap', train_ids=TRAIN, eval_ids=EVAL,
        exclude_ids=('mineral_water_bottle', 'sealed_water_bottle'), seed=BATCH_SEED)


def measured_chains(env, states):
    from shared_runtime.native_x5 import numpy_value

    joints = [f'joint{i}' for i in range(1, 7)]
    urdf = ASSETS / 'Robots/x5/X5A.urdf'
    chains = []
    for robot, side in zip(env.robot_manager.robot_key, ('left', 'right'), strict=True):
        poses = [next(arm for arm in row['robots'] if arm['arm'] == side) for row in states.values()]
        joint_order = [poses[0]['joint_names'].index(name) for name in joints]
        angles = np.asarray([pose['positions'] for pose in poses])[:, joint_order]
        kine = X5Kinematics(urdf, numpy_value(robot.data.root_pos_w)[0],
                            numpy_value(robot.data.root_quat_w)[0])
        chains.append(link_points(kine, angles))
    return chains


def audit_full_arm_clearance(directory, items, tabletop):
    """Check the saved clutter against every measured PhysX state."""
    from yaml import safe_load

    mounts = safe_load((REPO / 'env_cfg/robot/dual_x5.yml').read_text())['robots']
    angles = {'left': [], 'right': []}
    with (directory / 'trajectory.jsonl').open() as stream:
        for line in stream:
            for arm in json.loads(line)['robots']:
                joints = dict(zip(arm['joint_names'], arm['positions'], strict=True))
                angles[arm['arm']].append([joints[f'joint{i}'] for i in range(1, 7)])
    chains = [link_points(X5Kinematics(ASSETS / 'Robots/x5/X5A.urdf',
                                       mount['default_root_pos'], mount['default_root_rot']), angles[side])
              for side, mount in zip(angles, mounts, strict=True)]
    points = arm_points(chains, tabletop)
    tree = cKDTree(points)
    clearance = float('inf')
    for item in items:
        half_size = np.asarray(item['size_m']) / 2
        center = np.asarray(item['position_xyz_m']) + [0., 0., half_size[2]]
        radius = float(np.linalg.norm(half_size)) + LINK_RADIUS_M + .055
        indices = tree.query_ball_point(center, radius)
        if not indices:
            clearance = min(clearance, .05)
            continue
        delta = points[indices] - center
        yaw = Rotation.from_euler('z', -item['yaw_deg'], degrees=True)
        gap = np.linalg.norm(np.maximum(np.abs(yaw.apply(delta)) - half_size, 0.), axis=1).min()
        clearance = min(clearance, float(gap) - LINK_RADIUS_M - .005)
    if clearance < 0:
        raise ValueError(f'Clutter intersects the measured arm safety envelope: {clearance:.4f} m')
    return clearance


def arm_points(chains, tabletop):
    """Sample the recorded full link chains at 1 cm along each link."""
    points = []
    for chain in chains:
        first, last = chain[:, :-1], chain[:, 1:]
        divisions = int(np.ceil(np.linalg.norm(last - first, axis=-1).max() / .01))
        samples = first[..., None, :] + (last - first)[..., None, :] * np.linspace(0, 1, divisions + 1)[:, None]
        samples = samples.reshape(-1, 3)
        points.append(samples[samples[:, 2] < tabletop + .22])
    return np.concatenate(points)


def distribution(items, bottle):
    delta = np.asarray([item['position_xyz_m'][:2] for item in items]) - bottle
    angles = np.arctan2(delta[:, 1], delta[:, 0]) % tau
    sectors = np.bincount((angles / (tau / 4)).astype(int), minlength=4)
    radii = np.linalg.norm(delta, axis=1)
    angle_gap = np.diff(np.r_[np.sort(angles), angles.min() + tau]).max()
    close = np.bincount((angles[radii <= .29] / (tau / 4)).astype(int), minlength=4)
    return dict(sector_counts=sectors.tolist(), near_sector_counts=close.tolist(),
                nearest_m=float(radii.min()), max_gap_deg=float(np.degrees(angle_gap)))


def opposite_table_side(rects, bottle_x):
    x = (rects[..., 0] + rects[..., 2]) / 2
    return (x >= .62) if bottle_x < .24 else (x <= .38)


def lateral_coverage(rects):
    centers = (rects[..., 0] + rects[..., 2]) / 2
    return [int(np.count_nonzero(centers < .45)), int(np.count_nonzero(centers > .55))]


def projected_rectangles(item, centers, tabletop, camera):
    """Batch form of shared task_hard.head_rectangle for one asset and yaw."""
    low, high = item_bounds({**item, 'position_xyz_m': [0., 0., tabletop]})
    corners = np.asarray(list(product(*zip(low, high))))
    points = corners[None] + np.column_stack((centers, np.zeros(len(centers))))[:, None]
    w, x, y, z = camera.quaternion_wxyz
    local = (points - camera.position) @ Rotation.from_quat([x, y, z, w]).as_matrix()
    depth = -local[..., 2]
    pixels = .5 + local[..., :2] / depth[..., None] * [
        camera.focal_length_mm / camera.horizontal_aperture_mm,
        -camera.focal_length_mm / camera.vertical_aperture_mm]
    return np.column_stack((pixels.min(axis=1), pixels.max(axis=1)))


def place_around_bottle(items, placement, chains, states, camera, targets, trial_seed, *, limited,
                        close_packing=False):
    tabletop = placement['tabletop_z']
    bounds = np.asarray(placement['table_bounds_xy'])
    rng = np.random.default_rng(trial_seed)
    bottle = np.asarray(states[0]['objects']['body']['position_m'][:2])
    bottle_rectangle = head_rectangle(
        [*bottle, tabletop + .03], [*bottle, tabletop + .03], camera)
    bottle_x = float(bottle_rectangle[0])
    edge_in_view = bottle_x < .24 or bottle_x > .76
    arm_samples = arm_points(chains, tabletop)
    object_samples = {
        name: np.asarray([row['objects'][name]['position_m'] for row in states.values()])
        for name in ('body', 'cap')
    }
    if close_packing:
        orientations = np.asarray([row['objects']['body']['quaternion_wxyz'] for row in states.values()])
        axes = Rotation.from_quat(np.roll(orientations, -1, axis=1)).apply([0., 0., 1.])
        body_samples = object_samples['body'][:, None, :] + axes[:, None, :] * np.linspace(-.085, .085, 13)[None, :, None]
        object_samples['body'] = body_samples.reshape(-1, 3)
    ordered = sorted(items, key=lambda item: item['footprint_radius_m'], reverse=True)
    candidates = []
    for item in ordered:
        radius = item['footprint_radius_m']
        height = item['size_m'][2]
        margin = radius + .018
        grid = rng.uniform(bounds[:2] + margin, bounds[2:] - margin, (3600, 2))
        threshold = tabletop + height + LINK_RADIUS_M + .006
        points = arm_samples[arm_samples[:, 2] <= threshold, :2]
        ok = np.ones(len(grid), dtype=bool)
        if len(points):
            ok &= cKDTree(points).query(grid)[0] >= radius + LINK_RADIUS_M + .008
        for name, path in object_samples.items():
            points = path[path[:, 2] <= tabletop + height + .064, :2]
            if len(points):
                object_radius = (.048 if close_packing else .125) if name == 'body' else .048
                ok &= cKDTree(points).query(grid)[0] >= radius + object_radius
        for box in placement['protected_regions']:
            ok &= np.linalg.norm(grid - np.clip(grid, box[:2], box[2:]), axis=1) >= margin
        xy = grid[ok]
        if not len(xy):
            return None
        rects = projected_rectangles(item, xy, tabletop, camera)
        valid = (rects[:, :2] >= .016).all(axis=1) & (rects[:, 2:] <= .984).all(axis=1)
        for target in targets:
            overlap = np.prod(np.maximum(0., np.minimum(rects[:, 2:], target[2:])
                                           - np.maximum(rects[:, :2], target[:2])), axis=1)
            area = np.prod(rects[:, 2:] - rects[:, :2], axis=1)
            valid &= overlap <= .10 * np.minimum(area, np.prod(target[2:] - target[:2]))
        xy, rects = xy[valid], rects[valid]
        delta = xy - bottle
        angles = np.arctan2(delta[:, 1], delta[:, 0]) % tau
        sectors = (angles / (tau / 4)).astype(int)
        candidates.append((xy, rects, sectors, np.linalg.norm(delta, axis=1)))
    for _ in range(110 if limited else 55):
        placed, rectangles, used = [], [], np.zeros(4, dtype=int)
        sides = [0, 0]
        # Two evenly-spaced batches of four balance all sides of the bottle.
        sectors = np.concatenate([rng.permutation(4), rng.permutation(4), rng.permutation(4)])
        for i, (item, (xy, rects, available, distances)) in enumerate(zip(ordered, candidates, strict=True)):
            sector = sectors[i]
            requested_distance = rng.uniform(.20, .29) if i < 4 else rng.uniform(.25, .49)
            valid = np.ones(len(xy), dtype=bool) if limited else available == sector
            x_center = (rects[:, 0] + rects[:, 2]) / 2
            left_side, right_side = x_center < .45, x_center > .55
            remaining = len(items) - i
            needed = [max(2 - n, 0) for n in sides]
            if sum(needed) == remaining:
                valid &= ((left_side & (needed[0] > 0)) | (right_side & (needed[1] > 0)))
            for other, rect in zip(placed, rectangles, strict=True):
                separation = .018 if close_packing else .026
                valid &= (np.linalg.norm(xy - other['position_xyz_m'][:2], axis=1)
                          >= item['footprint_radius_m'] + other['footprint_radius_m'] + separation)
                overlap = np.prod(np.maximum(0., np.minimum(rects[:, 2:], rect[2:])
                                               - np.maximum(rects[:, :2], rect[:2])), axis=1)
                valid &= overlap <= .17 * np.minimum(np.prod(rects[:, 2:] - rects[:, :2], axis=1),
                                                    np.prod(rect[2:] - rect[:2]))
            if not valid.any():
                break
            score = np.abs(distances - requested_distance) + rng.uniform(0, .075, len(xy))
            if limited:
                score += .055 * used[available] + .020 * (available != sector)
                if close_packing:
                    score -= .18 * ((used[available] == 0) & (distances <= .32))
                    if len(placed) >= 2:
                        angles = np.arctan2(xy[:, 1] - bottle[1], xy[:, 0] - bottle[0])
                        used_xy = np.asarray([other['position_xyz_m'][:2] for other in placed]) - bottle
                        used_angles = np.arctan2(used_xy[:, 1], used_xy[:, 0])
                        minimum_gap = np.arccos(np.clip(np.cos(angles[:, None] - used_angles), -1, 1)).min(axis=1)
                        score -= .07 * minimum_gap
            if i >= 5:
                score -= .14 * (left_side * needed[0] + right_side * needed[1])
            if edge_in_view and i >= 6 and not any(opposite_table_side(rect, bottle_x)
                                                  for rect in rectangles):
                valid &= opposite_table_side(rects, bottle_x)
                if not valid.any():
                    break
            chosen = int(np.argmin(np.where(valid, score, np.inf)))
            used[available[chosen]] += 1
            sides[0] += int(left_side[chosen])
            sides[1] += int(right_side[chosen])
            placed.append({**item, 'position_xyz_m': [*xy[chosen].tolist(), tabletop]})
            rectangles.append(rects[chosen])
        if len(placed) != len(items):
            continue
        stats = distribution(placed, bottle)
        if (min(sides) < 2 or not acceptable_distribution(stats, limited, close_packing)
                or (edge_in_view and not any(opposite_table_side(rect, bottle_x) for rect in rectangles))):
            continue
        return placed, rectangles, stats, bottle_x
    return None


def acceptable_distribution(stats, limited, close_packing=False):
    if limited:
        return (max(stats['sector_counts']) <= 5 and np.count_nonzero(stats['sector_counts']) >= 3
                and np.count_nonzero(stats['near_sector_counts']) >= (1 if close_packing else 2)
                and stats['nearest_m'] <= .29
                and stats['max_gap_deg'] <= (180 if close_packing else 170))
    return (min(stats['sector_counts']) >= 2
            and np.count_nonzero(stats['near_sector_counts']) >= 3 and stats['max_gap_deg'] <= 125)


def apply_profile(env, output, episode, states):
    reference = episode['human_reference']
    index = int(reference['session_id'][-3:])
    placement, task_bounds, _ = scene_placement(env)
    tabletop = placement['tabletop_z']
    if abs(tabletop - OFFICIAL_TABLETOP_HEIGHT_M) > .002:
        raise ValueError(f'Unexpected native tabletop height: {tabletop}')
    chains = measured_chains(env, states)
    # Preserve the two fixed bases. The measured 3D links and objects define the remaining keep-out space.
    placement['protected_regions'] = [[x - .09, y - .09, x + .09, y + .09]
                                      for x, y in (chain[0, 0, :2] for chain in chains)]
    camera = env._official_scene_profile.camera
    targets = [head_rectangle(*box, camera) for box in task_bounds]
    styles = ('beige', 'purple', 'blue')
    config = clutter_config_for_episode(
        clutter_pool(), index, table_styles=(styles[index % len(styles)],),
        distractor_scale=(.57, .74) if index < 50 else (.64, .82), clearance_m=.016)

    def sampler(seed, **kwargs):
        error = "cannot fit clutter around the bottle"
        for attempt in range(75):
            trial_seed = seed + 1000 * attempt
            count = int(np.random.default_rng(trial_seed).integers(9, 12))
            scale = config.distractor_scale
            if attempt >= 30:
                # Smaller shared assets preserve the two sides and contact clearance
                # for bottle positions with little reachable table beside them.
                scale = (.48, .68) if index < 50 else (.54, .73)
                count = 9 + attempt % 2
            try:
                plan = sample_hard_scene(trial_seed, **{
                    **kwargs, 'config': replace(config, distractor_count=(count, count),
                                                distractor_scale=scale),
                    'table_bounds_xy': [-3., -3., 3., 3.]})
            except ValueError as exc:
                error = exc
                continue
            limited = attempt >= 5
            arranged = place_around_bottle(plan['distractors'], placement, chains, states,
                                           camera, targets, trial_seed, limited=limited,
                                           close_packing=attempt >= 30)
            if arranged is None:
                continue
            placed, rectangles, stats, bottle_x = arranged
            plan.update(placement=placement, distractors=placed, clutter_distribution=stats,
                        lateral_table_counts=lateral_coverage(np.asarray(rectangles)),
                        clutter_edge_limited=limited,
                        clutter_close_packing=attempt >= 30,
                        bottle_head_x=bottle_x,
                        bottle_center_xy=states[0]['objects']['body']['position_m'][:2],
                        head_view_validation=dict(status='passed', distractors=[
                            dict(id=item['asset']['id'], normalized_image_bounds=rect.tolist())
                            for item, rect in zip(placed, rectangles, strict=True)]))
            clearance = min(clearance_to_distractors(chain, plan['distractors'], height_aware=True)
                            for chain in chains)
            if clearance < 0:
                error = ValueError(f'Arm and Hard distractor clearance {clearance:.4f} m')
                continue
            plan.update(config=vars(config), collection_profile=PROFILE, human_reference=reference,
                        effective_distractor_scale=list(scale),
                        measured_minimum_arm_clearance_m=clearance)
            plan.pop('plan_sha256', None)
            plan['plan_sha256'] = digest(plan)
            return plan
        raise ValueError(f'No Hard placement for {reference["session_id"]}: {error}')

    return apply_hard_scene(env, output, episode['hard_seed'], episode_index=index, batch_seed=BATCH_SEED,
                            config=config, scene_sampler=sampler, preserve_failed_layer=True, **placement)


def validate_scene(directory, episode):
    plan = read(directory / 'hard_scene.json')
    reference = episode['human_reference']
    index = int(reference['session_id'][-3:])
    split = 'train' if index < 50 else 'eval'
    items = plan['distractors']
    identities = {item['asset']['id'] for item in items}
    if (plan != episode['hard_scene'] or plan['human_reference'] != reference
            or plan['status'] != 'applied' or plan['policy_version'] != POLICY_VERSION
            or plan['collection_profile'] != PROFILE or plan['config']['clutter_split'] != split
            or plan['config']['clutter_pool_sha256'] != clutter_pool()['pool_sha256']
            or not 9 <= len(identities) == len(items) <= 11
            or not identities <= set(clutter_pool()['pools'][split])
            or plan['table']['style'] != ('beige', 'purple', 'blue')[index % 3]
            or plan['lighting_generalization'] != hard_lighting_assignment(index, BATCH_SEED)
            or episode['hard_seed'] != BATCH_SEED + index
            or (plan['seed'] - episode['hard_seed']) not in range(0, 75000, 1000)
            or plan['clutter_distribution'] != distribution(items, plan['bottle_center_xy'])
            or not acceptable_distribution(plan['clutter_distribution'],
                plan.get('clutter_edge_limited', False), plan.get('clutter_close_packing', False))
            or plan['table']['kind'] != 'solid' or plan['table']['texture_file'] is not None
            or plan['table']['physics_modified']
            or abs(plan['placement']['tabletop_z'] - OFFICIAL_TABLETOP_HEIGHT_M) > .002
            or plan['measured_minimum_arm_clearance_m'] < 0
            or sha(directory / plan['overrides_file']) != plan['overrides_sha256']
            or sha(directory / plan['catalog']['snapshot_file']) != plan['catalog']['sha256']):
        raise ValueError(f'Incomplete or inconsistent Hard scene for {reference["session_id"]}')
    return dict(profile=PROFILE, split=split, distractors=len(items),
                human_preview_id=reference['preview_id'], table_style=plan['table']['style'],
                tabletop_z=plan['placement']['tabletop_z'],
                light=plan['lighting_generalization']['color_name'],
                arm_clearance_m=plan['measured_minimum_arm_clearance_m'],
                clutter_distribution=plan['clutter_distribution'])
