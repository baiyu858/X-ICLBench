"""Bind the shared Hard profile to reviewed ICL016 layouts and measured X5 paths."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
import importlib.util
import json
from math import tau
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from install_replay import ROOT, read, sha
from scene import ASSETS, REPO
from shared_runtime.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M
from shared_runtime.clutter_selection import build_task_clutter_pool, clutter_config_for_episode
from shared_runtime.hard_scene import POLICY_VERSION, apply_hard_scene, sample_hard_scene
from shared_runtime.hard_workspace import LINK_RADIUS_M, clearance_to_distractors, link_points
from shared_runtime.task_hard import digest, head_rectangle, item_bounds, overlap_fraction, scene_placement
from shared_runtime.x5_kinematics import X5Kinematics


# Load the user-designated source of truth directly. In particular, this keeps
# task-local profile overrides from silently replacing the shared pure-RGB
# values with a pastel palette.
HARD_LIGHTING_IMPLEMENTATION = Path(
    '/data0/huangyulin/workspace/X-ICLBench/src/core/common/hard_lighting.py')
_xiclbench_src = str(HARD_LIGHTING_IMPLEMENTATION.parents[2])
if _xiclbench_src not in sys.path:
    sys.path.insert(0, _xiclbench_src)
_lighting_spec = importlib.util.spec_from_file_location(
    '_icl016_designated_hard_lighting', HARD_LIGHTING_IMPLEMENTATION)
if _lighting_spec is None or _lighting_spec.loader is None:
    raise ImportError(f'Cannot load designated Hard lighting module: {HARD_LIGHTING_IMPLEMENTATION}')
HARD_LIGHTING = importlib.util.module_from_spec(_lighting_spec)
sys.modules[_lighting_spec.name] = HARD_LIGHTING
_lighting_spec.loader.exec_module(HARD_LIGHTING)

if (HARD_LIGHTING.ICL053_DOME_PATH != '/World/SharedHardICL053Light'
        or HARD_LIGHTING.RGB_LIGHT_COLORS != {
            'red': (1.0, 0.0, 0.0), 'green': (0.0, 1.0, 0.0),
            'blue': (0.0, 0.0, 1.0)}):
    raise RuntimeError('Designated shared Hard lighting source has unexpected RGB or Dome path')

# shared_runtime.hard_scene imports lighting helpers at module load time and
# imports apply_icl053_lighting at scene-application time. Redirect both call
# sites to the explicitly requested X-ICLBench implementation.
import shared_runtime.hard_lighting as _runtime_hard_lighting
import shared_runtime.hard_scene as _runtime_hard_scene

for _name in ('build_hard_lighting_schedule', 'hard_lighting_assignment',
              'build_partitioned_hard_lighting_schedule',
              'sample_colored_fill_light', 'apply_colored_fill_light',
              'resolve_icl053_texture'):
    setattr(_runtime_hard_lighting, _name, getattr(HARD_LIGHTING, _name))

_source_apply_icl053_lighting = HARD_LIGHTING.apply_icl053_lighting
_lighting_source_sha256 = sha(HARD_LIGHTING_IMPLEMENTATION)

def _apply_designated_hard_lighting(stage, assignment, native_light_paths):
    record = _source_apply_icl053_lighting(stage, assignment, native_light_paths)
    record['implementation_file'] = str(HARD_LIGHTING_IMPLEMENTATION)
    record['implementation_sha256'] = _lighting_source_sha256
    return record

HARD_LIGHTING.apply_icl053_lighting = _apply_designated_hard_lighting
_runtime_hard_lighting.apply_icl053_lighting = _apply_designated_hard_lighting
_runtime_hard_scene.hard_lighting_assignment = HARD_LIGHTING.hard_lighting_assignment
hard_lighting_assignment = HARD_LIGHTING.hard_lighting_assignment


BATCH_SEED = 16100
PROFILE = 'icl016_shared_hard_v8_xiclbench_source_pure_rgb'
LIGHTING_POLICY = 'icl053_dome1000_preserve_room_v3'
TABLE_STYLES = ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven',
                'beige', 'purple', 'blue')
TABLE_PATTERN_BY_SOURCE = {
    'beige': 'yellow_white_woven',
    'purple': 'sage_white_woven',
    'blue': 'red_white_diamond',
}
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
    clearance = minimum_clearance_from_points(items, points)
    if clearance < 0:
        raise ValueError(f'Clutter intersects the measured arm safety envelope: {clearance:.4f} m')
    return clearance


def minimum_clearance_from_points(items, points):
    tree = cKDTree(points)
    clearance = float('inf')
    for item in items:
        clearance = min(clearance, item_clearance_from_tree(item, points, tree))
    return clearance


def item_clearance_from_tree(item, points, tree):
    half_size = np.asarray(item['size_m']) / 2
    center = np.asarray(item['position_xyz_m']) + [0., 0., half_size[2]]
    radius = float(np.linalg.norm(half_size)) + LINK_RADIUS_M + .055
    indices = tree.query_ball_point(center, radius)
    if not indices:
        return .05
    delta = points[indices] - center
    yaw = Rotation.from_euler('z', -item['yaw_deg'], degrees=True)
    gap = np.linalg.norm(np.maximum(np.abs(yaw.apply(delta)) - half_size, 0.), axis=1).min()
    return float(gap) - LINK_RADIUS_M - .005


def trace_arm_points(session, tabletop):
    """Build the shared safety cloud from every saved PhysX state."""
    from yaml import safe_load

    source = ROOT / 'clean_collection' / 'episodes' / session / 'trajectory.jsonl'
    mounts = safe_load((REPO / 'env_cfg/robot/dual_x5.yml').read_text())['robots']
    angles = {'left': [], 'right': []}
    with source.open() as stream:
        for line in stream:
            for arm in json.loads(line)['robots']:
                joints = dict(zip(arm['joint_names'], arm['positions'], strict=True))
                angles[arm['arm']].append([joints[f'joint{i}'] for i in range(1, 7)])
    chains = [link_points(X5Kinematics(ASSETS / 'Robots/x5/X5A.urdf',
                                       mount['default_root_pos'], mount['default_root_rot']),
                          angles[side])
              for side, mount in zip(angles, mounts, strict=True)]
    return arm_points(chains, tabletop)


def relocate_clutter_for_trace(items, rectangles, points, placement, bottle_xy, camera,
                                *, edge_limited=False, close_packing=False):
    """Move only obstructing objects to the nearest visible, noninterfering table position."""
    tree = cKDTree(points)
    bounds = np.asarray(placement['table_bounds_xy'], dtype=float)
    protected = placement.get('protected_regions', [])
    radii = [float(item['footprint_radius_m']) for item in items]
    moved = []

    def in_bounds(item):
        low, high = item_bounds(item)
        return (low[0] >= bounds[0] + .015 and low[1] >= bounds[1] + .015
                and high[0] <= bounds[2] - .015 and high[1] <= bounds[3] - .015)

    def protected_overlap(item):
        low, high = item_bounds(item)
        return any(low[0] < r[2] and high[0] > r[0] and low[1] < r[3] and high[1] > r[1]
                   for r in protected)

    def no_clutter_overlap(item, index):
        xy = np.asarray(item['position_xyz_m'][:2])
        return all(i == index or np.linalg.norm(xy - np.asarray(other['position_xyz_m'][:2]))
                   >= radii[index] + radii[i] + .015
                   for i, other in enumerate(items))

    for index, item in enumerate(items):
        if item_clearance_from_tree(item, points, tree) >= .002:
            continue
        original = list(item['position_xyz_m'])
        original_rect = list(rectangles[index]['normalized_image_bounds'])
        original_scale = float(item['scale'])
        original_size = list(item['size_m'])
        original_footprint = float(item['footprint_radius_m'])
        original_scale_change = float(item.get('scale_change_from_previous', 1.0))

        # Preserve the source position when a small size reduction within the
        # shared Hard range clears the measured robot path. This is preferable
        # to moving an otherwise well placed object across the table.
        reduced = False
        scale_candidates = {max(.8, round(original_scale - .02 * step, 4))
                            for step in range(1, int(np.ceil((original_scale - .8) / .02)) + 1)}
        scale_candidates.add(.8)
        for scale in sorted(scale_candidates, reverse=True):
            size = np.asarray(item['asset']['size_m'], dtype=float) * scale
            item['scale'] = scale
            item['size_m'] = size.tolist()
            item['footprint_radius_m'] = float(np.linalg.norm(size[:2]) / 2)
            ratio = scale / original_scale
            low, high = item_bounds(item)
            try:
                rect = head_rectangle(low, high, camera)
                from shared_runtime.task_hard import require_in_frame
                require_in_frame(rect, item['asset']['id'])
            except ValueError:
                # A pure scale reduction keeps the reviewed image footprint
                # valid even when the recomputed conservative box touches the
                # one-pixel frame margin.
                if not all(0.0 <= float(v) <= 1.0 for v in original_rect):
                    continue
                rect = np.asarray(original_rect, dtype=float)
            rectangles[index]['normalized_image_bounds'] = rect.tolist()
            sides = lateral_coverage(np.asarray([r['normalized_image_bounds'] for r in rectangles]))
            if item_clearance_from_tree(item, points, tree) >= .002 and min(sides) >= 2:
                item['scale_change_from_previous'] = original_scale_change * ratio
                item['scale_reduced_for_trace_clearance'] = True
                radii[index] = item['footprint_radius_m']
                reduced = True
                break

        if reduced:
            continue
        item['scale'] = original_scale
        item['size_m'] = original_size
        item['footprint_radius_m'] = original_footprint
        item['scale_change_from_previous'] = original_scale_change
        rectangles[index]['normalized_image_bounds'] = original_rect
        candidates = []
        for step in range(1, 101):
            radius = step * .005
            for angle_step in range(72):
                angle = 2 * np.pi * ((angle_step + index * 19) % 72) / 72
                candidates.append((radius, float(original[0] + radius * np.cos(angle)),
                                   float(original[1] + radius * np.sin(angle))))
        for _, x, y in candidates:
            item['position_xyz_m'] = [x, y, original[2]]
            if (not in_bounds(item) or protected_overlap(item) or not no_clutter_overlap(item, index)
                    or np.linalg.norm(np.asarray([x, y]) - bottle_xy) < .10
                    or item_clearance_from_tree(item, points, tree) < .01):
                continue
            low, high = item_bounds(item)
            try:
                rect = head_rectangle(low, high, camera)
                from shared_runtime.task_hard import require_in_frame
                require_in_frame(rect, item['asset']['id'])
            except ValueError:
                continue
            rectangles[index]['normalized_image_bounds'] = rect.tolist()
            sides = lateral_coverage(np.asarray([r['normalized_image_bounds'] for r in rectangles]))
            stats = distribution(items, bottle_xy)
            if (min(sides) >= 2 and acceptable_distribution(stats, edge_limited, close_packing)):
                item['position_shift_from_previous_m'] = [x-original[0], y-original[1]]
                item['footprint_radius_m'] = float(np.linalg.norm(item['size_m'][:2]) / 2)
                moved.append(item['asset']['id'])
                break
            rectangles[index]['normalized_image_bounds'] = original_rect
        else:
            item['position_xyz_m'] = original
            rectangles[index]['normalized_image_bounds'] = original_rect
            # Some paths need both a small in-range size reduction and a
            # position adjustment. Try the shared lower scale bound before
            # rejecting a layout that has no safe full-size placement.
            reduced_scale = .8
            reduced_size = np.asarray(item['asset']['size_m'], dtype=float) * reduced_scale
            item['scale'] = reduced_scale
            item['size_m'] = reduced_size.tolist()
            item['footprint_radius_m'] = float(np.linalg.norm(reduced_size[:2]) / 2)
            radii[index] = item['footprint_radius_m']
            rectangles[index]['normalized_image_bounds'] = original_rect
            sides = lateral_coverage(np.asarray([r['normalized_image_bounds'] for r in rectangles]))
            stats = distribution(items, bottle_xy)
            if (item_clearance_from_tree(item, points, tree) >= .002
                    and min(sides) >= 2
                    and acceptable_distribution(stats, edge_limited, close_packing)):
                item['scale_change_from_previous'] = original_scale_change * reduced_scale / original_scale
                item['scale_reduced_for_trace_clearance'] = True
                continue
            for _, x, y in candidates:
                item['position_xyz_m'] = [x, y, original[2]]
                if (not in_bounds(item) or protected_overlap(item) or not no_clutter_overlap(item, index)
                        or np.linalg.norm(np.asarray([x, y]) - bottle_xy) < .10
                        or item_clearance_from_tree(item, points, tree) < .01):
                    continue
                low, high = item_bounds(item)
                try:
                    rect = head_rectangle(low, high, camera)
                    from shared_runtime.task_hard import require_in_frame
                    require_in_frame(rect, item['asset']['id'])
                except ValueError:
                    continue
                rectangles[index]['normalized_image_bounds'] = rect.tolist()
                sides = lateral_coverage(np.asarray([r['normalized_image_bounds'] for r in rectangles]))
                stats = distribution(items, bottle_xy)
                if min(sides) >= 2 and acceptable_distribution(stats, edge_limited, close_packing):
                    item['scale_change_from_previous'] = original_scale_change * reduced_scale / original_scale
                    item['scale_reduced_for_trace_clearance'] = True
                    item['position_shift_from_previous_m'] = [x-original[0], y-original[1]]
                    moved.append(item['asset']['id'])
                    break
                rectangles[index]['normalized_image_bounds'] = original_rect
            else:
                item['position_xyz_m'] = original
                item['scale'] = original_scale
                item['size_m'] = original_size
                item['footprint_radius_m'] = original_footprint
                item['scale_change_from_previous'] = original_scale_change
                item.pop('scale_reduced_for_trace_clearance', None)
                rectangles[index]['normalized_image_bounds'] = original_rect
                radii[index] = original_footprint
                raise ValueError(f'Cannot move {item["asset"]["id"]} clear of measured arm trajectory')
            item['footprint_radius_m'] = float(np.linalg.norm(item['size_m'][:2]) / 2)
            continue
    return moved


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
    rects = np.asarray(rects, dtype=float)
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
    placement, _, _ = scene_placement(env)
    tabletop = placement['tabletop_z']
    if abs(tabletop - OFFICIAL_TABLETOP_HEIGHT_M) > .002:
        raise ValueError(f'Unexpected native tabletop height: {tabletop}')
    source_plan_path = ROOT / 'hard_collection' / 'episodes' / reference['session_id'] / 'hard_scene.json'
    source_plan = read(source_plan_path)
    source_plan_sha = sha(source_plan_path)
    source_style = source_plan['table']['style']
    trace_points = trace_arm_points(reference['session_id'], tabletop)
    # Keep half of each existing solid color. Assign the other half to a
    # corresponding shared pattern, covering all three approved patterns.
    keep_solid = index % 6 < 3 and index not in (72, 73)
    table_style = (source_style if keep_solid
                   else TABLE_PATTERN_BY_SOURCE[source_style])
    def reuse_existing_scene(seed, **kwargs):
        import copy
        from shared_runtime.table_appearance import sample_table_appearance

        plan = copy.deepcopy(source_plan)
        plan['table'] = sample_table_appearance(seed, {'styles': [table_style]})
        plan['collection_profile'] = PROFILE
        plan['config']['table_styles'] = [table_style]
        plan['config']['distractor_scale'] = [0.8, 1.2]
        plan['config']['distractor_scale_policy'] = 'uniform_real_asset_scale_v1'
        # Retain clutter identities and yaw. Increase scale to the shared range,
        # then move only any object intersecting the measured arm safety envelope.
        for item_index, item in enumerate(plan['distractors']):
            rng = np.random.default_rng(np.random.SeedSequence([BATCH_SEED, index, item_index, 8021]))
            target_scale = float(rng.uniform(0.92, 1.08))
            old_scale = float(item['scale'])
            original_size = np.asarray(item['asset']['size_m'], dtype=float)
            item['scale'] = target_scale
            item['size_m'] = (original_size * target_scale).tolist()
            item['footprint_radius_m'] = float(np.linalg.norm(item['size_m'][:2]) / 2)
            item['scale_change_from_previous'] = target_scale / old_scale
        rectangles = plan.get('head_view_validation', {}).get('distractors', [])
        for rect, item in zip(rectangles, plan['distractors'], strict=True):
            ratio = float(item['scale_change_from_previous'])
            cx = (rect['normalized_image_bounds'][0] + rect['normalized_image_bounds'][2]) / 2
            cy = (rect['normalized_image_bounds'][1] + rect['normalized_image_bounds'][3]) / 2
            hx = (rect['normalized_image_bounds'][2] - rect['normalized_image_bounds'][0]) * ratio / 2
            hy = (rect['normalized_image_bounds'][3] - rect['normalized_image_bounds'][1]) * ratio / 2
            rect['normalized_image_bounds'] = [cx-hx, cy-hy, cx+hx, cy+hy]
        relocated = relocate_clutter_for_trace(
            plan['distractors'], rectangles, trace_points, placement,
            np.asarray(plan['bottle_center_xy'], dtype=float), env._official_scene_profile.camera,
            edge_limited=plan.get('clutter_edge_limited', False),
            close_packing=plan.get('clutter_close_packing', False))
        plan['clutter_distribution'] = distribution(plan['distractors'], plan['bottle_center_xy'])
        plan['lateral_table_counts'] = lateral_coverage(np.asarray(
            [r['normalized_image_bounds'] for r in rectangles], dtype=float))
        plan['reused_scene'] = dict(
            source=str(source_plan_path.relative_to(ROOT)),
            source_hard_scene_sha256=source_plan_sha,
            preserved_distractor_layout=True,
            preserved_positions_yaws=not bool(relocated),
            relocated_for_trace_clearance=relocated,
            maximum_position_adjustment_m=max(
                (float(np.linalg.norm(item['position_shift_from_previous_m']))
                 for item in plan['distractors'] if 'position_shift_from_previous_m' in item),
                default=0.0),
            scales_updated_to_shared_range=True,
            source_table_style=source_style,
            target_table_style=table_style)
        # Freeze the shared schedule assignment verbatim. The shared lighting
        # implementation owns the pure RGB values and the Dome Light profile.
        plan['lighting_generalization'] = hard_lighting_assignment(index, BATCH_SEED)
        plan.pop('plan_sha256', None)
        plan['plan_sha256'] = digest(plan)
        return plan

    import shared_runtime.hard_lighting as hard_lighting
    import shared_runtime.hard_scene as shared_hard_scene

    original_rebase_paths = shared_hard_scene._rebase_exported_asset_paths

    def rebase_hdr_path(layer_file, replacements, output_dir):
        from pathlib import Path

        texture_path = str(hard_lighting.resolve_icl053_texture())
        replacement_path = (Path(output_dir) / 'scene_assets' / 'lighting'
                            / Path(texture_path).name).relative_to(output_dir).as_posix()
        layer_file = Path(layer_file)
        layer_text = layer_file.read_text()
        layer_file.write_text(layer_text.replace(f'@{texture_path}@', f'@{replacement_path}@'))
        replacements = dict(replacements)
        table_texture = (Path(output_dir) / 'table_texture.png').resolve()
        if table_texture.is_file():
            replacements[str(table_texture)] = 'table_texture.png'
        return original_rebase_paths(layer_file, replacements, output_dir)

    shared_hard_scene._rebase_exported_asset_paths = rebase_hdr_path
    try:
        return apply_hard_scene(env, output, episode['hard_seed'], episode_index=index,
                                batch_seed=BATCH_SEED,
                                config=clutter_config_for_episode(
                                    clutter_pool(), index, table_styles=(table_style,),
                                    distractor_scale=(.8, 1.2), clearance_m=.016),
                                scene_sampler=reuse_existing_scene, preserve_failed_layer=True,
                                **placement)
    finally:
        shared_hard_scene._rebase_exported_asset_paths = original_rebase_paths



def lighting_matches(actual, index):
    expected = hard_lighting_assignment(index, BATCH_SEED)
    return actual == expected


def validate_shared_lighting(directory, plan, index):
    """Verify the shared-light manifest and exported USD values per episode."""
    import re

    assignment = hard_lighting_assignment(index, BATCH_SEED)
    expected_rgb = assignment['color_rgb'] if assignment['enabled'] else [1.0, 1.0, 1.0]
    records = plan.get('lighting', [])
    if len(records) != 1:
        raise ValueError('Hard episode must record exactly one shared Dome Light')
    record = records[0]
    if (record.get('prim_path') != '/World/SharedHardICL053Light'
            or record.get('policy_version') != 'icl053_dome1000_preserve_room_v3'
            or record.get('implementation_file') != str(HARD_LIGHTING_IMPLEMENTATION)
            or record.get('implementation_sha256') != sha(HARD_LIGHTING_IMPLEMENTATION)
            or record.get('color_rgb') != expected_rgb
            or record.get('actual_color_rgb') != expected_rgb
            or record.get('actual_intensity') != 1000.0
            or record.get('actual_exposure_ev') != 0.0
            or record.get('actual_enable_color_temperature') is not False
            or Path(record.get('texture', '')).name != 'brown_photostudio_02_4k.hdr'):
        raise ValueError('Dome Light manifest differs from the shared Hard configuration')

    overlay = (Path(directory) / plan['overrides_file']).read_text()
    match = re.search(
        r'def DomeLight "SharedHardICL053Light"(?:\s*\([^)]*\))?\s*\{([^}]*)\}',
        overlay, re.DOTALL)
    if not match:
        raise ValueError('Shared Hard Dome Light is missing from the USD overlay')
    body = match.group(1)

    def scalar(name):
        found = re.search(rf'float inputs:{name} = ([^\s]+)', body)
        if not found:
            raise ValueError(f'Dome Light USD is missing {name}')
        return float(found.group(1))

    rgb_match = re.search(r'color3f inputs:color = \(([^)]*)\)', body)
    texture_match = re.search(r'asset inputs:texture:file = @([^@]+)@', body)
    if not rgb_match or not texture_match:
        raise ValueError('Dome Light USD is missing color or HDR texture')
    usd_rgb = [float(value.strip()) for value in rgb_match.group(1).split(',')]
    if (usd_rgb != expected_rgb or scalar('intensity') != 1000.0
            or scalar('exposure') != 0.0
            or Path(texture_match.group(1)).name != 'brown_photostudio_02_4k.hdr'):
        raise ValueError(f'Dome Light USD readback mismatch: rgb={usd_rgb}')

    for disabled in record.get('disabled_native_lights', []):
        path = disabled.get('prim_path', '')
        prim_name = path.rsplit('/', 1)[-1]
        native_block = re.search(
            rf'over "{re.escape(prim_name)}"(?:\s*\(([^)]*)\))?\s*\{{([^}}]*)\}}',
            overlay, re.DOTALL)
        metadata = native_block.group(1) or '' if native_block else ''
        native_body = native_block.group(2) if native_block else ''
        if (not native_block or 'active = false' not in metadata + native_body
                or not re.search(r'float inputs:intensity = 0(?:\.0+)?', native_body)):
            raise ValueError(f'Native Dome Light was not disabled in USD: {path}')
    if not record.get('preserved_native_lights'):
        raise ValueError('Shared Hard profile did not record preserved native non-Dome lights')
    return dict(prim_path=record['prim_path'], color_rgb=usd_rgb,
                intensity=scalar('intensity'), exposure_ev=scalar('exposure'),
                hdr=Path(texture_match.group(1)).name,
                disabled_native_domes=len(record.get('disabled_native_lights', [])),
                preserved_native_lights=len(record.get('preserved_native_lights', [])))


def validate_scene(directory, episode):
    plan = read(directory / 'hard_scene.json')
    reference = episode['human_reference']
    index = int(reference['session_id'][-3:])
    split = 'train' if index < 50 else 'eval'
    source_path = ROOT / 'hard_collection' / 'episodes' / reference['session_id'] / 'hard_scene.json'
    source_plan = read(source_path)
    source_style = source_plan['table']['style']
    keep_solid = index % 6 < 3 and index not in (72, 73)
    expected_style = (source_style if keep_solid
                      else TABLE_PATTERN_BY_SOURCE[source_style])
    items = plan['distractors']
    lighting_readback = validate_shared_lighting(directory, plan, index)
    identities = {item['asset']['id'] for item in items}
    relocated_ids = set(plan.get('reused_scene', {}).get('relocated_for_trace_clearance', []))
    source_items = source_plan['distractors']
    positions_valid = all(
        new['asset']['id'] == old['asset']['id']
        and new['yaw_deg'] == old['yaw_deg']
        and ((new['position_xyz_m'] == old['position_xyz_m'])
             if new['asset']['id'] not in relocated_ids
             else (np.linalg.norm(np.asarray(new['position_xyz_m'][:2])
                                  - np.asarray(old['position_xyz_m'][:2])) <= .50
                   and 'position_shift_from_previous_m' in new
                   and np.allclose(new['position_shift_from_previous_m'],
                                   np.asarray(new['position_xyz_m'][:2])
                                   - np.asarray(old['position_xyz_m'][:2]), atol=1e-8)))
        for new, old in zip(items, source_items, strict=True))
    if (plan != episode['hard_scene'] or plan['human_reference'] != reference
            or plan['status'] != 'applied' or plan['policy_version'] != POLICY_VERSION
            or plan['collection_profile'] != PROFILE or plan['config']['clutter_split'] != split
            or plan['config']['clutter_pool_sha256'] != clutter_pool()['pool_sha256']
            or not 9 <= len(identities) == len(items) <= 11
            or not identities <= set(clutter_pool()['pools'][split])
            or plan['table']['style'] != expected_style
            or len(plan['distractors']) != len(source_plan['distractors'])
            or not positions_valid
            or any(not .8 <= new['scale'] <= 1.2 for new in items)
            or plan['reused_scene']['source_hard_scene_sha256'] != sha(source_path)
            or not plan['reused_scene']['preserved_distractor_layout']
            or plan['reused_scene'].get('preserved_positions_yaws') != (not bool(relocated_ids))
            or not lighting_matches(plan['lighting_generalization'], index)
            or episode['hard_seed'] != BATCH_SEED + index
            or (plan['seed'] - episode['hard_seed']) not in range(0, 75000, 1000)
            or plan['clutter_distribution'] != distribution(items, plan['bottle_center_xy'])
            or not acceptable_distribution(plan['clutter_distribution'],
                plan.get('clutter_edge_limited', False), plan.get('clutter_close_packing', False))
            or plan['table']['kind'] not in ('solid', 'pattern')
            or (plan['table']['kind'] == 'pattern' and plan['table']['texture_file'] is None)
            or (plan['table']['kind'] == 'solid' and plan['table']['texture_file'] is not None)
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
                light_rgb=plan['lighting_generalization'].get('color_rgb'),
                lighting_usd_readback=lighting_readback,
                arm_clearance_m=plan['measured_minimum_arm_clearance_m'],
                clutter_distribution=plan['clutter_distribution'])
