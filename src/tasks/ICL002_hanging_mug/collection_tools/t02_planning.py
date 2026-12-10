"""One mug on the highest hook using asset-derived grasps and shared X5 IK."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
from copy import deepcopy
import json
import time
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from t02_execution_policy import has_hard_scene
from t02_control import phase_policy
from t02_wall_pinch import profiles, select_profile
from t02_handle_passage import handle_passage
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
PLANNING_REVISION = 'current_scene_revalidated_successful_goals_v49'
from t02_hook_policy import highest_tier_indices
TCP = np.array([0.151, 0, -0.000244])
PARKING = [[-np.pi / 2, 0, 0, 0, 0, 0], [np.pi / 2, 0, 0, 0, 0, 0]]

def rotation(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1)).as_matrix()

def quaternion(matrix):
    return np.roll(Rotation.from_matrix(matrix).as_quat(), 1).tolist()

def catalog():
    return _public_loads((ROOT / 'assets/t02_usd_bundle/geometry_catalog.json').read_text())

def world_hooks(rack, geometry):
    r = rotation(rack['quaternion_wxyz'])
    p = np.asarray(rack['position_m'])
    result = []
    for hook in geometry['rack']['hooks']:
        frame = hook['frame']
        orientation = r @ rotation(frame[3:])
        result.append({**hook, 'position_m': (p + r @ frame[:3]).tolist(), 'rotation': orientation.tolist(), 'axis': orientation[:, 0].tolist()})
    return result

def quarter_turn_orientation(initial_r, position, base_position, variant=0):
    """Turn the cup bottom vertical about a world axis, without locking its handle upright."""
    direction = np.asarray(base_position, float)[:3] - np.asarray(position, float) if base_position is not None else np.array([0.0, -1.0, 0.0])
    direction[2] = 0.0
    options = [Rotation.from_euler(axis, angle, degrees=True).as_matrix() @ initial_r for axis in ('x', 'y') for angle in (90.0, -90.0)]
    options.sort(key=lambda r: float(r[:, 2] @ direction), reverse=True)
    return options[int(variant) % len(options)]

def _candidate(mug, rack, geom, hook, arm, angle, sign, base_position=None, grasp_profile=None, grasp_mode='external_body_pinch_v1', orientation_variant=0, lift_height_m=0.12, staged_transport=False, twist_degrees=0.0, hook_axis_staging=False, simple_quarter_turn=False, transport_center_xy=None):
    initial_r = rotation(mug['quaternion_wxyz'])
    initial_p = np.asarray(mug['position_m'])
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    if grasp_mode == 'top_down_wall_pinch_v1':
        rim_profiles = [p for p in geom['rim_grasps'] if abs(p['angle_rad'] - angle) < 1e-06 and abs(p.get('depth_below_rim_m', 0.0) - 0.02) < 1e-06]
        profile = grasp_profile or (rim_profiles[0] if rim_profiles else None)
        if profile is None:
            raise ValueError('No 20 mm below-rim single-wall grasp for this angle')
        profile = select_profile(mug['category_idx'], profile, sign)
        grasp = np.asarray(profile['grasp_local_m'])
        contact_joint = profile['contact_joint_position_m']
    elif grasp_mode == 'external_body_pinch_v1':
        center = np.asarray(geom['body_center_xy_m'], dtype=float)
        bounds = np.asarray([geom['bounds_min_m'], geom['bounds_max_m']], dtype=float)
        radius = max(abs(bounds[0, 1] - center[1]), abs(bounds[1, 1] - center[1]))
        grasp_depth = 0.02
        grasp_z = min(float(geom['rim_z_m']), float(bounds[1, 2])) - grasp_depth
        grasp = np.array([center[0], center[1], grasp_z])
        pad_offset = 0.000404
        contact_joint = radius - pad_offset
        if not 0.004 < contact_joint < 0.043:
            raise ValueError(f'External pinch opening {contact_joint:.4f} m is outside X5 range')
        profile = {'grasp_mode': grasp_mode, 'angle_rad': angle, 'grasp_local_m': grasp.tolist(), 'body_center_xy_m': center.tolist(), 'approach_direction': 'top_down', 'depth_below_rim_m': grasp_depth, 'outer_wall_radius_m': radius, 'pad_offset_m': pad_offset, 'tool_roll_sign': sign, 'finger_sign': sign, 'pregrasp_command_m': 0.044, 'contact_joint_position_m': contact_joint, 'source': 'official mug collision bounds and validated body centre'}
    else:
        rim_profiles = [p for p in geom['rim_grasps'] if abs(p['angle_rad'] - angle) < 1e-06]
        profile = grasp_profile or (rim_profiles[0] if rim_profiles else None)
        if profile is None:
            raise ValueError('No measured inner/outer wall for this grasp direction')
        profile = select_profile(mug['category_idx'], profile, sign)
        grasp = np.asarray(profile['grasp_local_m'])
        contact_joint = profile['contact_joint_position_m']
    preload = max(4.0, 3 * mug['mass_kg'] * 9.81 / (2 * 0.5))
    stiffness = max(6000.0, 1.15 * preload / contact_joint)
    if stiffness > 40000.0:
        raise ValueError('Wall too thin for the bounded gripper preload policy')
    closed = max(0.0, contact_joint - preload / stiffness)
    closure_compensation = 0.0
    if grasp_mode in ('top_down_wall_pinch_v1', 'external_body_pinch_v1'):
        closure_compensation = 0.0015
        closed = max(0.0, closed - closure_compensation)
    if grasp_mode in ('external_body_pinch_v1', 'top_down_wall_pinch_v1'):
        down = np.array([0.0, 0.0, -1.0])
        jaw_axis = sign * radial
        local_tool = np.column_stack([down, jaw_axis, np.cross(down, jaw_axis)])
    else:
        down = np.array([0.0, 0.0, -1.0])
        local_tool = np.column_stack([down, radial * sign, np.cross(down, radial * sign)])
    tool = initial_r @ local_tool
    grip_position = initial_p + initial_r @ grasp - tool @ TCP
    hook_r = np.asarray(hook['rotation'])
    (axis, up) = (hook_r[:, 0], hook_r[:, 2])
    if simple_quarter_turn:
        target_r = quarter_turn_orientation(initial_r, initial_p, base_position, orientation_variant)
    else:
        vertical = np.array([0.0, 0.0, 1.0])
        robot_direction = np.asarray(base_position, dtype=float)[:3] - initial_p if base_position is not None else -axis
        robot_direction[2] = 0.0
        if np.linalg.norm(robot_direction) < 1e-06:
            robot_direction = -axis.copy()
            robot_direction[2] = 0.0
        robot_direction /= np.linalg.norm(robot_direction)
        orientations = []
        for normal_sign in (1.0, -1.0):
            handle_plane_normal = normal_sign * axis / np.linalg.norm(axis)
            handle_up = vertical - handle_plane_normal * np.dot(vertical, handle_plane_normal)
            if np.linalg.norm(handle_up) < 1e-06:
                handle_up = initial_r[:, 0] - handle_plane_normal * np.dot(initial_r[:, 0], handle_plane_normal)
            handle_up /= np.linalg.norm(handle_up)
            mouth_normal = np.cross(handle_up, handle_plane_normal)
            orientations.append((float(np.dot(mouth_normal, robot_direction)), np.column_stack([handle_up, handle_plane_normal, mouth_normal])))
        target_r = sorted(orientations, key=lambda row: row[0], reverse=True)[orientation_variant][1]
        target_r = Rotation.from_rotvec(axis * np.deg2rad(twist_degrees)).as_matrix() @ target_r
    target_tool = target_r @ local_tool
    hole = np.asarray(geom['hole_center_local_m'])
    hp = np.asarray(hook['position_m'])
    clearance = geom['hole_center_clearance_m'] - hook['peg_radius_m'] - 0.0015
    if clearance < 0.001:
        raise ValueError('Handle aperture is too small for this peg')
    outside = max(0.05, hook['tip_projection_m'] + 0.035)
    lift_p = initial_p + [0, 0, lift_height_m]
    clear_p = lift_p.copy()
    if base_position is not None:
        clear_p[0] = base_position[0] + (0.1 if arm == 0 else -0.1)
    clear_p[1] = min(clear_p[1], rack['position_m'][1] - 0.24)
    clear_p[2] += 0.075 if grasp_mode in ('external_body_pinch_v1', 'top_down_wall_pinch_v1') else 0.025
    if staged_transport and transport_center_xy is not None:
        clear_p[:2] = np.asarray(transport_center_xy, dtype=float)
        clear_p[2] = lift_p[2]
    flip_p = lift_p.copy()
    flip_p[2] += 0.0 if simple_quarter_turn else 0.08

    def root_at(handle_center):
        return np.asarray(handle_center) - target_r @ hole
    entry = root_at(hp + axis * outside + up * 0.002)
    front = entry.copy()
    if hook_axis_staging:
        front = entry + 0.02 * axis
    else:
        front[1] = min(front[1], rack['position_m'][1] - 0.24)
    targets = [('lift', lift_p, initial_r), ('orient_handle', flip_p, target_r), ('clear_rack', clear_p, target_r), ('move_in_front_of_hook', front, target_r), ('align_peg', entry, target_r), ('thread_handle', root_at(hp + up * 0.002), target_r), ('seat_handle', root_at(hp - up * clearance), target_r)]
    if simple_quarter_turn:
        targets = [target for target in targets if target[0] != 'clear_rack']
    if staged_transport and (not simple_quarter_turn):
        targets.insert(1, ('clear_pickup', clear_p.copy(), initial_r))
        targets[2] = ('orient_handle', clear_p.copy(), target_r)
    waypoints = [{'phase': 'enter_frame', 'ee_position_m': (grip_position + np.array([0.0, 0.0, 0.12]) if grasp_mode in ('external_body_pinch_v1', 'top_down_wall_pinch_v1') else grip_position + initial_r @ [0, 0, 0.1]).tolist(), 'ee_quaternion_wxyz': quaternion(tool), 'grip_m': 0.044, 'cartesian': False}, {'phase': 'approach_body' if grasp_mode in ('external_body_pinch_v1', 'top_down_wall_pinch_v1') else 'approach_rim', 'ee_position_m': grip_position.tolist(), 'ee_quaternion_wxyz': quaternion(tool), 'grip_m': profile['pregrasp_command_m'], 'cartesian': True}]
    for (phase, p, r) in targets:
        tr = r @ local_tool
        waypoints.append({'phase': phase, 'object_position_m': p.tolist(), 'object_quaternion_wxyz': quaternion(r), 'ee_position_m': (p + r @ grasp - tr @ TCP).tolist(), 'ee_quaternion_wxyz': quaternion(tr), 'grip_m': closed, 'cartesian': True})
        if phase != 'lift':
            waypoints[-1]['control_policy'] = phase_policy(phase)
    return {'arm': arm, 'hook': hook['index'], 'grasp_local_m': grasp.tolist(), 'robot_base_position_m': None if base_position is None else np.asarray(base_position).tolist(), 'handle_half_thickness_y_m': float(geom.get('handle_half_thickness_y_m', 0.0)), 'lift_height_m': float(lift_height_m), 'hook_twist_degrees': 0.0 if simple_quarter_turn else float(twist_degrees), 'orientation_strategy': 'simple_quarter_turn' if simple_quarter_turn else 'legacy_hook_alignment', 'tool_rotation_in_object': local_tool.tolist(), 'rim_angle_rad': angle, 'hook_axis_world': axis.tolist(), 'hole_clearance_m': clearance, 'waypoints': waypoints, 'grasp_profile': profile, 'grasp_mode': grasp_mode, 'gripper': {'closed_command_m': closed, 'stiffness_n_m': stiffness, 'pregrasp_command_m': profile['pregrasp_command_m'], 'release_command_m': 0.044 if grasp_mode in ('external_body_pinch_v1', 'top_down_wall_pinch_v1') else profile['release_command_m'], 'grasp_mode': grasp_mode, 'damping_n_s_m': 100.0, 'max_force_n': 20.0, 'target_preload_per_finger_n': preload, 'closure_tracking_compensation_m': closure_compensation, 'design_friction_coefficient': 0.5}}

def _check_object_clearance(candidate, geom, rack, waypoints=None):
    corners = np.array(list(itertools.product(*zip(geom['bounds_min_m'], geom['bounds_max_m']))))
    previous = None
    for point in candidate['waypoints'] if waypoints is None else waypoints:
        er = rotation(point['ee_quaternion_wxyz'])
        ep = np.asarray(point['ee_position_m'])
        tool = ep + np.linspace(0.04, 0.21, 12)[:, None] * er[:, 0]
        finger_envelope = np.array(list(itertools.product((0.07157, 0.15757), (-0.082, 0.082), (-0.031, 0.031))))
        palm_envelope = np.array(list(itertools.product((0.0, 0.084), (-0.087, 0.087), (-0.031, 0.031))))
        if np.min((np.vstack([finger_envelope, palm_envelope]) @ er.T + ep)[:, 2]) < 0.767:
            raise ValueError('Tool fingertips near table at ' + point['phase'])
        rack_p = np.asarray(rack['position_m'])
        near_height = (tool[:, 2] > rack_p[2] - 0.175) & (tool[:, 2] < rack_p[2] + 0.175)
        if point['phase'] not in ('thread_handle', 'seat_handle') and np.any(np.linalg.norm(tool[near_height, :2] - rack_p[:2], axis=1) < 0.04):
            raise ValueError('Tool envelope near rack stem at ' + point['phase'])
        if 'object_position_m' not in point:
            continue
        p = np.asarray(point['object_position_m'])
        r = rotation(point['object_quaternion_wxyz'])
        if np.min((corners @ r.T + p)[:, 2]) < 0.767:
            raise ValueError('Held mug would intersect the table at ' + point['phase'])
        if previous is not None:
            from scipy.spatial.transform import Slerp
            (old_p, old_r) = previous
            slerp = Slerp([0, 1], Rotation.from_matrix([old_r, r]))
            for u in np.linspace(0, 1, 13):
                if np.min((corners @ slerp(u).as_matrix().T + old_p * (1 - u) + p * u)[:, 2]) < 0.767:
                    raise ValueError('Held mug sweeps through table')
        previous = (p, r)

def _endpoint_ik(candidate, kine):
    seed = np.array([-0.64, 1.4, 1.24, -1.41, 0.0, 0.93])
    if candidate['arm'] == 1:
        seed *= [-1, 1, 1, 1, -1, -1]
    solutions = []
    for point in candidate['waypoints']:
        seed = kine.solve(np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']), seed)
        solutions.append(seed.copy())
    candidate['endpoint_joints_rad'] = [q.tolist() for q in solutions]

def check_continuous_paths(candidate, kine):
    from core.common.x5_kinematics import cartesian_joint_path
    seed = np.asarray(candidate['endpoint_joints_rad'][0])
    segments = []
    for point in candidate['waypoints'][1:]:
        t = kine.fk(seed)
        path = cartesian_joint_path(kine, t[:3, 3], t[:3, :3], np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']), seed, seconds=0.4)
        seed = path[-1]
        segments.append({'phase': point['phase'], 'samples': len(path), 'maximum_joint_increment_rad': float(np.max(np.abs(np.diff(np.vstack([candidate['endpoint_joints_rad'][0] if len(segments) == 0 else last_seed, *path]), axis=0))))})
        last_seed = seed.copy()
    candidate['continuous_paths'] = segments
    return candidate

def candidate_key(candidate):
    """Stable identity independent of seed and planner diagnostics."""
    profile = candidate['grasp_profile']
    return (candidate['arm'], round(float(profile['angle_rad']), 8), int(profile['finger_sign']), round(float(profile['depth_below_rim_m']), 6), round(float(candidate.get('pregrasp_hover_height_m', 0.12)), 6), int(candidate.get('route_variant', 0)), candidate.get('grasp_mode', 'top_down_wall_pinch_v1'), int(candidate.get('hook', -1)))

def remove_redundant_clearance(candidate):
    """Do not reimpose a full wrist pose immediately after coarse alignment."""
    points = candidate['waypoints']
    for i in range(1, len(points)):
        (point, previous) = (points[i], points[i - 1])
        if point['phase'] == 'clear_rack' and previous['phase'] == 'orient_handle' and (point.get('object_position_m') is not None) and np.allclose(point['object_position_m'], previous['object_position_m'], atol=1e-09) and np.allclose(rotation(point['object_quaternion_wxyz']), rotation(previous['object_quaternion_wxyz']), atol=1e-09):
            del points[i]
            candidate['redundant_clearance_removed'] = True
            break

class CachedNominalFailure(ValueError):
    """An identical static preflight segment already failed in this search."""
    cached_nominal_failure = True

class PlanningBudgetExceeded(RuntimeError):
    """The shared nominal-search deadline expired; never cache as geometry."""

def check_planning_budget(backend, phase, ranking=False):
    limits = [getattr(backend, 'preflight_deadline', None)]
    if ranking:
        limits.append(getattr(backend, 'endpoint_ranking_deadline', None))
    limits = [value for value in limits if value is not None]
    if limits and time.monotonic() >= min(limits):
        raise PlanningBudgetExceeded('Nominal planning time budget exhausted at ' + phase)

def hard_route_lift_height(route_variant):
    """Decode the existing 0/6/12 route families as 12/6/9 cm lifts."""
    family = int(route_variant) % 90 % 18
    return 0.12 if family < 6 else 0.06 if family < 12 else 0.09

def quarter_turn_route_variants(full_preflight):
    return (9, 6, 3, 0) if full_preflight else (9, 6)

def quarter_turn_orientation_variant(route_variant):
    return int(route_variant) % 12 // 3

def route_orientation_variant(route_variant, simple_quarter_turn=False):
    """Quarter turns have four axes/signs; hook alignment has two normals.

    Lift and twist route IDs must not index the two-entry normal list.
    """
    return quarter_turn_orientation_variant(route_variant) if simple_quarter_turn else int(route_variant) % 6 // 3

def fatal_planner_error(error):
    message = str(error).lower()
    return any((token in message for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side assert', 'failed to find forward kernel', 'failed to find backward kernel')))

def hook_endpoint_arm_rank(candidate, kine):
    """Prefer arms that reach the hook; this does not certify a carried path."""
    seed = np.array([-0.64, 1.4, 1.24, -1.41, 0.0, 0.93])
    try:
        for point in candidate['waypoints']:
            if point['phase'] in ('align_peg', 'seat_handle'):
                seed = kine.solve(np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']), seed)
    except RuntimeError as exc:
        return dict(reachable=False, reason=str(exc))
    return dict(reachable=True)

def rotate_arm_grasp_groups(groups, variant):
    """Advance each arm's grasp window even if the preferred arm is blocked."""
    reordered = []
    for arm in dict.fromkeys((group[0][1] for group in groups)):
        arm_groups = [group for group in groups if group[0][1] == arm]
        offset = (variant % 48 + variant // 48) % len(arm_groups)
        reordered.extend(arm_groups[offset:] + arm_groups[:offset])
    return reordered

def prior_search_exclusions(previous):
    """Reuse failed entries/routes only under the same route semantics."""
    if previous.get('planning_revision') != PLANNING_REVISION:
        return ([], [])
    if previous.get('retryable_search_failure') or previous.get('search_stop_reason'):
        return ([], [])
    return ([d['candidate_key'] for d in previous.get('diagnostics', []) if d.get('candidate_key')], previous.get('rejected_pregrasp_keys', []))

def apply_route_variant(candidate, route_variant):
    """Approach rotated hooks along their actual axis, with a raised detour."""
    if route_variant % 3:
        points = {point['phase']: point for point in candidate['waypoints']}
        clear = points.get('clear_rack')
        if clear is None:
            return
        front = points['move_in_front_of_hook']
        approach_distance = 0.02 if route_variant % 3 == 1 else 0.06
        front_position = np.asarray(points['align_peg']['object_position_m']) + approach_distance * np.asarray(candidate['hook_axis_world'])
        front_delta = front_position - np.asarray(front['object_position_m'])
        front['object_position_m'] = front_position.tolist()
        front['ee_position_m'] = (np.asarray(front['ee_position_m']) + front_delta).tolist()
        start = np.asarray(points['orient_handle']['object_position_m'])
        end = np.asarray(points['move_in_front_of_hook']['object_position_m'])
        revised = (start + end) / 2
        revised[2] = max(start[2], end[2]) + (0.06 if route_variant % 3 == 1 else 0.12)
        delta = revised - np.asarray(clear['object_position_m'])
        clear['object_position_m'] = revised.tolist()
        clear['ee_position_m'] = (np.asarray(clear['ee_position_m']) + delta).tolist()
CLEAN_HOOK_TWISTS = {0: 0.0, 18: 15.0, 36: -15.0, 54: 30.0, 72: -30.0, 108: 60.0, 126: -60.0, 144: 90.0, 162: -90.0, 180: 180.0}
CLEAN_HOOK_TWISTS_ID = {value: key for (key, value) in CLEAN_HOOK_TWISTS.items()}
CLEAN_HOOK_TWISTS_ID[-180.0] = 180

def clean_hook_route_families(score):
    """Prioritize the same collision-aware endpoint families Clean can execute."""
    identifiers = CLEAN_HOOK_TWISTS_ID
    preferred = []
    for family in score.get('feasible_goal_families', []):
        twist = float(family.get('hook_axis_twist_deg', family['twist_deg']))
        if twist in identifiers:
            route = identifiers[twist] + (0 if family['normal_sign'] == 1 else 3)
            if route not in preferred:
                preferred.append(route)
    return tuple(preferred + [route for route in (0, 3) if route not in preferred])

def staged_clean_carry_route(candidate):
    """Preflight Clean's existing translate-before-orient recovery on Hard."""
    trial = deepcopy(candidate)
    points = {p['phase']: p for p in trial['waypoints']}
    if 'clear_pickup' in points or not all((p in points for p in ('lift', 'orient_handle'))) or (not any((p in points for p in ('clear_rack', 'move_in_front_of_hook')))):
        return None
    (lift, orient) = (points[p] for p in ('lift', 'orient_handle'))
    clear = points.get('clear_rack', points.get('move_in_front_of_hook'))
    position = np.asarray(clear['object_position_m'])
    orientation_position = position
    if (candidate.get('nominal_hook_endpoint_reachability', {}).get('reachable') or candidate.get('orientation_strategy') == 'simple_quarter_turn') and 'move_in_front_of_hook' in points:
        front = np.asarray(points['move_in_front_of_hook']['object_position_m'])
        position = np.asarray(lift['object_position_m']).copy()
        position[:2] = front[:2]
        orientation_position = front
    transport = deepcopy(lift)
    transport['phase'] = 'clear_pickup'
    transport['ee_position_m'] = (np.asarray(lift['ee_position_m']) + position - np.asarray(lift['object_position_m'])).tolist()
    transport['object_position_m'] = position.tolist()
    orient['ee_position_m'] = (np.asarray(orient['ee_position_m']) + orientation_position - np.asarray(orient['object_position_m'])).tolist()
    orient['object_position_m'] = orientation_position.tolist()
    revised = []
    for point in trial['waypoints']:
        if point['phase'] == 'clear_rack':
            continue
        if point['phase'] == 'orient_handle':
            revised.append(transport)
        revised.append(point)
    trial['waypoints'] = revised
    return trial

def solve_full_route_with_optional_detours(backend, candidate, allow_staged=False):
    """Certify alternative complete routes, never require optional detours.

    Every alternative starts at the same pregrasp and runs the backend's full
    native and payload checks through seating/release. Only free-space staging
    waypoints may be omitted; alignment and threading remain mandatory.
    """
    original = deepcopy(candidate)
    try:
        backend.solve_candidate(candidate)
        return
    except (RuntimeError, ValueError) as exc:
        if isinstance(exc, PlanningBudgetExceeded):
            raise
        if fatal_planner_error(exc):
            raise
        if allow_staged and str(exc).startswith('orient_handle:'):
            trial = staged_clean_carry_route(original)
            if trial is not None:
                staged_rejections = []
                for fraction in (1.0, 0.5, 0.75):
                    staged = deepcopy(trial)
                    source = {p['phase']: p for p in original['waypoints']}
                    for point in staged['waypoints']:
                        if point['phase'] not in ('clear_pickup', 'orient_handle'):
                            continue
                        start = source['lift' if point['phase'] == 'clear_pickup' else 'orient_handle']
                        for key in ('object_position_m', 'ee_position_m'):
                            point[key] = (np.asarray(start[key]) + fraction * (np.asarray(point[key]) - start[key])).tolist()
                    try:
                        solve_full_route_with_optional_detours(backend, staged)
                    except (RuntimeError, ValueError) as staged_error:
                        if isinstance(staged_error, PlanningBudgetExceeded) or fatal_planner_error(staged_error):
                            raise
                        staged_rejections.append(dict(fraction=fraction, error=str(staged_error)))
                        last_staged_error = staged_error
                        continue
                    staged['carry_preflight_strategy'] = 'translate_then_orient'
                    staged['carry_staging_fraction'] = fraction
                    staged['carry_staging_rejections'] = staged_rejections
                    candidate.clear()
                    candidate.update(staged)
                    return
                raise last_staged_error from exc
        if not str(exc).startswith(('clear_rack:', 'move_in_front_of_hook:')):
            raise
        last_error = exc
    rejections = [dict(omitted=[], error=str(last_error))]
    for omitted in [('clear_rack',), ('move_in_front_of_hook',), ('clear_rack', 'move_in_front_of_hook')]:
        trial = deepcopy(original)
        trial['waypoints'] = [p for p in trial['waypoints'] if p['phase'] not in omitted]
        if len(trial['waypoints']) == len(original['waypoints']):
            continue
        try:
            backend.solve_candidate(trial)
        except (RuntimeError, ValueError) as exc:
            if isinstance(exc, PlanningBudgetExceeded):
                raise
            if fatal_planner_error(exc):
                raise
            last_error = exc
            rejections.append(dict(omitted=list(omitted), error=str(exc)))
        else:
            trial['optional_route_phases_omitted'] = list(omitted)
            trial['optional_route_rejections'] = rejections
            candidate.clear()
            candidate.update(trial)
            return
    raise last_error

def aperture_region_candidates(candidate, geometry, hook):
    """Translate the retained cup pose to different usable points in its handle opening."""
    from shapely.geometry import Polygon, Point
    points = {p['phase']: p for p in candidate['waypoints']}
    thread = points['thread_handle']
    orientation = rotation(thread['object_quaternion_wxyz'])
    axis = np.asarray(hook['axis'], float)
    local_axis = orientation.T @ axis
    cosine = abs(float(local_axis[1]))
    if cosine < 0.15:
        return []
    half = float(geometry.get('handle_half_thickness_y_m', 0.0))
    required_half = (half + hook['peg_radius_m'] * np.sqrt(max(0.0, 1.0 - cosine * cosine))) / cosine
    if half and 2 * required_half + 0.004 >= hook['tip_projection_m']:
        return []
    clearance = hook['peg_radius_m'] / cosine + 0.0005
    aperture = Polygon(geometry['hole_polygon_xz_m']).buffer(-clearance)
    if aperture.is_empty:
        return []
    hole = np.asarray(geometry['hole_center_local_m'], float)
    (low_x, low_z, high_x, high_z) = aperture.bounds
    center = aperture.representative_point()
    sites = [hole[[0, 2]], np.array([center.x, center.y])]
    sites += [np.array([low_x + u * (high_x - low_x), low_z + v * (high_z - low_z)]) for u in (0.2, 0.4, 0.6, 0.8) for v in (0.2, 0.4, 0.6, 0.8)]
    sites.sort(key=lambda site: float(np.linalg.norm(site - hole[[0, 2]])))
    variants = []
    seen = set()
    for site in sites:
        key = tuple(np.round(site, 7))
        if key in seen or not aperture.contains(Point(site)):
            continue
        seen.add(key)
        selected = np.array([site[0], hole[1], site[1]])
        delta = orientation @ (hole - selected)
        trial = deepcopy(candidate)
        for point in trial['waypoints']:
            if point['phase'] in ('move_in_front_of_hook', 'align_peg', 'thread_handle', 'seat_handle'):
                point['object_position_m'] = (np.asarray(point['object_position_m']) + delta).tolist()
                point['ee_position_m'] = (np.asarray(point['ee_position_m']) + delta).tolist()
        changed = next((p for p in trial['waypoints'] if p['phase'] == 'thread_handle'))
        local_origin = orientation.T @ (np.asarray(hook['position_m']) - changed['object_position_m'])
        parameter = (hole[1] - local_origin[1]) / local_axis[1]
        intersection = local_origin + parameter * local_axis
        if not aperture.contains(Point(intersection[0], intersection[2])) or not -0.025 < parameter < hook['tip_projection_m'] - 0.002:
            continue
        trial['aperture_region_selection'] = dict(version='handle_opening_region_v1', selected_local_m=selected.tolist(), peg_intersection_local_m=intersection.tolist(), translation_world_m=delta.tolist(), effective_clearance_m=float(clearance), orientation_unchanged=True)
        variants.append(trial)
    return variants

def aperture_alignment_candidates(candidate, geometry, hook, yaw_degrees=(0.0, 15.0, -15.0, 30.0, -30.0), roll_degrees=(0.0,)):
    """Try bounded horizontal corrections after the independent quarter turn."""
    variants = []
    for (roll, yaw) in itertools.product(roll_degrees, yaw_degrees):
        aligned = deepcopy(candidate)
        yaw_rotation = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
        hole = np.asarray(geometry['hole_center_local_m'])
        for point in aligned['waypoints']:
            if point['phase'] not in ('move_in_front_of_hook', 'align_peg', 'thread_handle', 'seat_handle'):
                continue
            old_r = rotation(point['object_quaternion_wxyz'])
            old_p = np.asarray(point['object_position_m'])
            new_r = yaw_rotation @ old_r @ Rotation.from_euler('z', roll, degrees=True).as_matrix()
            root = old_p + old_r @ hole - new_r @ hole
            point['object_position_m'] = root.tolist()
            point['object_quaternion_wxyz'] = quaternion(new_r)
            tool = new_r @ np.asarray(candidate['tool_rotation_in_object'])
            point['ee_position_m'] = (root + new_r @ candidate['grasp_local_m'] - tool @ TCP).tolist()
            point['ee_quaternion_wxyz'] = quaternion(tool)
        for variant in aperture_region_candidates(aligned, geometry, hook):
            variant['aperture_region_selection']['alignment_yaw_deg'] = yaw
            variant['aperture_region_selection']['alignment_roll_deg'] = roll
            variants.append(variant)
    return variants

def axial_aperture_candidates(candidate, geometry, hook):
    """Stop threading near the peg tip instead of driving the cup to its root."""
    variants = []
    axis = np.asarray(hook['axis'], float)
    tip = float(hook['tip_projection_m'])
    offsets = list(dict.fromkeys([tip - margin for margin in (0.01, 0.016, 0.022)] + [0.006, 0.012, 0.018, 0.024, 0.03]))
    base_variants = aperture_alignment_candidates(candidate, geometry, hook, yaw_degrees=(0.0, 15.0, -15.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0), roll_degrees=(0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0) if geometry.get('handle_half_thickness_y_m', 0.0) else (0.0,))
    for trial in base_variants:
        yaw = trial['aperture_region_selection']['alignment_yaw_deg']
        point = next((p for p in trial['waypoints'] if p['phase'] == 'orient_handle'))
        r = rotation(next((p for p in trial['waypoints'] if p['phase'] == 'thread_handle'))['object_quaternion_wxyz'])
        tool = r @ np.asarray(trial['tool_rotation_in_object'])
        point['object_quaternion_wxyz'] = quaternion(r)
        point['ee_position_m'] = (np.asarray(point['object_position_m']) + r @ trial['grasp_local_m'] - tool @ TCP).tolist()
        point['ee_quaternion_wxyz'] = quaternion(tool)
        trial['aperture_region_selection']['alignment_applied_during_turn'] = True
    base = candidate.get('robot_base_position_m')
    if base is not None:

        def reach_cost(trial):
            points = {p['phase']: p for p in trial['waypoints']}
            return sum((np.linalg.norm(np.asarray(points[phase]['ee_position_m']) - base) for phase in ('orient_handle', 'thread_handle')))
        base_variants.sort(key=reach_cost)
    for offset in offsets:
        for original in base_variants:
            if offset < hook['peg_radius_m'] + 0.002:
                continue
            trial = deepcopy(original)
            for point in trial['waypoints']:
                if point['phase'] in ('thread_handle', 'seat_handle'):
                    delta = axis * offset
                    point['object_position_m'] = (np.asarray(point['object_position_m']) + delta).tolist()
                    point['ee_position_m'] = (np.asarray(point['ee_position_m']) + delta).tolist()
            points = {p['phase']: p for p in trial['waypoints']}
            for key in ('object_position_m', 'ee_position_m'):
                points['seat_handle'][key] = list(points['thread_handle'][key])
            trial['seat_strategy'] = 'release_then_gravity_settle'
            turn = points['orient_handle']
            height = max(turn['object_position_m'][2], points['move_in_front_of_hook']['object_position_m'][2])
            dz = height - turn['object_position_m'][2]
            turn['object_position_m'][2] += dz
            turn['ee_position_m'][2] += dz
            trial['carry_height_strategy'] = 'raise_at_pickup_before_horizontal_translation'
            point = next((p for p in trial['waypoints'] if p['phase'] == 'thread_handle'))
            r = rotation(point['object_quaternion_wxyz'])
            origin = r.T @ (np.asarray(hook['position_m']) - point['object_position_m'])
            direction = r.T @ axis
            hole_y = geometry['hole_center_local_m'][1]
            parameter = (hole_y - origin[1]) / direction[1]
            if not 0.002 < parameter < tip - 0.004:
                continue
            passage = handle_passage(np.asarray(point['object_position_m']), r, geometry, hook)
            if geometry.get('handle_half_thickness_y_m', 0.0) and (not passage['passed']):
                continue
            trial['full_handle_passage'] = passage
            trial['aperture_region_selection'].update(axial_offset_m=float(offset), peg_plane_parameter_m=float(parameter), peg_tip_remaining_m=float(tip - parameter))
            variants.append(trial)
    body = np.r_[geometry.get('body_center_xy_m', [0.0, 0.0]), 0.0]
    hole = np.asarray(geometry['hole_center_local_m'])
    base = candidate.get('robot_base_position_m')

    def release_cost(trial):
        points = {p['phase']: p for p in trial['waypoints']}
        point = points['thread_handle']
        r = rotation(point['object_quaternion_wxyz'])
        height = float((r @ (body - hole))[2])
        reach = sum((np.linalg.norm(np.asarray(points[phase]['ee_position_m']) - base) for phase in ('orient_handle', 'thread_handle'))) if base is not None else 0.0
        return (max(0.0, height + 0.005), reach)
    variants.sort(key=release_cost)
    return variants

def solve_aperture_region(backend, candidate, geometry, hook, deadline=None, allow_staged=False):
    variants = axial_aperture_candidates(candidate, geometry, hook)
    if not variants:
        raise ValueError('align_peg: no usable handle-opening region at the retained cup orientation')
    global_deadline = deadline if deadline is not None else time.monotonic() + 300.0
    dispatch_deadline = min(time.monotonic() + 45.0, global_deadline)
    rejected = []
    last = ValueError('align_peg: no collision-free aperture goal within search budget')
    checked = 0
    rejected_turns = set()
    screen = getattr(backend, 'check_aperture_goal', None)
    for trial in variants:
        turn_key = tuple(next((p for p in trial['waypoints'] if p['phase'] == 'orient_handle'))['object_quaternion_wxyz'])
        if turn_key in rejected_turns:
            continue
        if time.monotonic() >= dispatch_deadline or checked >= 12:
            break
        try:
            if callable(screen):
                screen(trial)
            checked += 1
            previous = getattr(backend, 'aperture_search_deadline', None)
            backend.aperture_search_deadline = global_deadline
            try:
                if allow_staged:
                    solve_full_route_with_optional_detours(backend, trial, allow_staged=True)
                else:
                    solve_full_route_with_optional_detours(backend, trial)
            finally:
                backend.aperture_search_deadline = previous
        except (RuntimeError, ValueError) as exc:
            if isinstance(exc, PlanningBudgetExceeded):
                raise
            if fatal_planner_error(exc):
                raise
            if str(exc).startswith('orient_handle:'):
                rejected_turns.add(turn_key)
            elif not str(exc).startswith(('move_in_front_of_hook:', 'align_peg:', 'thread_handle:', 'seat_handle:')):
                raise
            last = exc
            rejected.append(dict(selection=trial['aperture_region_selection'], reason=str(exc)))
        else:
            trial['aperture_region_search'] = dict(tested=len(rejected) + 1, full_route_calls=checked, available=len(variants), rejected=rejected)
            candidate.clear()
            candidate.update(trial)
            return
    candidate['aperture_region_search'] = dict(tested=len(rejected), full_route_calls=checked, available=len(variants), rejected=rejected, budget_exhausted=checked >= 12 or time.monotonic() >= dispatch_deadline)
    raise last

def clean_wall_profiles(candidates, category):
    """Use historical Clean's opposite-handle site and native validated depths."""
    native = profiles()['mugs'].get(str(category), {}).get('profiles', [])
    depths = {round(float(p['depth_below_rim_m']), 6) for p in native if abs(float(p['angle_rad']) - np.pi) < 1e-06 and p.get('fully_open_descent_checked') and (p.get('pregrasp_command_m') == 0.044)}
    return [p for p in candidates if abs(float(p['angle_rad']) - np.pi) < 1e-06 and round(float(p['depth_below_rim_m']), 6) in depths]

def hard_wall_profiles(candidates, category):
    """Retain historical pickup sites and mesh-certified scaled fallbacks."""
    preferred = clean_wall_profiles(candidates, category)
    return preferred + [p for p in candidates if p not in preferred and p.get('scaled_mesh_verified') and p.get('fully_open_descent_checked') and (p.get('pregrasp_command_m') == 0.044)]

def image_side_wall_profiles(candidates, mug, camera, side):
    """Select a wall by its measured position in the collection camera."""
    if side not in ('left', 'right'):
        raise ValueError('Unknown camera-side wall: ' + str(side))
    from t02_camera_layout import project_world
    sides = [p for p in candidates if abs(np.cos(float(p['angle_rad']))) < 1e-06]
    if not sides:
        raise ValueError('No mesh-validated side-wall grasp for mug 7')
    orientation = rotation(mug['quaternion_wxyz'])
    position = np.asarray(mug['position_m'])
    (pixels, _) = project_world(np.asarray([p['grasp_local_m'] for p in sides]) @ orientation.T + position, camera)
    choose = np.argmin if side == 'left' else np.argmax
    chosen_angle = float(sides[int(choose(pixels[:, 0]))]['angle_rad'])
    return [p for p in sides if abs(float(p['angle_rad']) - chosen_angle) < 1e-06]

def right_side_wall_profiles(candidates, mug, camera):
    return image_side_wall_profiles(candidates, mug, camera, 'right')

def left_side_wall_profiles(candidates, mug, camera):
    return image_side_wall_profiles(candidates, mug, camera, 'left')

def layout_relative_wall_profiles(candidates, mug, rack, camera, geometry=None):
    """Try the wall away from the rack and the wall opposite the handle."""
    from t02_camera_layout import project_world
    center = np.asarray(mug['position_m'], float).copy()
    if geometry is not None and geometry.get('body_center_xy_m') is not None:
        center += rotation(mug['quaternion_wxyz']) @ np.r_[geometry['body_center_xy_m'], 0.0]
    (pixels, _) = project_world(np.array([center, rack['position_m']]), camera)
    delta = float(pixels[1, 0] - pixels[0, 0])
    sides = ('left',) if delta > 2.0 else ('right',) if delta < -2.0 else ('left', 'right')
    selected = []
    for side in sides:
        try:
            selected.extend(image_side_wall_profiles(candidates, mug, camera, side))
        except ValueError:
            pass
    selected.extend((p for p in candidates if abs(np.cos(float(p['angle_rad'])) + 1.0) < 1e-06))
    seen = set()
    unique = []
    for profile in selected:
        key = (round(float(profile['angle_rad']), 8), profile.get('finger_sign'), profile.get('depth_below_rim_m'), profile.get('grasp_mode'))
        if key not in seen:
            seen.add(key)
            unique.append(profile)
    policy = dict(rule='rack_right_try_left_or_opposite_handle__rack_left_try_right_or_opposite_handle', rack_side_in_camera='right' if delta > 2.0 else 'left' if delta < -2.0 else 'aligned', preferred_camera_sides=list(sides), opposite_handle_allowed=True, mug_center_pixel=pixels[0].tolist(), rack_center_pixel=pixels[1].tolist(), rack_minus_mug_pixels=delta, allowed_angle_rad=sorted({float(p['angle_rad']) for p in unique}), arm_selection='both_arms_ranked_by_reachability_and_full_route')
    return (unique, policy)

def grasp_group_priority(group, reachable=True):
    """Try distinct depths/families before repeating them at another hover."""
    option = group[0]
    return (float(option[5]), not reachable, abs(float(option[4]['depth_below_rim_m']) - 0.02))

def _plan_episode_for_hook(metadata, repo, check_continuity=True, curobo_backend=None):
    """Search grasp and arm for the single mug and highest hook; never replace the layout.

    The checks cover endpoint IK, bounded joint continuity, sampled table
    clearance and a waypoint tool/stem proxy. They do not certify full collision freedom or grasp
    forces; runtime feedback and final physical checks can reject the attempt.
    """
    hook_started = time.monotonic()
    hook_deadline = metadata.get('_planning_deadline', hook_started + 300.0)
    from core.common.asset_paths import asset_root
    from core.common.x5_kinematics import X5Kinematics
    hard_scene = bool(metadata.get('hard_layout_file') or metadata.get('source_hard_layout_file'))
    full_preflight = bool(hard_scene and metadata.get('hard_full_route_preflight', True))
    geometry = metadata.get('geometry_override') or catalog()
    configs = metadata.get('robot_configs')
    if not configs or len(configs) != 2:
        raise ValueError('Official scene metadata must provide both robot_configs')
    kines = [X5Kinematics(asset_root(Path(repo)) / 'Robots/x5/X5A.urdf', c['default_root_pos'], c['default_root_rot']) for c in configs]
    objects = metadata['objects']
    rack = objects['cup_holder']
    hooks = world_hooks(rack, geometry)
    target_hook = next((h for h in hooks if h['index'] == metadata['_target_tier_hook_index']))
    label = metadata.get('target_mug', 'mug0')
    mug = objects[label]
    geom = geometry['mugs'][str(mug['category_idx'])]
    if hard_scene and int(mug['category_idx']) == 7:
        measure = getattr(curobo_backend, 'handle_half_thickness', None)
        if callable(measure):
            geom = dict(geom, handle_half_thickness_y_m=measure(geom))
    (options, diagnostics) = ([], [])
    grasp_side_policy = None
    hp = np.asarray(target_hook['position_m'])
    mug_profiles = metadata.get('wall_profiles_override', profiles())['mugs'].get(str(mug['category_idx']), {}).get('profiles', [])
    valid_profiles = [p for p in mug_profiles if p.get('fully_open_descent_checked') and p.get('pregrasp_command_m') == 0.044]
    if hard_scene and geom.get('hole_center_local_m') is not None:
        if int(mug['category_idx']) == 7:
            from t02_camera_layout import camera_for_layout
            layout_file = metadata.get('hard_layout_file') or metadata.get('source_hard_layout_file')
            saved_layout = _public_loads(Path(layout_file).read_text())
            (valid_profiles, grasp_side_policy) = layout_relative_wall_profiles(valid_profiles, mug, rack, camera_for_layout(saved_layout), geom)
        else:
            valid_profiles = hard_wall_profiles(valid_profiles, mug['category_idx'])
    body_center = geom.get('body_center_xy_m')
    if metadata.get('hard_layout_file') and body_center is not None and (geom.get('hole_center_local_m') is None):
        bounds = np.asarray([geom['bounds_min_m'], geom['bounds_max_m']])
        radius = max(abs(bounds[0, 1] - body_center[1]), abs(bounds[1, 1] - body_center[1]))
        if 0.004 < radius - 0.000404 < 0.043:
            valid_profiles = [dict(angle_rad=np.pi / 2, finger_sign=sign, depth_below_rim_m=0.02, opening_fits_scaled_bounds=True, pregrasp_command_m=0.044, grasp_mode='external_body_pinch_v1') for sign in (1, -1)] + valid_profiles
    for arm in (0, 1):
        base = np.asarray(configs[arm]['default_root_pos'])
        cost = np.linalg.norm(hp - base) + np.linalg.norm(np.asarray(mug['position_m']) - base)
        for profile in valid_profiles:
            (angle, sign) = (float(profile['angle_rad']), int(profile['finger_sign']))
            depth = float(profile['depth_below_rim_m'])
            preference = (abs(depth - 0.02) if hard_scene else max(0.0, 0.02 - depth)) * 0.2 + (0.001 if sign < 0 else 0.0)
            if profile.get('grasp_mode') == 'external_body_pinch_v1':
                preference += 0.01
            options.append((cost + preference, arm, angle, sign, profile))
    options.sort(key=lambda item: item[0])
    arm_reachability = {}
    native_hook_scores = {}

    def endpoint_key(option):
        (_, arm, angle, sign, profile, *_) = option
        return (arm, angle, sign, float(profile['depth_below_rim_m']), profile.get('grasp_mode', 'top_down_wall_pinch_v1'))
    if metadata.get('hard_layout_file') or (hard_scene and full_preflight):
        scorer = getattr(curobo_backend, 'score_hook_grasp', None)
        if callable(scorer):
            ranking_deadline = min(hook_deadline, time.monotonic() + 30.0)
            curobo_backend.endpoint_ranking_deadline = ranking_deadline
            for option in options:
                (_, arm, angle, sign, profile) = option
                mode = 'external_body_pinch_v1' if profile.get('grasp_mode') == 'external_body_pinch_v1' else 'top_down_wall_pinch_v1'
                try:
                    candidate = _candidate(mug, rack, geom, target_hook, arm, angle, sign, configs[arm]['default_root_pos'], profile, grasp_mode=mode, lift_height_m=0.12, staged_transport=False, hook_axis_staging=hard_scene, simple_quarter_turn=hard_scene and int(mug['category_idx']) == 7)
                    if time.monotonic() >= ranking_deadline:
                        score = dict(reachable=False, ranking_deferred=True, check='endpoint_ranking_budget_full_route_fallback_retained')
                    elif hard_scene and int(mug['category_idx']) != 7 and profile.get('scaled_mesh_verified') and (not clean_wall_profiles([profile], mug['category_idx'])):
                        score = dict(reachable=False, ranking_deferred=True, check='defer_optional_endpoint_rank_to_full_route_search')
                    else:
                        score = scorer(candidate)
                except (ValueError, PlanningBudgetExceeded) as exc:
                    score = dict(reachable=False, reason=str(exc))
                native_hook_scores[endpoint_key(option)] = dict(score, arm=arm, angle_rad=angle, sign=sign, depth_below_rim_m=float(profile['depth_below_rim_m']), grasp_mode=mode)
            for arm in (0, 1):
                arm_reachability[str(arm)] = dict(reachable=any((score['reachable'] for (key, score) in native_hook_scores.items() if key[0] == arm)), source='native_per_grasp_endpoint_ik')
            options.sort(key=lambda item: (not native_hook_scores[endpoint_key(item)]['reachable'], item[0]))
        else:
            for arm in (0, 1):
                representative = next((item for item in options if item[1] == arm), None)
                if representative is None or not callable(getattr(kines[arm], 'solve', None)):
                    continue
                (_, _, angle, sign, profile) = representative
                try:
                    candidate = _candidate(mug, rack, geom, target_hook, arm, angle, sign, configs[arm]['default_root_pos'], profile, grasp_mode='external_body_pinch_v1' if profile.get('grasp_mode') == 'external_body_pinch_v1' else 'top_down_wall_pinch_v1')
                    arm_reachability[str(arm)] = hook_endpoint_arm_rank(candidate, kines[arm])
                except ValueError as exc:
                    arm_reachability[str(arm)] = dict(reachable=False, reason=str(exc))
            options.sort(key=lambda item: (not arm_reachability.get(str(item[1]), {}).get('reachable', False), item[0]))
    if not options:
        return {'status': 'planning_failed', 'failure': 'No validated single-wall grasp profile for selected mug', 'failure_stage': 'grasp_profile', 'source_layout': metadata['source_layout'], 'plans': [], 'diagnostics': [{'mug': label, 'category_idx': mug['category_idx'], 'available_profile_categories': sorted((int(k) for (k, v) in profiles()['mugs'].items() if v.get('profiles')))}], 'target_mug': label, 'target_hook_index': target_hook['index'], 'layout_resampled': False}
    hover_heights = (0.05, 0.08, 0.12)
    route_variants = tuple((base + 18 * twist for base in (*range(6, 18), *range(6)) for twist in range(5))) if metadata.get('hard_layout_file') else (0, 3) if hard_scene and full_preflight else (0,)
    if metadata.get('hard_layout_file'):
        route_variants = tuple((route + offset for route in route_variants for offset in (90, 0)))
        preferred = (90, 91, 97, 7, 115)[int(metadata.get('candidate_variant', 0)) // 48 % 5]
        if full_preflight:
            preferred = (103, 91, 97)[int(metadata.get('candidate_variant', 0)) // 48 % 3] if metadata.get('hard_quality_v44') else (97, 103, 91)[int(metadata.get('candidate_variant', 0)) // 48 % 3]
        if metadata.get('hard_route_repair_v47') and full_preflight:
            preferred = (13, 1, 91)[int(metadata.get('candidate_variant', 0)) // 48 % 3]
        route_variants = (preferred,) + tuple((route for route in route_variants if route != preferred))
    if hard_scene and int(mug['category_idx']) == 7:
        route_variants = quarter_turn_route_variants(full_preflight)
    options = [(*option, height, route) for height in hover_heights for option in options for route in (clean_hook_route_families(native_hook_scores.get(endpoint_key(option), {})) if hard_scene and full_preflight and (not metadata.get('hard_layout_file')) else route_variants)]
    variant = int(metadata.get('candidate_variant', 0))
    if variant < 0:
        raise ValueError('candidate_variant must be nonnegative')
    if metadata.get('hard_layout_file') or (hard_scene and full_preflight):

        def grasp_group(o):
            return (o[1], o[2], o[3], float(o[4]['depth_below_rim_m']), o[5], o[4].get('grasp_mode', 'top_down_wall_pinch_v1'))
        grouped = {}
        for option in options:
            grouped.setdefault(grasp_group(option), []).append(option)
        groups = list(grouped.values())
        if not full_preflight:
            if native_hook_scores:
                feasible = [group for group in groups if native_hook_scores[endpoint_key(group[0])]['reachable']]
                fallback = [group for group in groups if not native_hook_scores[endpoint_key(group[0])]['reachable']]
                groups = (rotate_arm_grasp_groups(feasible, variant) if feasible else []) + (rotate_arm_grasp_groups(fallback, variant) if fallback else [])
            else:
                groups = rotate_arm_grasp_groups(groups, variant)
        if full_preflight:
            tiers = ([group for group in groups if native_hook_scores[endpoint_key(group[0])]['reachable']], [group for group in groups if not native_hook_scores[endpoint_key(group[0])]['reachable']]) if native_hook_scores else (groups,)
            balanced = []
            for tier in tiers:
                tier = rotate_arm_grasp_groups(tier, variant) if tier else []
                arms = list(dict.fromkeys((group[0][1] for group in tier)))
                buckets = [[group for group in tier if group[0][1] == arm] for arm in arms]
                balanced.extend((group for row in itertools.zip_longest(*buckets) for group in row if group is not None))
            groups = balanced
        if metadata.get('preferred_arm') is not None:
            groups.sort(key=lambda group: group[0][1] != metadata['preferred_arm'])
        groups.sort(key=lambda group: grasp_group_priority(group, native_hook_scores[endpoint_key(group[0])]['reachable'] if native_hook_scores else True))
        if metadata.get('hard_route_repair_v48'):
            hint = metadata.get('successful_grasp_hint', {})

            def hint_cost(group):
                o = group[0]
                profile = o[4]
                angle_error = abs(np.arctan2(np.sin(o[2] - hint.get('angle_rad', np.pi)), np.cos(o[2] - hint.get('angle_rad', np.pi))))
                return (float(o[5]), o[1] != hint.get('arm'), angle_error, profile['finger_sign'] != hint.get('finger_sign'), abs(profile['depth_below_rim_m'] - hint.get('depth_below_rim_m', 0.02)))
            groups.sort(key=hint_cost)
        options = [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]
        if metadata.get('hard_route_repair_v48'):
            preferred_routes = (9, 6, 3) if int(mug['category_idx']) == 7 else (13, 91, 1)
            prefix = [o for route in preferred_routes for group in groups[:4] for o in group if o[-1] == route and o[-2] == hover_heights[0]]
            selected_ids = {id(o) for o in prefix}
            options = prefix + [o for o in options if id(o) not in selected_ids]
    if options:
        offset = 0 if hard_scene else variant % len(options)
        options = options[offset:] + options[:offset]
    excluded = {tuple(key) for key in metadata.get('excluded_candidate_keys', [])}
    excluded_grasps = {tuple(key) for key in metadata.get('excluded_grasp_keys', [])}
    selected = None
    curobo_attempts = 0
    pregrasp_screen = {}
    excluded_entries = {tuple(key) for key in metadata.get('excluded_pregrasp_keys', [])}
    search_started = hook_started
    evaluated_candidates = 0
    search_stop_reason = None
    for (_, arm, angle, sign, profile, hover_height, route_variant) in options:
        if metadata.get('hard_layout_file') or full_preflight:
            if curobo_attempts >= (48 if metadata.get('hard_layout_file') else 192):
                search_stop_reason = 'carried_route_budget'
                break
            if evaluated_candidates >= 192 or time.monotonic() >= hook_deadline:
                search_stop_reason = 'candidate_or_time_budget'
                break
        candidate = None
        route_charged = False
        try:
            depth = float(profile['depth_below_rim_m'])
            candidate = _candidate(mug, rack, geom, target_hook, arm, angle, sign, configs[arm]['default_root_pos'], profile, grasp_mode='external_body_pinch_v1' if profile.get('grasp_mode') == 'external_body_pinch_v1' else 'top_down_wall_pinch_v1', orientation_variant=route_orientation_variant(route_variant, simple_quarter_turn=hard_scene and int(mug['category_idx']) == 7), lift_height_m=hard_route_lift_height(route_variant) if metadata.get('hard_layout_file') and full_preflight else 0.12 if hard_scene else 0.08, twist_degrees=CLEAN_HOOK_TWISTS[route_variant - route_variant % 6 // 3 * 3] if hard_scene and full_preflight and (not metadata.get('hard_layout_file')) else (0.0, 15.0, -15.0, 30.0, -30.0)[route_variant % 90 // 18], staged_transport=route_variant < 90 if metadata.get('hard_route_repair_v48') and (not (hard_scene and int(mug['category_idx']) == 7)) else False if hard_scene else bool(metadata.get('hard_layout_file')) and route_variant < 90, hook_axis_staging=hard_scene, transport_center_xy=0.8 * np.asarray(mug['position_m'][:2]) + 0.2 * np.asarray(rack['position_m'][:2]) if metadata.get('hard_route_repair_v48') else None, simple_quarter_turn=hard_scene and int(mug['category_idx']) == 7)
            if grasp_side_policy is not None:
                candidate['layout_grasp_policy'] = grasp_side_policy
            candidate['waypoints'][0]['ee_position_m'][2] += hover_height - 0.12
            candidate['route_variant'] = route_variant
            if native_hook_scores:
                score = native_hook_scores[endpoint_key((None, arm, angle, sign, profile))]
                candidate['nominal_hook_endpoint_reachability'] = score
                if hard_scene and full_preflight and (not metadata.get('hard_layout_file')):
                    preferred = tuple((CLEAN_HOOK_TWISTS_ID[float(f.get('hook_axis_twist_deg', f['twist_deg']))] + (0 if f['normal_sign'] == 1 else 3) for f in score.get('feasible_goal_families', []) if float(f.get('hook_axis_twist_deg', f['twist_deg'])) in CLEAN_HOOK_TWISTS_ID))
                    matched = route_variant in preferred
                    candidate['nominal_base_hook_endpoint_reachability'] = score
                    candidate['nominal_hook_endpoint_reachability'] = dict(reachable=matched, feasible_goal_families=[dict(normal_sign=1, twist_deg=0.0)] if matched else [], check='native_endpoint_family_already_applied_to_waypoints')
            apply_route_variant(candidate, route_variant)
            if metadata.get('hard_layout_file'):
                remove_redundant_clearance(candidate)
            candidate['pregrasp_hover_height_m'] = hover_height
            if candidate_key(candidate) in excluded or ((*candidate_key(candidate)[:4], candidate_key(candidate)[6]) in excluded_grasps or candidate_key(candidate)[:4] in excluded_grasps) or (*candidate_key(candidate)[:5], candidate_key(candidate)[6]) in excluded_entries:
                continue
            entry_key = (*candidate_key(candidate)[:5], candidate_key(candidate)[6])
            if entry_key in pregrasp_screen and pregrasp_screen[entry_key] is not None:
                continue
            evaluated_candidates += 1
            if curobo_backend is not None:
                if metadata.get('hard_layout_file'):
                    grasp_key = (*candidate_key(candidate)[:5], candidate_key(candidate)[6])
                    if grasp_key not in pregrasp_screen:
                        try:
                            _check_object_clearance(candidate, geom, rack, candidate['waypoints'][:2])
                            curobo_backend.solve_candidate(candidate, waypoint_count=2)
                        except (RuntimeError, ValueError) as exc:
                            if fatal_planner_error(exc):
                                raise
                            pregrasp_screen[grasp_key] = str(exc)
                        else:
                            pregrasp_screen[grasp_key] = None
                    if pregrasp_screen[grasp_key] is not None:
                        raise ValueError('collision_aware_pregrasp: ' + pregrasp_screen[grasp_key])
                if curobo_attempts >= (48 if metadata.get('hard_layout_file') else min(192, len(options))):
                    break
                curobo_attempts += 1
                route_charged = True
                _check_object_clearance(candidate, geom, rack, candidate['waypoints'][:2])
                if full_preflight:
                    if candidate.get('orientation_strategy') == 'simple_quarter_turn':
                        solve_aperture_region(curobo_backend, candidate, geom, target_hook, deadline=hook_deadline, allow_staged=hard_scene)
                    else:
                        solve_full_route_with_optional_detours(curobo_backend, candidate, allow_staged=hard_scene)
                else:
                    curobo_backend.solve_candidate(candidate, waypoint_count=2 if metadata.get('hard_layout_file') else 3)
            else:
                _check_object_clearance(candidate, geom, rack)
                _endpoint_ik(candidate, kines[arm])
                if check_continuity:
                    check_continuous_paths(candidate, kines[arm])
            selected = candidate
            selected.update(hook=target_hook['index'], mug=label, category_idx=mug['category_idx'], candidate_variant=variant)
            break
        except (RuntimeError, ValueError) as exc:
            if isinstance(exc, PlanningBudgetExceeded):
                search_stop_reason = 'shared_planning_deadline'
                break
            if fatal_planner_error(exc):
                raise
            if route_charged and getattr(exc, 'cached_nominal_failure', False):
                curobo_attempts -= 1
            if full_preflight and (evaluated_candidates == 1 or evaluated_candidates % 10 == 0):
                print(f'[T02 GRASP SEARCH] candidate={evaluated_candidates} arm={arm} angle={angle:.3f} route={route_variant} rejected={exc}', flush=True)
            diagnostics.append({'mug': label, 'arm': arm, 'hook': target_hook['index'], 'pregrasp_hover_height_m': hover_height, 'angle_rad': angle, 'grasp_mode': candidate.get('grasp_mode', 'top_down_wall_pinch_v1') if candidate else profile.get('grasp_mode', 'top_down_wall_pinch_v1'), 'sign': sign, 'depth_below_rim_m': depth, 'phase': ('curobo_full_route' if full_preflight and route_charged else 'curobo_pregrasp') if curobo_backend is not None else 'analytic_preflight', 'candidate_key': list(candidate_key(candidate)) if candidate is not None else None, 'reason': str(exc), 'aperture_search': dict(full_route_calls=candidate['aperture_region_search'].get('full_route_calls'), available=candidate['aperture_region_search'].get('available'), budget_exhausted=candidate['aperture_region_search'].get('budget_exhausted'), rejection_reasons=sorted({r['reason'].split(':', 1)[0] for r in candidate['aperture_region_search'].get('rejected', [])})) if candidate and candidate.get('aperture_region_search') else None})
    if selected is None:
        return {'status': 'planning_failed', 'layout_grasp_policy': grasp_side_policy, 'failure': 'No feasible pregrasp and nominal carried route' if full_preflight else 'No feasible collision-aware pregrasp', 'failure_stage': ('curobo_full_route' if full_preflight else 'curobo_pregrasp') if curobo_backend is not None else 'analytic_preflight', 'candidate_count': len(options), 'retryable_search_failure': bool(search_stop_reason), 'rejected_pregrasp_keys': [list(key) for (key, error) in pregrasp_screen.items() if error is not None], 'unique_pregrasps_screened': len(pregrasp_screen), 'feasible_pregrasps': sum((error is None for error in pregrasp_screen.values())), 'carried_routes_screened': curobo_attempts if full_preflight else 0, 'evaluated_candidates': evaluated_candidates, 'search_stop_reason': search_stop_reason, 'search_elapsed_s': time.monotonic() - search_started, 'source_layout': metadata['source_layout'], 'plans': [], 'diagnostics': diagnostics, 'target_mug': label, 'target_hook_index': target_hook['index'], 'layout_resampled': False}
    plans = [selected]
    return {'status': 'planned', 'layout_grasp_policy': grasp_side_policy, 'source_layout': metadata['source_layout'], 'hook_endpoint_arm_reachability': arm_reachability, 'native_hook_grasp_checks': list(native_hook_scores.values()), 'rejected_pregrasp_keys': [list(key) for (key, error) in pregrasp_screen.items() if error is not None], 'unique_pregrasps_screened': len(pregrasp_screen), 'feasible_pregrasps': sum((error is None for error in pregrasp_screen.values())), 'carried_routes_screened': curobo_attempts if full_preflight else 0, 'evaluated_candidates': evaluated_candidates, 'search_stop_reason': search_stop_reason, 'search_elapsed_s': time.monotonic() - search_started, 'seed': metadata.get('seed'), 'plans': plans, 'diagnostics': diagnostics, 'layout_resampled': False, 'continuous_ik_checked': check_continuity and curobo_backend is None, 'curobo_pregrasp_trajectories_checked': curobo_backend is not None, 'curobo_full_route_preplanned': full_preflight if curobo_backend is not None else None, 'planning_strategy': ('full_nominal_carry_screen_then_measured_online_replanning' if full_preflight else 'pregrasp_then_online_curobo_after_verified_lift') if curobo_backend is not None else 'analytic_ik_preflight_only', 'target_mug': label, 'target_hook_index': target_hook['index'], 'mug_count': 1, 'physical_execution': 'not_run', 'execution_policy_version': 'official_native_curobo_verified_pick_online_hook_v2' if curobo_backend is not None else 'phase_task_space_v5', 'planner_backend': 'curobo' if curobo_backend is not None else 'analytic_ik_preflight_only', 'collision_scope': 'native_curobo_measured_scene_proxies_plus_carried_mug_table_check', 'parking_joints_rad': PARKING}

def plan_episode(metadata, repo, check_continuity=True, curobo_backend=None):
    """Search both highest-tier directions without accepting a lower tier."""
    if metadata.get('hard_route_repair_v47'):
        metadata = dict(metadata)
        metadata['hard_layout_file'] = metadata.get('hard_layout_file') or metadata.get('source_hard_layout_file')
    if metadata.get('motion_repair_v49'):
        from t02_reference_candidate import try_reference_plan
        reference = try_reference_plan(metadata, curobo_backend)
        if reference is not None:
            return reference
    geometry = metadata.get('geometry_override') or catalog()
    indices = highest_tier_indices(geometry)
    hooks = world_hooks(metadata['objects']['cup_holder'], geometry)
    mug = metadata['objects'][metadata.get('target_mug', 'mug0')]
    candidates = sorted((h for h in hooks if h['index'] in indices), key=lambda h: np.linalg.norm(np.asarray(h['position_m']) - mug['position_m']))
    requested = metadata.get('requested_highest_tier_hook')
    if requested is not None:
        if requested not in indices:
            raise ValueError('Requested hook is not on the highest rack tier')
        candidates = [h for h in candidates if h['index'] == requested]
    attempts = []
    planned = []
    started = time.monotonic()
    bounded = has_hard_scene(metadata) and curobo_backend is not None
    deadline = started + float(metadata.get('planning_timeout_s', 360.0))
    for (hook_number, hook) in enumerate(candidates):
        selected_metadata = dict(metadata, _target_tier_hook_index=hook['index'])
        previous_deadline = getattr(curobo_backend, 'preflight_deadline', None)
        if bounded:
            now = time.monotonic()
            if now >= deadline:
                break
            selected_metadata['_planning_deadline'] = now + (deadline - now) / (len(candidates) - hook_number)
            if hasattr(curobo_backend, '__dict__'):
                curobo_backend.preflight_deadline = selected_metadata['_planning_deadline']
        try:
            result = _plan_episode_for_hook(selected_metadata, repo, check_continuity, curobo_backend)
        finally:
            if bounded and hasattr(curobo_backend, '__dict__'):
                curobo_backend.preflight_deadline = previous_deadline
        attempts.append(dict(hook=hook['index'], status=result['status'], failure=result.get('failure'), diagnostics=result.get('diagnostics', [])))
        if result['status'] == 'planned':
            planned.append(result)
            if has_hard_scene(metadata) and curobo_backend is not None and metadata.get('hard_full_route_preflight', True):
                break

    def route_cost(result):
        plan = result['plans'][0]
        points = [np.asarray(w['ee_position_m']) for w in plan['waypoints']]
        distance = sum((float(np.linalg.norm(b - a)) for (a, b) in zip(points, points[1:])))
        return (not plan.get('nominal_hook_endpoint_reachability', {}).get('reachable', False), distance)
    if has_hard_scene(metadata):
        planned.sort(key=route_cost)
    else:
        planned.sort(key=lambda p: not p['plans'][0].get('nominal_hook_endpoint_reachability', {}).get('reachable', False))
    result = planned[0] if planned else result
    result['highest_tier_hook_indices'] = sorted(indices)
    result['highest_tier_search'] = attempts
    result['target_hook_policy'] = 'highest_tier_rack_local_10mm_v1'
    result['total_search_elapsed_s'] = time.monotonic() - started
    result['total_search_budget_s'] = 360.0 if bounded else None
    if planned:
        result['target_hook_index'] = result['plans'][0]['hook']
        result['alternate_highest_tier_plans'] = [p['plans'][0] for p in planned[1:]]
    return result
