"""Task-space tolerance policy used to annotate cuRobo route phases."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
TRANSPORT_PHASES = {'clear_rack', 'clear_pickup'}
HOOK_PHASES = {'orient_handle', 'move_in_front_of_hook', 'align_peg', 'thread_handle', 'seat_handle'}
COARSE_HOOK_PHASES = {'orient_handle', 'move_in_front_of_hook'}

def phase_policy(phase):
    if phase in TRANSPORT_PHASES:
        return {'mode': 'transport', 'position_tolerance_m': 0.02, 'angle_tolerance_deg': 30.0, 'position_feature': 'grasp_point', 'orientation_feature': 'coarse_cup_orientation'}
    if phase in HOOK_PHASES:
        position_tolerance = 0.015 if phase in COARSE_HOOK_PHASES else 0.008 if phase == 'align_peg' else 0.003
        angle_tolerance = 12.0 if phase in COARSE_HOOK_PHASES else 8.0 if phase == 'align_peg' else 3.0
        return {'mode': 'hook_alignment', 'position_tolerance_m': position_tolerance, 'angle_tolerance_deg': angle_tolerance, 'position_feature': 'handle_hole_center', 'orientation_feature': 'handle_plane_normal', 'twist_soft_band_deg': 30.0}
    raise ValueError(f'No T02 carrying policy for phase {phase}')

def normal_correction(actual_r, desired_r):
    """Align the handle plane normal (local Y), leaving twist unconstrained.

    A hole plane has equivalent positive and negative normals. Choose the
    closer direction instead of demanding an unnecessary half turn.
    """
    (actual, desired) = (actual_r[:, 1], desired_r[:, 1].copy())
    if actual @ desired < 0:
        desired *= -1
    cross = np.cross(actual, desired)
    sine = float(np.linalg.norm(cross))
    angle = float(np.arctan2(sine, np.clip(actual @ desired, -1.0, 1.0)))
    vector = cross * (angle / sine) if sine > 1e-12 else np.zeros(3)
    return (Rotation.from_rotvec(vector).as_matrix(), float(np.degrees(angle)))

def task_errors(p, r, goal_p, goal_r, feature_local, mode):
    position = float(np.linalg.norm(p + r @ feature_local - goal_p - goal_r @ feature_local))
    angle = normal_correction(r, goal_r)[1] if mode == 'hook_alignment' else float(np.degrees(Rotation.from_matrix(goal_r @ r.T).magnitude()))
    return (position, angle)

def contact_goal_bias(p, r, nominal_goal, goal_r, feature_local, previous_bias):
    """Bound contact tracking compensation; retain the nominal task goal."""
    error = nominal_goal + goal_r @ feature_local - (p + r @ feature_local)
    bias = np.asarray(previous_bias, dtype=float) + 0.7 * error
    length = float(np.linalg.norm(bias))
    return bias * min(1.0, 0.006 / max(length, 1e-12))

def lift_stability(states, position_limit=0.003, angle_limit=3.0):
    """Measure motion over the held-pose window instead of one solver velocity."""
    if len(states) < 120:
        raise ValueError('Lift stability requires a full 0.5 s window at 240 Hz')
    positions = np.asarray([s['position_m'] for s in states])
    rotations = Rotation.from_quat([np.roll(s['quaternion_wxyz'], -1) for s in states])
    displacement = float(np.max(np.linalg.norm(positions - positions[0], axis=1)))
    angle = float(np.max(np.degrees((rotations[0].inv() * rotations).magnitude())))
    return {'stable': bool(np.isfinite(displacement) and np.isfinite(angle) and (displacement <= position_limit) and (angle <= angle_limit)), 'position_excursion_m': displacement, 'rotation_excursion_deg': angle, 'samples': len(states), 'position_limit_m': position_limit, 'rotation_limit_deg': angle_limit, 'last_reported_speed_m_s': states[-1]['speed'], 'last_reported_angular_speed_rad_s': states[-1]['angular_speed']}

def handle_correction(actual_r, desired_r, twist_slack_deg=30.0):
    """Align the plane, with a soft twist preference for the reachable IK pose.

    Leaving twist entirely uncontrolled can keep a cup upright where the X5
    needs a tilted wrist to reach the peg. Permit a 30 degree twist band;
    beyond it, gently follow the planner's nominal orientation.
    """
    (plane, _) = normal_correction(actual_r, desired_r)
    aligned = plane @ actual_r
    equivalent = desired_r.copy()
    if aligned[:, 1] @ equivalent[:, 1] < 0:
        equivalent = equivalent @ Rotation.from_euler('x', np.pi).as_matrix()
    residual = Rotation.from_matrix(equivalent @ aligned.T).as_rotvec()
    axis = aligned[:, 1]
    twist = float(residual @ axis)
    excess = np.sign(twist) * max(0.0, abs(twist) - np.deg2rad(twist_slack_deg))
    return Rotation.from_rotvec(axis * excess).as_matrix() @ plane

def handle_target_orientation(actual_r, desired_r, twist_slack_deg=30.0):
    """Apply the handle correction to the current orientation."""
    return handle_correction(actual_r, desired_r, twist_slack_deg) @ actual_r

def carry_pose_targets(p, r, ep, er, goal, goal_r, feature, phase, orientation_target=None, continuous=False):
    """Use the same material-feature path in nominal screening and execution."""
    policy = phase_policy(phase)
    feature_in_ee = er.T @ (p + r @ feature - ep)
    object_in_ee = er.T @ r
    if orientation_target is not None:
        desired_r = orientation_target
    elif policy['mode'] == 'hook_alignment':
        desired_r = handle_target_orientation(r, goal_r, policy['twist_soft_band_deg'])
    else:
        full_delta = Rotation.from_matrix(goal_r @ r.T).as_rotvec()
        angle = float(np.linalg.norm(full_delta))
        tolerance = np.deg2rad(policy['angle_tolerance_deg'])
        excess = angle - (tolerance - np.deg2rad(2.0)) if angle > tolerance else 0.0
        desired_r = Rotation.from_rotvec(full_delta * (excess / angle)).as_matrix() @ r if angle > 1e-12 else r
    delta = Rotation.from_matrix(desired_r @ r.T).as_rotvec()
    start = p + r @ feature
    end = goal + goal_r @ feature
    count = max(1, int(np.ceil(np.linalg.norm(delta) / np.deg2rad(25.0))), int(np.ceil(np.linalg.norm(end - start) / 0.05))) if phase in ('orient_handle', 'clear_pickup') and (not continuous) else 1
    targets = []
    for part in range(1, count + 1):
        fraction = part / count
        object_r = Rotation.from_rotvec(delta * fraction).as_matrix() @ r
        tool_r = object_r @ object_in_ee.T
        tool_p = start + fraction * (end - start) - tool_r @ feature_in_ee
        targets.append((tool_p, tool_r))
    return targets
