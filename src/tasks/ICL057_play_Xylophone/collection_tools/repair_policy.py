"""Task-local bounded planning and angular-speed-aware physical execution."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import hashlib
import os
import xml.etree.ElementTree as ET
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from core.common.motion_quality import bounded_robot, timed_path

def local_pose_estimate(kine, position, rotation, seed, max_nfev=80):
    """Priority hint only: never an execution path or collision certificate."""
    bounds = np.asarray(kine.bounds, float).T.copy()
    bounds[0] = np.maximum(bounds[0], -np.pi)
    bounds[1] = np.minimum(bounds[1], np.pi)

    def residual(q):
        pose = kine.fk(q)
        return np.r_[pose[:3, 3] - position, 0.15 * Rotation.from_matrix(rotation @ pose[:3, :3].T).as_rotvec()]
    result = least_squares(residual, np.clip(seed, bounds[0] + 1e-06, bounds[1] - 1e-06), bounds=bounds, max_nfev=max_nfev, ftol=1e-07, xtol=1e-07, gtol=1e-07)
    return result.x if np.linalg.norm(residual(result.x)) < 0.0005 else None

def corridor_orientation_ranking(kine, current, targets, relative, options):
    """Rank orientations by measured-mount IK continuity across the whole row.

    Unresolved estimates stay available to the native planner. This deliberately
    supplies no joint path to the controller and removes no candidate.
    """
    records = []
    initial_rotation = kine.fk(current)[:3, :3]
    labels = list(dict.fromkeys(((a, y) for choices in options for (a, y, _) in choices)))
    for (angle, yaw) in labels:
        q = np.asarray(current).copy()
        reached = 0
        travel = 0.0
        for (target, choices) in zip(targets, options):
            rotation = next((r for (a, y, r) in choices if (a, y) == (angle, yaw)), None)
            if rotation is None:
                break
            candidate = local_pose_estimate(kine, target - rotation @ relative, rotation, q)
            if candidate is None:
                break
            travel += float(np.max(np.abs(candidate - q)))
            q = candidate
            reached += 1
        reference = next((r for choices in options for (a, y, r) in choices if (a, y) == (angle, yaw)))
        turn = float(Rotation.from_matrix(reference @ initial_rotation.T).magnitude())
        records.append(dict(tilt_deg=angle, yaw_deg=yaw, estimated_reachable_keys=reached, estimated_joint_travel_rad=travel, initial_wrist_turn_rad=turn))
    records.sort(key=lambda row: (-row['estimated_reachable_keys'], row['estimated_joint_travel_rad'] + 2.0 * row['initial_wrist_turn_rad']))
    return records

def restrict_planner_robot(config):
    """Build a separate bounded URDF; never modify the shared robot asset."""
    kinematics = config['robot_cfg']['kinematics']
    source = Path(kinematics['urdf_path'])
    if not source.is_absolute():
        source = Path(kinematics['asset_root_path']) / source
    identity = str(source.resolve()).encode() + b'\x00' + source.read_bytes() + b'\x00bounded_v2_speed1'
    digest = hashlib.sha256(identity).hexdigest()[:24]
    folder = Path(tempfile.gettempdir()) / f'icl057_bounded_v2_{digest}'
    folder.mkdir(exist_ok=True)
    target = folder / 'X5A.urdf'
    if not target.exists():
        temporary = folder / f'X5A.{os.getpid()}.tmp'
        bounded_robot(source, temporary, joint_speed=1.0)
        os.replace(temporary, target)
    joints = {joint.get('name'): joint for joint in ET.parse(target).getroot().findall('joint')}
    bounds = np.asarray([[float(joints[f'joint{i}'].find('limit').get(key)) for key in ('lower', 'upper')] for i in range(1, 7)])
    kinematics['urdf_path'] = str(target)
    return bounds

def validate_bounded_path(path, phase):
    path = np.asarray(path, float)
    if path.ndim != 2 or path.shape[1] != 6 or (not len(path)) or (not np.isfinite(path).all()):
        raise RuntimeError(f'{phase}: invalid six-joint path')
    if np.max(np.abs(path)) > np.pi + 0.0001:
        raise RuntimeError(f'{phase}: route leaves task restricted joint range')
    travel = np.abs(np.diff(path, axis=0)).sum(axis=0)
    if np.max(travel) > np.pi + 0.1:
        raise RuntimeError(f'{phase}: winding route rejected: {travel.tolist()}')
    return path

def gentle_timed_path(path, kine, dt, minimum_steps, *, joint_speed=0.25, ee_speed=0.04, angular_speed=0.25):
    """Retain every checked waypoint, limiting local angular as well as linear speed."""
    path = np.asarray(path, float)
    if len(path) == 1:
        return np.repeat(path, max(1, minimum_steps), axis=0)
    poses = np.asarray([kine.fk(q) for q in path])
    angles = Rotation.from_matrix(poses[1:, :3, :3] @ poses[:-1, :3, :3].transpose(0, 2, 1)).magnitude()
    seconds = np.maximum.reduce([np.max(np.abs(np.diff(path, axis=0)), axis=1) / joint_speed, np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) / ee_speed, angles / angular_speed])
    intervals = np.maximum(1, np.ceil(seconds / dt).astype(int))
    deficit = max(0, minimum_steps - int(intervals.sum()))
    intervals += deficit // len(intervals)
    intervals[:deficit % len(intervals)] += 1
    knots = np.r_[0, np.cumsum(intervals)]
    return np.column_stack([np.interp(np.arange(knots[-1] + 1), knots, path[:, j]) for j in range(6)])

def pinch_timed_path(path, kine, dt, minimum_steps, final_clearance=0.03):
    """Retain the native route; slow every segment entering the terminal zone."""
    path = np.asarray(path, float)
    if len(path) == 1:
        return np.repeat(path, max(1, minimum_steps), axis=0)
    poses = np.asarray([kine.fk(q) for q in path])
    points = poses[:, :3, 3]
    delta = np.diff(points, axis=0)
    length2 = (delta * delta).sum(1)
    projection = np.sum((points[-1] - points[:-1]) * delta, axis=1) / np.maximum(length2, 1e-20)
    closest = points[:-1] + np.clip(projection, 0, 1)[:, None] * delta
    near = np.linalg.norm(closest - points[-1], axis=1) <= final_clearance + 0.001
    midpoint = np.asarray([kine.fk(q)[:3, 3] for q in (path[:-1] + path[1:]) / 2])
    near |= np.linalg.norm(midpoint - points[-1], axis=1) <= final_clearance + 0.001
    joint_speed = np.where(near, 0.25, 0.9)
    ee_speed = np.where(near, 0.04, 0.18)
    angular_speed = np.where(near, 0.25, 0.7)
    angles = Rotation.from_matrix(poses[1:, :3, :3] @ poses[:-1, :3, :3].transpose(0, 2, 1)).magnitude()
    seconds = np.maximum.reduce([np.max(np.abs(np.diff(path, axis=0)), axis=1) / joint_speed, np.linalg.norm(delta, axis=1) / ee_speed, angles / angular_speed])
    intervals = np.maximum(1, np.ceil(seconds / dt).astype(int))
    deficit = max(0, minimum_steps - int(intervals.sum()))
    intervals += deficit // len(intervals)
    intervals[:deficit % len(intervals)] += 1
    knots = np.r_[0, np.cumsum(intervals)]
    return np.column_stack([np.interp(np.arange(knots[-1] + 1), knots, path[:, j]) for j in range(6)])

def release_motion_seconds(above, lower, retreat, kine, dt, motion_speed):
    """One timing calculation shared by native release preflight and execution."""
    lower_factor = min(motion_speed, 1.15)
    above_steps = len(gentle_timed_path(above, kine, dt, round(0.7 / motion_speed / dt), joint_speed=min(1.0, 0.65 * motion_speed), ee_speed=0.1 * motion_speed, angular_speed=0.35 * motion_speed))
    lower_steps = len(gentle_timed_path(lower, kine, dt, round(0.5 / lower_factor / dt), joint_speed=min(1.0, 0.65 * lower_factor), ee_speed=0.1 * lower_factor, angular_speed=0.35 * lower_factor))
    retreat_steps = len(timed_path(retreat, kine, dt, round(0.6 / motion_speed / dt), joint_speed=min(1.0, 0.9 * motion_speed), ee_speed=0.18 * motion_speed))
    return (above_steps + lower_steps + retreat_steps) * dt

def planned_motion_seconds(path, kine, dt, motion_speed, phase, minimum_s=0.7):
    """Predict the same bounded controller timing, including endpoint settling."""
    if phase.startswith('strike_'):
        timed = gentle_timed_path(path, kine, dt, max(1, round(minimum_s / dt)), joint_speed=0.4, ee_speed=0.065, angular_speed=0.7)
        return len(timed) * dt
    pinch = phase.startswith('grasp_mallet')
    held = phase not in ('approach_mallet',) and (not phase.startswith(('pregrasp_', 'grasp_')))
    minimum_s = max(minimum_s, 0.75 if phase in ('approach_mallet', 'grasp_mallet') else 0.5 if held else minimum_s)
    factor = 1.0 if pinch else min(motion_speed, 1.15) if phase == 'place_mallet_lower' else motion_speed
    if pinch:
        timed = pinch_timed_path(path, kine, dt, max(1, round(minimum_s / factor / dt)))
    else:
        fn = gentle_timed_path if held else timed_path
        options = dict(angular_speed=0.35 * factor) if held else {}
        timed = fn(path, kine, dt, max(1, round(minimum_s / factor / dt)), joint_speed=min(1.0, (0.65 if held else 0.9) * factor), ee_speed=(0.1 if held else 0.18) * factor, **options)
    return (len(timed) + 8) * dt
