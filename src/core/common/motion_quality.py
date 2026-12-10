"""Shared X5 route limits; reject winding paths instead of wrapping them."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
JOINT_SPEED = 1.0
EE_SPEED = 0.25

def bounded_robot(source, destination, *, joint_speed=JOINT_SPEED):
    (source, destination) = (Path(source), Path(destination))
    tree = ET.parse(source)
    bounds = []
    for i in range(1, 7):
        joint = tree.getroot().find(f"joint[@name='joint{i}']")
        limit = joint.find('limit')
        (low, high) = (max(float(limit.get('lower')), -np.pi), min(float(limit.get('upper')), np.pi))
        limit.set('lower', str(low))
        limit.set('upper', str(high))
        limit.set('velocity', str(min(float(limit.get('velocity')), joint_speed)))
        bounds.append((low, high))
    for mesh in tree.getroot().iter('mesh'):
        name = mesh.get('filename')
        if not Path(name).is_absolute() and '://' not in name:
            mesh.set('filename', str((source.parent / name).resolve()))
    tree.write(destination, encoding='utf-8', xml_declaration=True)
    return np.asarray(bounds)

def check_path(path, kine, bounds, phase):
    path = np.asarray(path, float)
    if np.any(path < bounds[:, 0] - 0.0001) or np.any(path > bounds[:, 1] + 0.0001):
        raise RuntimeError(f'{phase}: route leaves restricted joint range')
    travel = np.abs(np.diff(path, axis=0)).sum(axis=0)
    if np.max(travel) > np.pi + 0.1:
        raise RuntimeError(f'{phase}: winding route rejected; joint travel {travel.tolist()}')
    poses = np.asarray([kine.fk(q)[:3, 3] for q in path])
    margin = 0.25 if phase in ('enter_above_pen', 'approach_above_t', 'return_to_origin', 'preflight_return_to_origin') else 0.1
    lower = np.minimum(poses[0], poses[-1]) - margin
    upper = np.maximum(poses[0], poses[-1]) + margin
    if np.any(poses < lower) or np.any(poses > upper):
        raise RuntimeError(f'{phase}: end-effector leaves route corridor')
    return path

def timed_path(path, kine, dt, minimum_steps, *, joint_speed=JOINT_SPEED, ee_speed=EE_SPEED):
    """Retain every cuRobo waypoint; only stretch its time parameterization."""
    path = np.asarray(path, float)
    if len(path) == 1:
        return np.repeat(path, max(1, minimum_steps), axis=0)
    poses = np.asarray([kine.fk(q)[:3, 3] for q in path])
    joint_seconds = np.max(np.abs(np.diff(path, axis=0)), axis=1) / joint_speed
    ee_seconds = np.linalg.norm(np.diff(poses, axis=0), axis=1) / ee_speed
    intervals = np.maximum(1, np.ceil(np.maximum(joint_seconds, ee_seconds) / dt).astype(int))
    if intervals.sum() < minimum_steps:
        intervals += (minimum_steps - int(intervals.sum())) // len(intervals)
        intervals[:minimum_steps - int(intervals.sum())] += 1
    knots = np.r_[0, np.cumsum(intervals)]
    return np.column_stack([np.interp(np.arange(knots[-1] + 1), knots, path[:, j]) for j in range(6)])

def audit_trajectory(directory, dt, bounds, *, joint_speed=JOINT_SPEED, ee_speed=EE_SPEED):
    rows = [_public_loads(line) for line in (Path(directory) / 'trajectory.jsonl').open()]
    metrics = {}
    for (index, side) in enumerate(('left', 'right')):
        joints = np.asarray([r['robots'][index]['positions'][:6] for r in rows])
        ee = np.asarray([r['robots'][index]['ee_pose_world_xyz_wxyz'][:3] for r in rows])
        speed = np.max(np.abs(np.diff(joints, axis=0))) / dt
        measured_ee_speed = np.max(np.linalg.norm(np.diff(ee, axis=0), axis=1)) / dt
        if np.any(joints < bounds[:, 0] - 0.03) or np.any(joints > bounds[:, 1] + 0.03) or speed > joint_speed * 1.25 or (measured_ee_speed > ee_speed * 1.4):
            raise RuntimeError(f'{side}: measured motion quality failed: joint={speed}, ee={measured_ee_speed}')
        metrics[side] = {'maximum_joint_speed_rad_s': float(speed), 'maximum_ee_speed_m_s': float(measured_ee_speed)}
    return {'passed': True, 'metrics': metrics, 'joint_speed_limit_rad_s': joint_speed, 'ee_speed_limit_m_s': ee_speed, 'joint_bounds_rad': bounds.tolist()}
