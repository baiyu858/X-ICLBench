"""Measured, two-endpoint reach screening for T32. Execution still uses cuRobo."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
TCP = np.array([0.151, 0.0, -0.000244])
OPEN = 0.044

def check_native_finger_path(episode, index, path, carried=None, seconds=2.0):
    """Check physical finger meshes on the very motor samples to be executed."""
    from core.common.native_x5 import numpy_value
    boxes = []
    for (name, obj) in episode.native_objects.items():
        if name == carried:
            continue
        (p, q) = obj.get_world_pose()
        block = next((b for b in episode.layout['blocks'] if b['name'] == name))
        r = Rotation.from_quat(np.roll(numpy_value(q).reshape(4), -1)).as_matrix()
        boxes.append((name, numpy_value(p).reshape(3), r, np.asarray(block['effective_extents_m'])))
    for proxy in episode.result['native_collision_proxies'][str(index)].values():
        if not proxy['object'].startswith('other_arm/'):
            continue
        (low, high) = (np.asarray(proxy['world_low_m']), np.asarray(proxy['world_high_m']))
        boxes.append((proxy['object'], (low + high) / 2, np.eye(3), high - low))
    episode.gripper_geometry.check_path(path, episode.arms[index].kine.fk, -0.005 if carried is not None else OPEN, boxes, minimum_steps=max(1, round(seconds / episode.physics_dt)))

def fatal_runtime_error(error):
    message = str(error).lower()
    return any((token in message for token in ('cuda error', 'cuda out of memory', 'illegal memory access', 'device-side assert', 'device lost', 'failed to create any gpu', 'gpu foundation', 'fabric interface', 'empty rgb', 'empty frame', 'no rgb', 'tiled rgb')))

def check_payload_path(path, fk, offset, local_rotation, extents, obstacles, phase):
    """Conservative carried-box checks against measured scene proxies."""
    from core.common.curobo_planning import resample_path
    for joints in resample_path(path, 120):
        pose = fk(joints)
        (low, high) = measured_box_bounds(pose[:3, 3] + pose[:3, :3] @ offset, pose[:3, :3] @ local_rotation, extents)
        if low[2] < 0.763:
            raise RuntimeError(f'{phase}: carried block intersects table')
        for (name, other_low, other_high) in obstacles:
            overlap = np.minimum(high, other_high) - np.maximum(low, other_low)
            if np.all(overlap > 0.002):
                raise RuntimeError(f'{phase}: carried block intersects {name}')

def plan_transfer(plan, current, source, destination, phase='transfer'):
    """Try complete cuRobo routes without moving hardware on failed branches."""
    (source, destination) = (np.asarray(source), np.asarray(destination))
    errors = []
    midpoint = (source + destination) / 2
    alternatives = [[destination]]
    for rise in (0.04, 0.08):
        high = max(source[2], destination[2]) + rise
        (a, b, mid) = (source.copy(), destination.copy(), midpoint.copy())
        a[2] = b[2] = mid[2] = high
        alternatives.append([a, mid, b, destination])
    for points in alternatives:
        joints = np.asarray(current).copy()
        paths = []
        try:
            for point in points:
                path = plan(joints, point, phase)
                paths.append(path)
                joints = path[-1].copy()
        except RuntimeError as error:
            if fatal_runtime_error(error):
                raise
            errors.append(str(error))
        else:
            return np.concatenate(paths, axis=0)
    raise RuntimeError(f'{phase}: direct and two raised cuRobo routes failed: {errors[-1:]}')

def preflight_route(plan, current, source, destination, approach_origin=None):
    """Check approach, grasp, trial lift, carry, placement and retreat before contact."""
    joints = np.asarray(current).copy()
    first = None
    for (phase, point, carried) in (('approach', source + [0, 0, 0.08], False), ('grasp', source, False), ('trial_lift', source + [0, 0, 0.02], True), ('lift', source + [0, 0, 0.08], True), ('transfer', destination + [0, 0, 0.08], True), ('place', destination, True), ('retreat', destination + [0, 0, 0.08], False)):
        if phase == 'approach' and approach_origin is not None:
            path = plan_transfer(lambda q, p, ph: plan(q, p, ph, False), joints, approach_origin, point, phase='approach')
        elif phase == 'transfer':
            path = plan_transfer(lambda q, p, phase: plan(q, p, phase, True), joints, source + [0, 0, 0.08], point)
        else:
            path = plan(joints, point, phase, carried)
        if first is None:
            first = path
        joints = path[-1].copy()
    return first

def measured_box_bounds(position, rotation, extents):
    """World AABB of a box from its current physics pose, independent of USD."""
    half = np.abs(rotation) @ (np.asarray(extents) / 2)
    return (np.asarray(position) - half, np.asarray(position) + half)

def repose_bounds(low, high, usd_anchor, physics_anchor):
    """Move a conservative USD envelope with the measured rigid link pose."""
    import itertools
    corners = np.array(list(itertools.product(*zip(low, high))))
    homogeneous = np.column_stack([corners, np.ones(8)])
    transformed = (physics_anchor @ np.linalg.inv(usd_anchor) @ homogeneous.T).T[:, :3]
    return (transformed.min(axis=0), transformed.max(axis=0))

def route_candidates(arms, source, destination, diagnostics=None, extended=False, *, gripper_geometry=None, block_extents=None, block_rotation=None):
    """Prefer vertical grasps; search wrist yaw as well as forward tilt.

    CPU IK is a reach filter, never a substitute for collision-aware planning.
    Keep the same tool orientation through pickup and placement.
    """
    source = np.asarray(source, float)
    destination = np.asarray(destination, float)
    ordered = sorted(arms, key=lambda a: max(np.linalg.norm(source[:2] - a.kine.base[:2, 3]), np.linalg.norm(destination[:2] - a.kine.base[:2, 3])))
    pitches = (55.0, 50.0, 45.0, 40.0, 35.0, 30.0, 25.0, 20.0) if extended else (90.0, 75.0, 60.0, 45.0, 35.0, 30.0)
    yaws = (120.0, 150.0, 105.0, 165.0, 60.0, 30.0, -120.0, -150.0) if extended else (90.0, 45.0, 135.0, 0.0, 180.0, -45.0, -135.0, -90.0)
    for pitch in pitches:
        for arm in ordered:
            for yaw in yaws:
                rotation = (Rotation.from_euler('z', yaw, degrees=True) * Rotation.from_euler('y', pitch, degrees=True)).as_matrix()
                q = arm.robot.get_joint_positions()[arm.arm].copy()
                report = {'arm': arm.index, 'pitch_deg': pitch, 'yaw_deg': yaw}
                try:
                    if gripper_geometry is not None:
                        phase = 'gripper_clearance'
                        report['opening_check'] = gripper_geometry.check_opening(block_extents, block_rotation, rotation)
                        gripper_geometry.check_pose(source - rotation @ TCP, rotation, OPEN, [('target', source - np.array([0, 0, 0.004]), block_rotation, np.asarray(block_extents))])
                    for (phase, point) in (('approach', source + [0, 0, 0.08]), ('grasp', source), ('lift', source + [0, 0, 0.08]), ('transfer', destination + [0, 0, 0.08]), ('place', destination)):
                        q = arm.kine.solve(point - rotation @ TCP, rotation, q)
                except RuntimeError as exc:
                    report.update(reachable=False, failed_phase=phase, error=str(exc))
                else:
                    report.update(reachable=True)
                if diagnostics is not None:
                    diagnostics.append(report)
                if report['reachable']:
                    yield (arm, rotation, pitch)
