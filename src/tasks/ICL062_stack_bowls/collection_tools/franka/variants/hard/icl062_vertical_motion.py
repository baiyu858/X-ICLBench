"""World-Z contact motion, with whole-path and measured-pose checks."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from icl062_tolerances import (PLAN_XY_M, PLAN_ANGLE_DEG, MEASURED_XY_M, MEASURED_ANGLE_DEG,
    DEPARTURE_XY_M, PLAN_Z_REVERSE_STEP_M, PLAN_Z_REVERSE_TOTAL_M, PLAN_ENDPOINT_M)


class HandKinematics:
    """CPU FK of the same URDF and named arm joints used by the planner."""
    def __init__(self, planner):
        kin = planner.robot_cfg['robot_cfg']['kinematics']
        path = Path(kin['urdf_path'])
        if not path.is_absolute():
            path = Path(kin['asset_root_path']) / path
        root = ET.parse(path).getroot()
        by_child = {j.find('child').attrib['link']: j for j in root.findall('joint')}
        link = planner.ee_link
        self.chain = []
        while link != kin['base_link']:
            j = by_child[link]
            o = j.find('origin')
            xyz = np.fromstring(o.get('xyz', '0 0 0') if o is not None else '0 0 0', sep=' ')
            rpy = np.fromstring(o.get('rpy', '0 0 0') if o is not None else '0 0 0', sep=' ')
            a = j.find('axis')
            axis = np.fromstring(a.get('xyz', '1 0 0') if a is not None else '1 0 0', sep=' ')
            self.chain.append((j.attrib['name'], j.attrib['type'], xyz, Rotation.from_euler('xyz', rpy).as_matrix(), axis))
            link = j.find('parent').attrib['link']
        self.chain.reverse()
        self.names = list(planner.active_joints_name)
        self.locked = kin.get('lock_joints', {})
        self.bias = np.asarray(planner.frame_bias)

    def poses(self, positions, base_pose):
        qs = np.atleast_2d(np.asarray(positions, float))
        assert qs.shape[1] == len(self.names) and np.isfinite(qs).all()
        n = len(qs)
        p = np.zeros((n, 3))
        rot = np.tile(np.eye(3), (n, 1, 1))
        for name, kind, xyz, origin, axis in self.chain:
            p += np.einsum('nij,j->ni', rot, xyz)
            rot = rot @ origin
            if kind != 'fixed':
                v = qs[:, self.names.index(name)] if name in self.names else np.full(n, self.locked[name])
                if kind in ('revolute', 'continuous'):
                    rot = rot @ Rotation.from_rotvec(v[:, None] * axis).as_matrix()
                elif kind == 'prismatic':
                    p += np.einsum('nij,nj->ni', rot, v[:, None] * axis)
                else:
                    raise ValueError('Unsupported URDF joint: ' + kind)
        base = Rotation.from_quat(np.asarray(base_pose)[[4, 5, 6, 3]])
        p = base.apply(p - self.bias) + np.asarray(base_pose[:3])
        q = (base * Rotation.from_matrix(rot)).as_quat()[:, [3, 0, 1, 2]]
        return np.c_[p, q]


def path_metrics(poses, goal):
    poses = np.atleast_2d(np.asarray(poses, float))
    goal = np.asarray(goal, float)
    ref = Rotation.from_quat(goal[[4, 5, 6, 3]])
    rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    dz = np.diff(poses[:, 2])
    direction = np.sign(goal[2] - poses[0, 2])
    reverse = np.maximum(-direction * dz, 0.)
    return dict(max_xy_error_m=float(np.linalg.norm(poses[:, :2] - goal[:2], axis=1).max()),
                max_orientation_error_deg=float(np.rad2deg((ref.inv() * rotations).magnitude()).max()),
                max_z_reverse_step_m=float(reverse.max(initial=0.)),
                z_reverse_total_m=float(reverse.sum()),
                endpoint_error_m=float(np.linalg.norm(poses[-1, :3] - goal[:3])))


def anchor_vertical_departure(requested_goal, measured_start, phase):
    """Lift/retreat vertically from the real pose after finger actuation.

    Preserve the requested altitude. Alignment and bowl-center placement are
    separate high-clearance motions; do not steer sideways at the bowl rim.
    """
    goal = np.asarray(requested_goal, float).copy()
    actual = np.asarray(measured_start, float)
    if phase not in ('lift', 'retreat'):
        return goal
    deviation = path_metrics([actual], goal)
    if deviation['max_xy_error_m'] > DEPARTURE_XY_M or deviation['max_orientation_error_deg'] > MEASURED_ANGLE_DEG:
        raise RuntimeError('Finger actuation displaced the hand beyond the departure envelope: ' + str(deviation))
    goal[:2] = actual[:2]
    goal[3:] = actual[3:]
    return goal


def certify_path(planner, positions, goal, base_pose):
    fk = getattr(planner, '_icl062_hand_fk', None)
    if fk is None:
        fk = planner._icl062_hand_fk = HandKinematics(planner)
    metrics = path_metrics(fk.poses(positions, base_pose), goal)
    metrics['passed'] = bool(metrics['max_xy_error_m'] <= PLAN_XY_M
                             and metrics['max_orientation_error_deg'] <= PLAN_ANGLE_DEG
                             and metrics['max_z_reverse_step_m'] <= PLAN_Z_REVERSE_STEP_M
                             and metrics['z_reverse_total_m'] <= PLAN_Z_REVERSE_TOTAL_M
                             and metrics['endpoint_error_m'] <= PLAN_ENDPOINT_M)
    return metrics


def _native_vertical(planner, start, goal, base_pose):
    """Native collision checking remains enabled; never fall back to free motion."""
    from curobo.types import ToolPoseCriteria
    native = planner.motion_planner
    frames = list(native.tool_frames)
    default = {f: ToolPoseCriteria(device_cfg=planner.device_cfg) for f in frames}
    criteria = {f: ToolPoseCriteria(device_cfg=planner.device_cfg) for f in frames}
    # Arm bases have yaw only, so their Z is the world vertical. Keep all six
    # endpoint axes; nonterminal cost holds XY and orientation. A weak Z goal
    # cost discourages excursions; certification still requires monotonic Z.
    base_r = Rotation.from_quat(np.asarray(base_pose)[[4, 5, 6, 3]])
    assert np.linalg.norm(base_r.apply([0, 0, 1]) - [0, 0, 1]) < 1e-6
    criteria[planner.ee_link] = ToolPoseCriteria(
        terminal_pose_axes_weight_factor=[1., 1., 1., 1., 1., 1.],
        non_terminal_pose_axes_weight_factor=[1., 1., .05, 1., 1., 1.],
        project_distance_to_goal=False, device_cfg=planner.device_cfg)
    native.update_tool_pose_criteria(criteria)
    try:
        result = planner.plan_path(start, goal, base_pose)
    finally:
        native.update_tool_pose_criteria(default)
    if result['status'] == 'Success':
        positions = np.asarray(result['position'])
        check = certify_path(planner, np.vstack([start, positions]), goal, base_pose)
        result['vertical_validation'] = check
        if not check['passed']:
            result = dict(status='Fail', diagnostics={'reason': 'non_vertical_path_rejected', **check})
    return result


def plan_vertical(planner, start, goal, base_pose):
    result = _native_vertical(planner, start, goal, base_pose)
    if result['status'] == 'Success':
        return result
    # Near a change of joint configuration, a one-shot optimizer may move up
    # and down along its vertical corridor. Subdivide into native, collision-
    # checked vertical segments; every segment and the concatenation must pass.
    fk = HandKinematics(planner)
    initial = fk.poses([start], base_pose)[0]
    count = int(np.ceil(abs(goal[2]-initial[2])/.015))
    if count < 2 or count > 30:
        return result
    seed = np.asarray(start)
    parts = [seed[None, :]]
    checks = []
    for z in np.linspace(initial[2], goal[2], count+1)[1:]:
        waypoint = np.asarray(goal, float).copy(); waypoint[2] = z
        for trial in range(2):
            segment = _native_vertical(planner, seed, waypoint, base_pose)
            if segment['status'] == 'Success': break
        if segment['status'] != 'Success':
            return dict(status='Fail', diagnostics=dict(reason='strict_vertical_segment_infeasible',
                segment=len(checks), total_segments=count, details=segment.get('diagnostics'),
                original=result.get('diagnostics')))
        part = np.asarray(segment['position'])
        parts.append(part); seed = part[-1]
        checks.append(segment['vertical_validation'])
    positions = np.concatenate(parts)
    check = certify_path(planner, positions, goal, base_pose)
    check.update(segments=count, segment_checks=checks)
    if not check['passed']:
        return dict(status='Fail', diagnostics=dict(reason='segmented_vertical_path_rejected', **check))
    return dict(status='Success', position=positions, velocity=np.zeros_like(positions), vertical_validation=check)


def measured_guard(hand_pose, goal):
    metrics = path_metrics([hand_pose], goal)
    passed = (metrics['max_xy_error_m'] <= MEASURED_XY_M
              and metrics['max_orientation_error_deg'] <= MEASURED_ANGLE_DEG)
    if not passed:
        raise RuntimeError('Measured vertical motion left its corridor: ' + str(metrics))
    return metrics
