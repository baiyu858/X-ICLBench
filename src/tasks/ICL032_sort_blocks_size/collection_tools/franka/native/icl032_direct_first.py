"""Screen complete same-arm routes before contact or tabletop handoff."""
import math
import numpy as np
from icl032_planning import top_down_quaternion


def defer_before_handoff(selected, pending, blocked):
    """Try every other pending object once before using a handoff fallback."""
    blocked.add(selected)
    if any(name not in blocked for name in pending):
        pending.append(selected)
        return True
    return False


def plan_complete_route(plan, start, approach, grasp, carry_z, release,
                        tcp_offset, yaws=None, park=None):
    """Chain approach through retreat, and optional parking, for each yaw.

    ``plan`` receives (joint_seed, world_hand_goal, phase). These are nominal
    precontact checks; execution must still replan from measured physical state.
    The caller retains the existing collision world and tolerances.
    """
    if yaws is None:
        yaws = (0., math.pi/2, math.pi, -math.pi/2)
    attempts = []
    for yaw in yaws:
        quat = top_down_quaternion(yaw)
        trial = dict(yaw_deg=math.degrees(yaw), quaternion_wxyz=quat, phases={})
        joints = np.asarray(start).copy()
        paths = {}
        points = (
            ('approach', approach), ('grasp', grasp),
            ('lift', [grasp[0], grasp[1], carry_z]),
            ('carry', [release[0], release[1], carry_z]),
            ('place', release),
            ('retreat', [release[0], release[1], carry_z]))
        for phase, point in points:
            goal = list(point)+quat
            goal[2] += tcp_offset
            path = plan(joints, goal, phase)
            trial['phases'][phase] = dict(status=path['status'],
                goal_hand_world=goal, diagnostics=path.get('diagnostics'))
            if path['status'] != 'Success':
                break
            values = np.asarray(path['position'])
            if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
                raise ValueError('Planner returned an invalid successful trajectory')
            joints = values[-1].copy()
            paths[phase] = path
        if len(paths) == len(points) and park is not None:
            path = park(joints)
            trial['phases']['park'] = dict(status=path['status'],
                diagnostics=path.get('diagnostics'))
            if path['status'] == 'Success':
                paths['park'] = path
            else:
                attempts.append(trial)
                continue
        attempts.append(trial)
        if len(paths) == len(points)+(park is not None):
            trial['complete_route_passed'] = True
            return quat, paths, attempts
    return None, None, attempts
