"""Preplan a continuous approach/descent pair without moving the robot."""
import math
import numpy as np


def top_down_quaternion(yaw):
    # World Z rotation followed by hand X rotation pi: hand +Z points down.
    return [0., math.cos(yaw/2), math.sin(yaw/2), 0.]


def plan_grasp_candidates(plan, start, approach, grasp, tcp_offset, yaws=None, descent_plan=None):
    attempts = []
    if yaws is None:
        yaws = (0., math.pi/2, math.pi, -math.pi/2)
    for yaw in yaws:
        quat = top_down_quaternion(yaw)
        entry = {'yaw_deg':math.degrees(yaw), 'quaternion_wxyz':quat}
        for label, position in [('approach', approach), ('grasp', grasp)]:
            target = list(position)+quat
            target[2] += tcp_offset
            seed = start if label == 'approach' else np.asarray(paths[0]['position'])[-1]
            path = (descent_plan if label=='grasp' and descent_plan is not None else plan)(seed, target)
            entry[label] = {'status':path['status'], 'target_hand_world':target,
                            'diagnostics':path.get('diagnostics'),'vertical_validation':path.get('vertical_validation')}
            if path['status'] != 'Success':
                break
            if label=='grasp':
                change=float(np.max(np.abs(np.asarray(path['position'])[-1]-seed)))
                entry[label]['max_joint_change_rad']=change
                if change>1.2:
                    entry[label]['status']='Rejected_branch_change'
                    break
            if label == 'approach':
                paths = [path]
            else:
                paths.append(path)
        attempts.append(entry)
        if entry.get('grasp', {}).get('status') == 'Success':
            return quat, paths, attempts
    return None, None, attempts
