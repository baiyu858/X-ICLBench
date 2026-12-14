"""Preplan a continuous approach/descent pair without moving the robot."""
import math
import numpy as np


def top_down_quaternion(yaw):
    # World Z rotation followed by hand X rotation pi: hand +Z points down.
    return [0., math.cos(yaw/2), math.sin(yaw/2), 0.]


def plan_grasp_candidates(plan, start, approach, grasp, tcp_offset, yaws=None):
    attempts = []
    feasible=[]
    if yaws is None:
        yaws = (0., math.pi/2, math.pi, -math.pi/2)
    for yaw in yaws:
        quat = top_down_quaternion(yaw)
        entry = {'yaw_deg':math.degrees(yaw), 'quaternion_wxyz':quat}
        for label, position in [('approach', approach), ('grasp', grasp)]:
            target = list(position)+quat
            target[2] += tcp_offset
            seed = start if label == 'approach' else np.asarray(paths[0]['position'])[-1]
            path = plan(seed, target)
            entry[label] = {'status':path['status'], 'target_hand_world':target,
                            'diagnostics':path.get('diagnostics')}
            if path['status'] != 'Success':
                break
            if label == 'approach':
                paths = [path]
            else:
                paths.append(path)
        attempts.append(entry)
        if entry.get('grasp', {}).get('status') == 'Success':
            # Prefer a continuous descent with little joint reconfiguration.
            descent=np.asarray(paths[1]['position'])
            approach_path=np.asarray(paths[0]['position'])
            cost=float(np.abs(np.diff(descent,axis=0)).sum()+.1*np.abs(np.diff(approach_path,axis=0)).sum())
            entry['joint_travel_cost']=cost
            feasible.append((cost,quat,list(paths)))
    if feasible:
        _,quat,paths=min(feasible,key=lambda item:item[0])
        return quat,paths,attempts
    return None, None, attempts
