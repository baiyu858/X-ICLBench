"""Preplan rim grasp and lift, with measured-tracking headroom at joint limits."""
import numpy as np
from scipy.spatial.transform import Rotation

def plan_grasp_candidates(plan,start,approach,grasp,tcp_offset,*,quaternions,lift,joint_limits,minimum_margin=.06):
    attempts=[];feasible=[]
    lo,hi=np.asarray(joint_limits,float).T
    for quat in quaternions:
        entry={'quaternion_wxyz':quat};paths=[];seed=np.asarray(start)
        rot=Rotation.from_quat(np.asarray(quat)[[1,2,3,0]])
        for label,point in [('approach',approach),('grasp',grasp),('lift',lift)]:
            goal=(np.asarray(point)-rot.apply([0,0,tcp_offset])).tolist()+list(quat)
            path=plan(seed,goal)
            entry[label]={'status':path['status'],'target_hand_world':goal,'diagnostics':path.get('diagnostics')}
            if path['status']!='Success':break
            paths.append(path);seed=np.asarray(path['position'])[-1]
        attempts.append(entry)
        if len(paths)!=3:continue
        endpoints=np.asarray([np.asarray(p['position'])[-1] for p in paths])
        margin=float(np.min(np.minimum(endpoints-lo,hi-endpoints)))
        entry['joint_limit_margin_rad']=margin;entry['required_margin_rad']=minimum_margin
        if margin<minimum_margin:
            entry['rejected']='joint_limit_margin';continue
        cost=float(sum(np.abs(np.diff(np.asarray(p['position']),axis=0)).sum() for p in paths))
        entry['joint_travel_cost']=cost
        feasible.append((cost,quat,paths))
        # Candidates are ordered: vertical first, then source-style tangential tilt.
        # All accepted candidates have a complete native collision-checked lift.
        return quat,paths,attempts
    return None,None,attempts
