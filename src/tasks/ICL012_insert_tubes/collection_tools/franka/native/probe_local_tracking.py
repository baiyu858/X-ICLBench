import json,numpy as np
p,R=c.hand('left');state=c.state('tube0');j=c.rm.get_joint(c.robots['left'])[0]
print('LOCAL_TRACKING',json.dumps({'hand':p.tolist(),'tcp':(p+R@np.array([0,0,c.r['tcp_offset_m']])).tolist(),'tube':state,'joint_error':(j-c.targets['left']).tolist(),'target_joints':c.targets['left'].tolist()}),flush=True)
c.tick('diagnostic_settle',30)
p,R=c.hand('left');print('LOCAL_AFTER_SETTLE',p.tolist(),(p+R@np.array([0,0,c.r['tcp_offset_m']])).tolist(),(c.rm.get_joint(c.robots['left'])[0]-c.targets['left']).tolist(),flush=True)
