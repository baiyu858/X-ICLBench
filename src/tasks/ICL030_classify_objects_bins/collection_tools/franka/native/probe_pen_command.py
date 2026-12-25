import json,numpy as np
from scipy.spatial.transform import Rotation
from scene_planning import update
from strategy import rotation
assert not c.capture
c.report={}
if hasattr(c,'out'):del c.out
label='cat1_1';p,rr=c.pose(label);yaw=Rotation.from_matrix(rr).as_euler('xyz')[2];records=[]
for side in ['right','left']:
 update(c,side,exclude=[label]);planner=c.rm.planner[c.robots[side].robot_name]
 for delta in [0,np.pi/2,np.pi,-np.pi/2]:
  rot=rotation(yaw+delta);goal=p+np.array([0,0,.082])-rot@np.array([0,0,c.r['tcp_offset_m']]);q=Rotation.from_matrix(rot).as_quat()
  path=planner.plan_path(c.rm.get_joint(c.robots[side])[0],np.r_[goal,q[[3,0,1,2]]].tolist(),c.robots[side].entity_origin_pose)
  records.append({'arm':side,'delta':delta,'goal':goal.tolist(),'status':path['status'],'diagnostics':path.get('diagnostics')})
(c.TASK/'reports/pen_approach_probe.json').write_text(json.dumps(records,indent=2,default=str));print(json.dumps(records,default=str),flush=True)
