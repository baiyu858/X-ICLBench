"""Choose arm and symmetric jaw orientation with collision-aware nominal plans."""
import numpy as np
from scipy.spatial.transform import Rotation
def choose(c,p0,r0,sp,sr):
 local_tool=np.column_stack([[0,1,0],[1,0,0],[0,0,-1]])
 grasp=p0+r0@np.asarray(c.geometry['grasp_local_m'])
 desired=sr@Rotation.from_euler('x',np.pi/2).as_matrix()
 seated=sp+sr@np.r_[c.pair['center_xy_m'],c.geometry['socket_surface_z_m']]
 high=max(float(p0[2]+.17),float(seated[2]+.14));diagnostics=[]
 variant=getattr(c,'route_variant',0)
 preferred='left' if (sp[0] if variant else p0[0])<0 else 'right'
 pin_options=[np.pi,0] if variant else [0,np.pi]
 jaw_options=[np.pi,0] if variant else [0,np.pi]
 for side in [preferred,'right' if preferred=='left' else 'left']:
  planner=c.rm.planner[c.robots[side].robot_name]
  for flip in jaw_options:
   tool=r0@local_tool@Rotation.from_euler('z',flip).as_matrix()
   hand=grasp-tool@[0,0,c.r['tcp_offset_m']]
   gt=tool.T@(p0-hand);gr=tool.T@r0
   for pin_flip in pin_options:
    desired=sr@Rotation.from_euler('x',np.pi/2).as_matrix()@Rotation.from_euler('y',pin_flip).as_matrix()
    endrot=desired@gr.T
    for center in [[p0[0],p0[1],high],[0.,.05,high]]:
     seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);points=[(hand+[0,0,.1],tool),(hand,tool),(np.array(center)-tool@gt,tool),(np.array(center)-endrot@gt,endrot),(seated+[0,0,.14]-endrot@gt,endrot),(seated+[0,0,.026]-endrot@gt,endrot)]
     passed=True
     for phase,(pos,rot) in enumerate(points):
      q=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
      path=planner.plan_path(seed,np.r_[pos,q].tolist(),c.robots[side].entity_origin_pose)
      if path['status']!='Success':passed=False;break
      seed=np.asarray(path['position'])[-1]
     diagnostics.append({'arm':side,'jaw_flip_rad':float(flip),'pin_symmetry_rad':float(pin_flip),'rotation_workspace':center,'passed':passed,'last_nominal_phase':phase})
     if passed:
      c.report['nominal_grasp_route_candidates']=diagnostics;c.save()
      return side,tool,np.array(center),desired
 c.report['nominal_grasp_route_candidates']=diagnostics;c.save()
 raise RuntimeError('No collision-aware nominal grasp/transfer route among both arms and symmetric jaw orientations')
