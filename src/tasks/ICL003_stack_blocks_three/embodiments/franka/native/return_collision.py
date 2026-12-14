"""Plan all return links around the measured completed stack, without moving objects."""
import numpy as np
from scipy.spatial.transform import Rotation
from icl061_scene import planner_table

def protect_stack(c,labels=('block_0','block_1','block_2'),margin=.010):
 from curobo._src.geom.types import SceneCfg
 boxes=[c.bounds(c.rigid[k]) for k in labels]
 low=np.min([a for a,b in boxes],axis=0)-margin
 high=np.max([b for a,b in boxes],axis=0)+margin
 center=(low+high)/2;dims=high-low;proof={}
 for side,robot in c.robots.items():
  base=robot.entity_origin_pose
  rot=Rotation.from_quat([*base[4:7],base[3]])
  pos=rot.inv().apply(center-np.asarray(base[:3]))
  q=rot.inv().as_quat()
  world=planner_table(c.row['layout'],base)
  world['cuboid']['completed_stack']={'dims':dims.tolist(),'pose':pos.tolist()+[float(q[3]),*q[:3].tolist()]}
  planner=c.rm.planner[robot.robot_name]
  planner.motion_planner.update_world(SceneCfg.create(world))
  planner.motion_planner_batch.update_world(SceneCfg.create(world))
  proof[side]=world
 return dict(labels=list(labels),measured_stack_world_low=low.tolist(),measured_stack_world_high=high.tolist(),margin_m=margin,per_arm_world=proof,mode='collision-aware full-link stack protection')
