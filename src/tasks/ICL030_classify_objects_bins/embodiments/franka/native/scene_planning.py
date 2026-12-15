import copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from icl061_scene import planner_table
WALLS=[('bottom',[0,0,-.0355],[.252,.168,.006]),('left',[-.122,0,0],[.008,.168,.077]),('right',[.122,0,0],[.008,.168,.077]),('front',[0,-.08,0],[.236,.008,.077]),('back',[0,.08,0],[.236,.008,.077])]
def initial_model(layout,base,task,states=None,exclude=()):
 model=planner_table(layout,base);base=np.asarray(base);br=Rotation.from_quat(base[[4,5,6,3]]);manifest=json.loads((Path(task)/'source/x5/clean/episode_000/layout_manifest.json').read_text());models={x['label']:x for x in manifest['objects']}
 for kind in ['Geometry','Rigid']:
  for instances in layout.get(kind,{}).values():
   for inst in instances:
    label=inst['label'];p=np.asarray(inst['default_pos']);rot=Rotation.from_quat(np.asarray(inst['default_ori'])[[1,2,3,0]])
    if states is not None and label in states:p,rm=states[label];rot=Rotation.from_matrix(rm)
    parts=WALLS if label.startswith('basket') else [('body',[0,0,0],models[label]['extents_m'])]
    for name,center,dims in parts:
     pos=br.inv().apply(p+rot.apply(center)-base[:3]);q=(br.inv()*rot).as_quat()
     if label in exclude:pos=np.array([100,100,100.])
     model['cuboid'][label+'_'+name]={'dims':list(dims),'pose':pos.tolist()+q[[3,0,1,2]].tolist()}
 # Fixed storage for other-arm collision boxes, refreshed from stage before planning.
 for i in range(15):model['cuboid']['other_arm_'+str(i)]={'dims':[.001]*3,'pose':[100.+i,100,100,1,0,0,0]}
 return model

def update(c,side,exclude=()):
 from curobo._src.geom.types import SceneCfg
 from pxr import UsdGeom,Usd
 states={label:c.pose(label) for label in c.objects};robot=c.robots[side];model=initial_model(c.layout,robot.entity_origin_pose,c.TASK,states,exclude)
 other=c.robots['right' if side=='left' else 'left'];base=np.asarray(robot.entity_origin_pose);br=Rotation.from_quat(base[[4,5,6,3]])
 # Collision body bounds track the rendered, measured physics state after forward().
 c.env.sim.sim.forward();cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
 root=other.arm_prim_path if hasattr(other,'arm_prim_path') else None
 roots=[p for p in c.stage.Traverse() if p.HasAPI(__import__('pxr.UsdPhysics',fromlist=['']).ArticulationRootAPI)]
 other_root=roots[1] if side=='left' else roots[0]
 idx=0
 if not hasattr(c,'arm_link_bounds'):c.arm_link_bounds={}
 body_names=c.rm.robot_key[c.rm.robot_list.index(other)].body_names
 for child in other_root.GetChildren():
  if idx>=15:break
  if child.GetName() not in body_names:continue
  key=str(child.GetPath())
  if key not in c.arm_link_bounds:
   box=cache.ComputeRelativeBound(child,child).ComputeAlignedRange()
   if box.IsEmpty():continue
   lo,hi=np.asarray(box.GetMin()),np.asarray(box.GetMax())
   if np.max(hi-lo)>1.5:continue
   c.arm_link_bounds[key]=((lo+hi)/2,np.maximum(hi-lo,.001))
  center,dims=c.arm_link_bounds[key]
  measured=np.asarray(c.rm.get_link_pose(other,link_name=child.GetName(),is_relative=False)[0]);rot=Rotation.from_quat(measured[[4,5,6,3]])
  p=br.inv().apply(measured[:3]+rot.apply(center)-base[:3]);q=(br.inv()*rot).as_quat();model['cuboid']['other_arm_'+str(idx)]={'dims':dims.tolist(),'pose':p.tolist()+q[[3,0,1,2]].tolist()};idx+=1
 assert idx>=9,('Missing other-arm measured link proxies',idx,body_names)
 planner=c.rm.planner[robot.robot_name]
 while hasattr(planner,'wrapped'):planner=planner.wrapped
 cfg=SceneCfg.create(model)
 for solver in (planner.motion_planner,planner.motion_planner_batch,planner.ik_solver):solver.update_world(cfg)
 planner.scene_model=copy.deepcopy(model)
 c.report.setdefault('planning_world_updates',[]).append({'frame':c.frames,'arm':side,'excluded_for_target_contact':list(exclude),'obstacles':len(model['cuboid']),'other_arm_boxes':idx,'other_arm_pose_source':'measured physical link transforms plus cached link-local visual bounds'})
