"""Motor-only packing of five source blocks, two long blocks before three small blocks."""
import json,itertools
import numpy as np
from scipy.spatial.transform import Rotation
from icl061_scene import planner_table
ORDER=('blue_arch','green_long','green_small','red_small','cyan_small')
def down(angle):return (Rotation.from_euler('z',angle)*Rotation.from_euler('x',np.pi)).as_matrix()
def hold(c,n,phase):
 for _ in range(n):c.tick(phase)
def make_world(c,s,exclude):
 from pxr import Usd,UsdGeom
 rob=c.robots[s];base=rob.entity_origin_pose;rot=Rotation.from_quat(np.roll(base[3:],-1));world=planner_table(c.row['layout'],base);boxes=[]
 models={x['label']:x for x in c.row['manifest']['objects']}
 for name,obj in c.rigid.items():
  if name in exclude:continue
  p,r=c.pose(name)
  if name=='pack_box':
   for part in models[name]['wall_parts']:boxes.append((p+r@np.asarray(part['center_m']),np.asarray(part['extents_m']),r,name+'/'+part['name']))
  else:
   # Preserve each block's measured source orientation. A world-axis AABB
   # fills empty corners around rotated long blocks and can falsely block
   # both grippers from a collision-free neighbouring grasp.
   vertices=np.asarray(models[name]['support_vertices_m']);lo=vertices.min(0);hi=vertices.max(0)
   boxes.append((p+r@((lo+hi)/2),hi-lo,r,name))
 # Actual other robot links remain obstacles throughout this serial task.
 other='right' if s=='left' else 'left';idx=list(c.arm_sides).index(other);asset=c.env.robot_manager.robot_key[idx]
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'],False,True)
 # The robot articulation root path is present on the native asset config.
 root=asset.cfg.prim_path.replace('.*','0')
 stage=c.env.scene_manager.stage
 for name in ['panda_link0','panda_link1','panda_link2','panda_link3','panda_link4','panda_link5','panda_link6','panda_link7','panda_hand']:
  prim=stage.GetPrimAtPath(root+'/'+name)
  if not prim:continue
  b=cache.ComputeWorldBound(prim).ComputeAlignedRange()
  if not b.IsEmpty():
   lo,hi=np.asarray(b.GetMin()),np.asarray(b.GetMax());boxes.append(((lo+hi)/2,np.maximum(hi-lo,.001),np.eye(3),'other_arm/'+name))
 assert len(boxes)<=32
 for i in range(32):
  if i<len(boxes):
   p,d,r,name=boxes[i];q=(rot.inv()*Rotation.from_matrix(r)).as_quat();point=rot.inv().apply(p-np.asarray(base[:3]));item=dict(dims=np.maximum(d,.001).tolist(),pose=point.tolist()+[q[3],*q[:3]])
  else:item=dict(dims=[.001]*3,pose=[0,0,-10-i,1,0,0,0])
  world['cuboid']['obstacle_%02d'%i]=item
 return world,[x[3] for x in boxes]
def protect_scene(c,exclude=()):
 from curobo._src.geom.types import SceneCfg
 proof={}
 for s,rob in c.robots.items():
  world,names=make_world(c,s,set(exclude));planner=c.rm.planner[rob.robot_name]
  planner.motion_planner.update_world(SceneCfg.create(world));planner.motion_planner_batch.update_world(SceneCfg.create(world));proof[s]=names
 return dict(excluded=list(exclude),obstacles=proof,actual_poses=True)
def plan(c,s,pos,rot,joints=None,tcp=True,vertical=False,level=False):
 p=np.asarray(pos)-(np.asarray(rot)@np.array([0,0,c.r['tcp_offset_m']]) if tcp else 0);q=Rotation.from_matrix(rot).as_quat();rob=c.robots[s]
 planner=c.rm.planner[rob.robot_name];start=c.rm.get_joint(rob)[0] if joints is None else joints;goal=p.tolist()+[q[3],*q[:3]]
 if not (vertical or level):return planner.plan_path(start,goal,rob.entity_origin_pose)
 from curobo.types import ToolPoseCriteria
 frames=list(planner.motion_planner.tool_frames);default={f:ToolPoseCriteria(device_cfg=planner.device_cfg) for f in frames};criteria=dict(default)
 criteria[planner.ee_link]=ToolPoseCriteria(terminal_pose_axes_weight_factor=[1.]*6,non_terminal_pose_axes_weight_factor=([1,1,0,1,1,1] if vertical else [0,0,1,1,1,0]),device_cfg=planner.device_cfg)
 planner.motion_planner.update_tool_pose_criteria(criteria)
 try:
  result=planner.plan_path(start,goal,rob.entity_origin_pose)
  if level and result['status']=='Success':
   from curobo.types import JointState
   js=JointState.from_position(planner.device_cfg.to_device(np.ascontiguousarray(result['position'])).contiguous(),joint_names=list(planner.motion_planner.joint_names))
   fk=planner.motion_planner.compute_kinematics(js).tool_poses.to_dict()[planner.ee_link]
   base=np.asarray(rob.entity_origin_pose);br=Rotation.from_quat(np.roll(base[3:],-1))
   positions=br.apply(fk.position.detach().cpu().numpy())+base[:3]
   rotations=br*Rotation.from_quat(np.roll(fk.quaternion.detach().cpu().numpy(),-1,axis=1))
   # Whole open finger envelope is conservative for the closed carry.
   vertices=np.concatenate([x['vertices_hand_m'] for x in c.finger_envelopes[s]['parts']])
   lowest=min(float((r.apply(vertices)+p)[:,2].min()) for r,p in zip(rotations,positions))
   bp,_=c.pose('pack_box');rim=bp[2]+next(x for x in c.row['manifest']['objects'] if x['label']=='pack_box')['rim_z_m']
   result['measured_open_finger_min_z_m']=lowest
   if lowest<rim+.012:result=dict(status='FingerClearanceRejected',diagnostics=dict(lowest_z_m=lowest,rim_z_m=float(rim)))
  return result
 finally:planner.motion_planner.update_tool_pose_criteria(default)
def release_target(c,side,center,rotation,offset,models):
 # Native open fingers must clear both rim and already packed block tops.
 bp,_=c.pose('pack_box');top=bp[2]+models['pack_box']['rim_z_m']
 packed={x['object'] for x in c.report.get('packing_steps',[])}
 for label in packed:
  p,r=c.pose(label);vertices=np.asarray(models[label]['support_vertices_m'])@r.T+p
  top=max(top,float(vertices[:,2].max()))
 finger=np.concatenate([x['vertices_hand_m'] for x in c.finger_envelopes[side]['parts']])
 target=center-rotation@offset
 target[2]=max(target[2],top+.008-float((finger@rotation.T)[:,2].min()))
 return target
def run_task(c):
 from icl061_motion import plan_joint_with_graph
 from diagnose_fingers import measure
 c.finger_envelopes=measure(c)
 (c.out/'open_finger_collision_envelopes.json').write_text(json.dumps(c.finger_envelopes,indent=2))
 specs={x['label']:x for x in json.loads((__import__('pathlib').Path(__file__).resolve().parents[1]/'configs/task_spec.json').read_text())['objects']}
 models={x['label']:x for x in c.row['manifest']['objects']}
 c.report.update(controller_mode='fresh_motor_only_five_block_packing',physics_attachments_used=False,object_teleport_used=False,packing_steps=[],lift_evidence={});c.save()
 hold(c,3,'initial_source_settle')
 for label in ORDER:
  c.report['current_object']=label;c.report['collision_scene']=protect_scene(c,exclude=(label,));c.save()
  p,ori=c.pose(label);point=p+ori@np.array(specs[label]['grasp_local_m']);point[2]+=0.002
  yaw=Rotation.from_matrix(ori).as_euler('xyz')[2];choice=None;trials=[]
  boxpos,boxrot=c.pose('pack_box');slot=c.row['manifest']['slots_local_xy'][label];ideal=boxpos+boxrot@np.r_[slot,0]
  sides=sorted(c.arm_sides,key=lambda s:max(np.linalg.norm(np.asarray(c.r['arms'][s]['base_pos'])[:2]-point[:2]),np.linalg.norm(np.asarray(c.r['arms'][s]['base_pos'])[:2]-ideal[:2])))
  for side in sides:
   for offset in ([np.pi/2,-np.pi/2,0,np.pi] if label in ORDER[:2] else [0,np.pi/2,np.pi,-np.pi/2]):
    rot=down(yaw+offset);j=c.rm.get_joint(c.robots[side])[0];paths=[]
    for ix,target in enumerate((point+[0,0,.07],point,point+[0,0,.08])):
     path=plan(c,side,target,rot,j,vertical=ix>0)
     if path['status']!='Success':break
     paths.append(path);j=np.asarray(path['position'])[-1]
    # Reject a grasp whose nominal payload-aligned full transfer cannot
    # reach the source slot. This remains pure planning, no scene mutation.
    grasp_segments=len(paths)
    if grasp_segments==3:
     desired=boxrot@Rotation.from_euler('z',np.pi if label=='blue_arch' else 0).as_matrix();rr=desired@(rot.T@ori).T
     hand_at_grasp=point-rot@np.array([0,0,c.r['tcp_offset_m']]);off=rot.T@(p-hand_at_grasp);zero=np.asarray(models[label]['support_vertices_m'])@desired.T
     center=boxpos+boxrot@np.r_[slot,0];rim=boxpos[2]+models['pack_box']['rim_z_m'];center[2]=max(rim+.012-float(zero[:,2].min()),boxpos[2]+models['pack_box']['floor_z_m']-float(zero[:,2].min())+.015);target=release_target(c,side,center,rr,off,models)
     for ix,dest in enumerate((target+[0,0,.04],target,target+[0,0,.08])):
      path=plan(c,side,dest,rr,j,tcp=False,vertical=ix>0,level=ix==0)
      if path['status']!='Success':break
      paths.append(path);j=np.asarray(path['position'])[-1]
    trials.append(dict(side=side,yaw=float(yaw+offset),segments=len(paths),vertical_source_descent=True,nominal_complete_transfer_checked=True))
    if len(paths)==6:choice=(side,rot,paths[0]);break
   if choice:break
  c.report.setdefault('grasp_candidates',{})[label]=trials;c.save()
  if not choice:raise RuntimeError('No collision-aware grasp route for '+label)
  s,rot,path=choice;c.grips[s]=c.r['gripper_open_m'];c.move(s,point+[0,0,.07],rot,'approach_'+label,tcp=True,preplanned=path)
  c.move(s,point,rot,'grasp_'+label,tcp=True,preplanned=plan(c,s,point,rot,vertical=True));c.grips[s]=0.;hold(c,15,'close_'+label)
  before,_=c.pose(label);hp,hr=c.hand(s);c.move(s,hp+[0,0,.08],hr,'lift_'+label,preplanned=plan(c,s,hp+[0,0,.08],hr,tcp=False,vertical=True))
  lifted,objectrot=c.pose(label);rise=float(lifted[2]-before[2]);c.report['lift_evidence'][label]=rise;c.save()
  if rise<.025:raise RuntimeError('Actual physical lift failed '+label+': '+str(rise))
  hp,hr=c.hand(s);offset=hr.T@(lifted-hp);relative_rotation=hr.T@objectrot
  boxpos,boxrot=c.pose('pack_box');desired=boxrot@Rotation.from_euler('z',np.pi if label=='blue_arch' else 0).as_matrix();release_rotation=desired@relative_rotation.T
  # The physical fingers must stay above the rim and packed neighbours while
  # opening. Release a short distance above the shallow tray, then let gravity
  # seat the unrestrained block on the dynamic box bottom.
  zero=np.asarray(models[label]['support_vertices_m'])@desired.T
  rim=boxpos[2]+models['pack_box']['rim_z_m'];bottom_clearance=.012
  center=boxpos+boxrot@np.r_[slot,0];center[2]=max(rim+bottom_clearance-float(zero[:,2].min()),boxpos[2]+models['pack_box']['floor_z_m']-float(zero[:,2].min())+.015)
  target=release_target(c,s,center,release_rotation,offset,models)
  above=target+[0,0,.04]
  c.move(s,above,release_rotation,'carry_'+label,preplanned=plan(c,s,above,release_rotation,tcp=False,level=True))
  c.move(s,target,release_rotation,'place_'+label,preplanned=plan(c,s,target,release_rotation,tcp=False,vertical=True))
  actual,_=c.pose(label);delta=center-actual
  if np.linalg.norm(delta[:2])>.003:
   hp,hr=c.hand(s);c.move(s,hp+np.r_[delta[:2],0],hr,'align_'+label)
  # Settle the measured hand/payload before opening: the joint-path finish
  # tolerance permits residual downward velocity, unsafe for narrow slots.
  hold(c,12,'pre_release_settle_'+label)
  for grip in np.linspace(float(np.min(c.rm.get_end_effector_real_val(c.robots[s])[0])),c.r['gripper_open_m'],30):c.grips[s]=float(grip);c.tick('release_'+label)
  hold(c,10,'release_'+label);hp,hr=c.hand(s);c.move(s,hp+[0,0,.08],hr,'retreat_'+label,preplanned=plan(c,s,hp+[0,0,.08],hr,tcp=False,vertical=True))
  c.report['collision_scene']=protect_scene(c);c.save();robot=c.robots[s]
  c.run_path(s,plan_joint_with_graph(c.rm.planner[robot.robot_name],c.rm.get_joint(robot)[0],c.home[s]),s+'_home')
  hold(c,10,'seat_'+label);final,_=c.pose(label);bp,br=c.pose('pack_box');local=br.T@(final-bp)
  c.report['packing_steps'].append(dict(object=label,arm=s,observed_lift_m=rise,final_position_m=final.tolist(),final_box_local_position_m=local.tolist(),source_slot_local_xy=slot,released=True,physical_grasp=True));c.save()
  ix,iy=models['pack_box']['inner_xy_m']
  if abs(local[0])>ix/2 or abs(local[1])>iy/2:raise RuntimeError('Released block center outside box: '+label)
 return dict(passed=True,manipulation_order=list(ORDER),physical_lifts=c.report['lift_evidence'],complete_five_objects=True)
