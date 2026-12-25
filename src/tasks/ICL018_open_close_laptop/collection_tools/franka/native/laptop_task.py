import copy,json,time,math
import numpy as np
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from franka_adapter import Arm,Planner,FingerGeometry,collision_local_vertices
class LaptopBackend(Planner):
 def __init__(self,e):
  self.env=e
  super().__init__(e)
 def scene(self,index,carried,phase):
  from pxr import Usd,UsdGeom
  from laptop_expert import laptop_links
  # Reuse native table + measured other Panda; laptop is an articulation.
  saved=self.c.rigid;self.c.rigid={}
  try:model=super().scene(index,carried,phase)
  finally:self.c.rigid=saved
  base=self.e.arms[index].kine.base;cache=UsdGeom.XformCache()
  for label,prim in zip(['laptop_base','laptop_lid'],laptop_links(self.e)):
   frame=np.asarray(cache.GetLocalToWorldTransform(prim)).T
   key=str(prim.GetPath())
   if key not in self.object_bounds:
    # Use bounds along rigid link axes, not a rotated world's AABB.
    # Include the actual collision meshes and visible descendants.
    inverse=np.linalg.inv(frame);parts=[]
    try:parts.append(collision_local_vertices(self.stage,prim))
    except RuntimeError:pass
    for mesh_prim in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
     if not mesh_prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(mesh_prim).ComputeVisibility()=='invisible':continue
     points=np.asarray(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get())
     if not points.size:continue
     m=inverse@np.asarray(cache.GetLocalToWorldTransform(mesh_prim)).T
     parts.append(points@m[:3,:3].T+m[:3,3])
    if not parts:raise RuntimeError('No laptop geometry for oriented bounds: '+key)
    points=np.concatenate(parts);self.object_bounds[key]=(points.min(0),points.max(0))
   low,high=self.object_bounds[key];basis=frame[:3,:3]
   scale=np.linalg.norm(basis,axis=0);rotation=basis/scale
   assert np.linalg.det(rotation)>.99
   center=frame[:3,3]+basis@((low+high)*.5)
   dims=np.maximum((high-low)*scale,.001)
   self.c.report['planner_object_geometry']='source mesh bounds in robot-relative rigid laptop link frames'
   intentional=label=='laptop_lid' and phase in ['pinch','hinge','release','release_escape','press','reverse_close']
   if intentional:center=np.array([100.,100.,100.])
   if label=='laptop_base' and phase=='release_escape':dims=np.maximum(dims-[.006,.006,.004],.001)
   pos=base[:3,:3].T@(center-base[:3,3]);rot=base[:3,:3].T@rotation;q=np.roll(Rotation.from_matrix(rot).as_quat(),1).tolist();model['cuboid'][label]=dict(dims=dims.tolist(),pose=pos.tolist()+q)
  return model
 def prepare(self,index,carried,phase):
  from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg
  p=super().prepare(index,carried,phase)
  # Preserve native spheres; place the two locked finger joints at the
  # opening commanded for this planned segment rather than always 40 mm.
  opening=.04 if phase in ['approach','return_home','release_escape'] else (self.e.args.pinch_preopen_m if phase=='pinch' else float(self.e.args.opening_grip_mm)/1000.)
  cache=getattr(self,'gripper_kinematics',{});self.gripper_kinematics=cache
  key=(index,opening)
  if key not in cache:
   cfg=copy.deepcopy(p.robot_cfg)
   cfg['robot_cfg']['kinematics']['lock_joints']={f'panda_finger_joint{i}':opening for i in [1,2]}
   cache[key]=KinematicsCfg.from_robot_yaml_file(cfg,device_cfg=p.device_cfg).kinematics_config
  p.motion_planner.kinematics.update_kinematics_config(cache[key])
  # Fingers intentionally contact the laptop; keep native physical collisions.
  # Check their actual triangles against table/other arm during every path.
  # Laptop base remains an obstacle for every non-contact robot link.
  contact=phase in ['pinch','hinge','release','release_escape','press','reverse_close']
  if contact:p.motion_planner.disable_link_collision(['panda_leftfinger','panda_rightfinger'])

  p.motion_planner._icl018_current_backend=self
  if not getattr(p.motion_planner,'_icl018_diagnostic_v2',False):
   original=p.motion_planner.plan_pose
   if getattr(p.motion_planner,'_icl018_diagnostic',False):
    original=dict(zip(original.__code__.co_freevars,(c.cell_contents for c in original.__closure__)))['original']
   def observed(*args,**kwargs):
    result=original(*args,**kwargs)
    if result is not None and not bool(result.success.all()):
     def compact(v,depth=0):
      if v is None or isinstance(v,(str,int,float,bool)):return v
      if hasattr(v,'detach') and hasattr(v,'cpu'):
       a=v.detach().cpu().numpy()
       return a.tolist() if a.size<1500 else dict(shape=list(a.shape),min=float(a.min()),max=float(a.max()))
      if depth<2 and hasattr(v,'__dict__'):return {k:compact(z,depth+1)for k,z in vars(v).items()if not k.startswith('_')}
      return str(v)[:1000]
     with (p.motion_planner._icl018_current_backend.c.out/'native_failed_solver_results.jsonl').open('a')as f:f.write(json.dumps(compact(result))+'\n')
    return result
   p.motion_planner.plan_pose=observed;p.motion_planner._icl018_diagnostic_v2=True
  solver=p.motion_planner.trajopt_solver
  if not getattr(solver,'_icl018_constraint_diagnostic_v2',False):
   get_result=solver._get_result
   if getattr(solver,'_icl018_constraint_diagnostic',False):
    get_result=dict(zip(get_result.__code__.co_freevars,(c.cell_contents for c in get_result.__closure__)))['get_result']
   def result_with_constraints(*args,**kwargs):
    metrics=kwargs.get('metrics_result',args[1] if len(args)>1 else None)
    interpolated=kwargs.get('interpolated_metrics',args[2] if len(args)>2 else None)
    evidence={}
    for label,m in [('optimized',metrics),('interpolated',interpolated)]:
     if m is None:continue
     evidence[label]={}
     for group in ['constraints','hybrid_costs_constraints']:
      collection=getattr(m.costs_and_constraints,group)
      evidence[label][group]={}
      for name,value in zip(collection.names,collection.values):
       a=value.detach().cpu().numpy();evidence[label][group][name]=dict(shape=list(a.shape),max=float(a.max()),min=float(a.min()),per_seed_max=a.reshape(a.shape[0],-1).max(1).tolist())
       if name=='scene_collision' and a.max()>0 and label=='optimized':
        loc=np.unravel_index(np.argmax(a),a.shape);sphere=np.asarray(m.state.robot_spheres.detach().cpu())[loc[0],loc[1],loc[2]]
        k=p.motion_planner.kinematics.config.kinematics_config
        link=k.all_link_names[int(k.link_sphere_idx_map[loc[2]])]
        evidence[label][group][name].update(worst_index=list(map(int,loc)),sphere=sphere.tolist(),link=link,world=p.motion_planner._icl018_current_backend.last_world)

    result=get_result(*args,**kwargs)
    if not bool(result.success.any()):
     with (p.motion_planner._icl018_current_backend.c.out/'native_constraint_failures.jsonl').open('a')as f:f.write(json.dumps(evidence)+'\n')
    return result
   solver._get_result=result_with_constraints;solver._icl018_constraint_diagnostic_v2=True
  self.c.report['planner_gripper_model']=dict(phase=phase,opening_m=opening,native_spheres_preserved=True)
  return p
 def plan_pose(self,index,current,position,orientation,phase,carried=None):
  path=super().plan_pose(index,current,position,orientation,phase,carried)
  if phase in ['pinch','hinge','release','release_escape','press','reverse_close']:
   base=self.e.arms[index].kine.base;boxes=[]
   for name,b in self.last_world['cuboid'].items():
    if name in ['table','laptop_lid','laptop_base']:continue
    pose=np.asarray(b['pose']);center=base[:3,3]+base[:3,:3]@pose[:3];rotation=base[:3,:3]@Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix()
    if np.linalg.norm(center)>50:continue
    boxes.append((name,center,rotation,np.asarray(b['dims'])))
   opening=self.e.args.pinch_preopen_m if phase=='pinch' else float(self.e.args.opening_grip_mm)/1000.
   try:self.e.finger_geometry.check_path(path,self.e.arms[index].kine.fk,opening,boxes,table_z=.765)
   except RuntimeError as error:raise RuntimeError('cuRobo pose planning failed: exact Panda finger mesh rejected '+str(error))from error
  return path
 def plan_joints(self,index,current,goal,phase):
  return super().plan_joints(index,current,goal,phase)

def run(c):
 from scene_probe_options import options
 from laptop_expert import run as expert
 e=SimpleNamespace(c=c,native_env=c.env,manager=c.rm,physics_dt=c.env.dt,args=options(),result={},stage=c.env.scene_manager.stage,native_objects=c.articulation,repo=c.runtime_repo)
 override=c.row.get('_strategy_overrides',{})
 for k,v in override.items():
  if hasattr(e.args,k):setattr(e.args,k,v)
 assert e.args.open_regrip_at_deg is None or (75.<=e.args.open_regrip_at_deg<=88. and e.args.regrip_at_peak_mm in (-6.,4.,8.))
 assert e.args.preferred_regrasp_pitch_deg in (None,-25.,0.,-20.,20.,-40.,40.,-55.,55.)
 assert isinstance(e.args.recover_open_regrip,bool)
 assert not e.args.recover_open_regrip or e.args.regrip_at_peak_mm in (-6.,4.,8.)
 assert .004<=e.args.pinch_preopen_m<=.018
 assert 0.<=e.args.open_insertion_mm<=6.
 assert 0.<=e.args.close_centering_mm<=8.
 assert 4.<=e.args.open_insertion_start_deg<=24. and 12.<=e.args.open_insertion_span_deg<=40.
 assert 8.<=e.args.open_preview_from_deg<=65. and e.args.open_step_deg in (4.,6.)
 assert e.args.close_wrist_policy in ('reverse','reverse_regrasp','feedback')
 assert 0.<=e.args.open_coarse_until_deg<=45. and e.args.press_step_deg in (4.,5.,6.,8.,10.)
 assert e.args.preferred_regrasp_station is None or .035<=e.args.preferred_regrasp_station<=.105
 assert 0.<=e.args.front_grasp_inset_mm<=3.
 assert -3.<=e.args.front_grasp_normal_mm<=3.
 assert 0.<=e.args.side_grasp_lift_mm<=15.
 assert 0.<=e.args.side_grasp_inset_mm<=3.
 assert not e.args.finish_open_with_press or e.args.press_from_peak
 assert e.args.regrasp_at is None or 20.<=e.args.regrasp_at<=80.
 assert e.args.open_angle in (92.5,94.,96.,100.) and .12<=e.args.release_clearance_hold_s<=.4
 assert e.args.lip_lift_mm in (0.,5.,8.)
 assert .65<=e.args.max_hinge_joint_excursion_rad<=3.
 assert e.args.feedback_regrasp_at_deg is None or (
  e.args.regrasp_at is None and e.args.open_step_deg==4. and 12.<=e.args.feedback_regrasp_at_deg<=80.
 )
 assert e.args.regrasp_open_insertion_mm is None or 0.<=e.args.regrasp_open_insertion_mm<=6.
 assert e.args.stop_at_measured_open_deg is None or (
  e.args.open_step_deg==4. and 92.<=e.args.stop_at_measured_open_deg<=e.args.open_angle
 )
 assert e.args.reverse_regrasp_press_at_deg is None or (
  e.args.close_wrist_policy=='reverse_regrasp' and e.args.press_after_reverse
  and not e.args.press_from_peak and 45.<=e.args.reverse_regrasp_press_at_deg<=60.
 )
 assert e.args.feedback_close_press_at_deg is None or (
  e.args.close_wrist_policy in ('reverse_regrasp','feedback') and e.args.press_after_reverse
  and not e.args.press_from_peak and 45.<=e.args.feedback_close_press_at_deg<=65.
 )
 assert e.args.reverse_close_press_at_deg is None or (
  e.args.close_wrist_policy=='reverse_regrasp' and e.args.press_after_reverse
  and not e.args.press_from_peak and 35.<=e.args.reverse_close_press_at_deg<=65.
 )
 assert .16<=e.args.press_min_seconds<=.20
 assert .65<=e.args.regrasp_approach_min_seconds<=.80
 assert isinstance(e.args.release_small_retreat,bool)
 assert isinstance(e.args.refresh_regrasp_contact,bool)
 e.arms=[Arm(c,i)for i in range(2)];e.robots=[a.robot for a in e.arms];e.finger_geometry=FingerGeometry(e.arms[0]);e.configs=[dict(default_root_pos=c.r['arms'][s]['base_pos'],default_root_rot=c.r['arms'][s]['base_quat_wxyz'])for s in c.arm_sides]
 rows=[];e.step_count=0
 def sample():
  obj=e.native_objects['laptop'];p,q=obj.get_world_pose();qpos=np.asarray(obj.get_joint_positions()).ravel();r=dict(step=len(rows),time_s=(len(rows))*.004,angle_deg=-float(np.degrees(qpos[0])),position=np.asarray(p).tolist(),orientation_wxyz=np.asarray(q).tolist(),robots=[dict(positions=a.robot.get_joint_positions().tolist(),phase=a.phase)for a in e.arms]);rows.append(r)
 def step():
  c.physical_tick('|'.join(a.phase for a in e.arms));e.step_count+=1
 e.step=step;c.callbacks.append(sample);sample();c.tick('initial')
 try:
  expert(e)
  # Full2s of post-release stability, at unchanged250Hz physics.
  for _ in range(500):e.step()
 finally:
  c.callbacks.remove(sample)
  with (c.out/'physical_trace.jsonl').open('w')as f:
   for x in rows:f.write(json.dumps(x)+'\n')
  c.report['source_controller_result']=e.result;c.save()
  # Planner graphs live in the resident, but their diagnostics only need the
  # current episode. Drop old recorder/trace closures at the handoff.
  for native_planner in c.rm.planner.values():
   planner=native_planner.motion_planner
   current=getattr(planner,'_icl018_current_backend',None)
   if current is not None and current.c is c:
    planner._icl018_current_backend=None
 angles=np.array([x['angle_deg']for x in rows]);positions=np.array([x['position']for x in rows]);drift=np.linalg.norm(positions-positions[0],axis=1);home=max(float(np.max(np.abs(a.robot.get_joint_positions()[a.arm]-c.home[a.side])))for a in e.arms)
 checks=dict(initial_closed=abs(angles[0])<=2.,lid_opened=float(angles.max())>=92.,lid_closed_and_stayed_closed=float(np.abs(angles[-500:]).max())<=2.,base_stayed_in_place=float(drift.max())<=.03,arms_returned=home<.06,grippers_released=all(np.min(a.robot.get_joint_positions()[a.grip])>=.038 for a in e.arms))
 return dict(passed=all(checks.values()),checks=checks,initial_hinge_deg=float(angles[0]),peak_hinge_deg=float(angles.max()),final_hinge_deg=float(angles[-1]),maximum_settled_hinge_deg=float(np.abs(angles[-500:]).max()),maximum_base_drift_m=float(drift.max()),final_arm_error_rad=home)
