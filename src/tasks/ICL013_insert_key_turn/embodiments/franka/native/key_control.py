"""Measured Franka control and ordered padlock evidence; robot commands only."""
import json,math,time,os,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdPhysics,UsdGeom,Usd,Sdf
from icl061_control import ICL061MetaControl
from icl061_synchronization import capture_step
from task_packages.T13_insert_key_turn.tools.expert.mechanism import PadlockState,relative_key_measurement
from task_packages.T13_insert_key_turn.tools.expert.geometry import PADLOCK_HOLE_ROTATION,PADLOCK_HOLE_POSITION,padlock_insertion_goal
from task_bimanual import make_bimanual_state

def quat(rot):
 q=Rotation.from_matrix(rot).as_quat();return np.r_[q[3],q[:3]]
def matrix(q):return Rotation.from_quat(np.roll(np.asarray(q),-1)).as_matrix()
def topdown(jaw):
 y=np.asarray(jaw,dtype=float);y[2]=0;y/=np.linalg.norm(y);z=np.array([0.,0.,-1.]);return np.column_stack([np.cross(y,z),y,z])
class KeyControl:
 def __init__(self,g):
  self.__dict__.update({k:g[k] for k in ['TASK','RUNTIME','env','stage','rm','robots','home','targets','grips','rigid','common','r','bundle','cfg','layout','source_case','effective']})
  self.recipe=json.load(open(self.TASK/'configs/motion_recipe.json'))
  self.acceptance=json.load(open(self.TASK/'configs/acceptance_policy.json'));self.gates=self.acceptance['added_numeric_gates']
  self.step=0;self.frames=0;self.capture=False;self.report={};self.refs={};self.assignment=({'slot':'left','key':'right'} if self.pose('key')[0][0]>=self.pose('slot')[0][0] else {'slot':'right','key':'left'});self.workspace_sign=1 if self.assignment['key']=='right' else -1;self.state=PadlockState();self.bimanual=make_bimanual_state(self.acceptance);self.phase='idle';self.open_released=False
  self.core_drive=UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath('/World/T13Padlock/core_joint'),'angular');self.shackle_joint=UsdPhysics.PrismaticJoint(self.stage.GetPrimAtPath('/World/T13Padlock/shackle_joint'));self.shackle_drive=UsdPhysics.DriveAPI.Get(self.shackle_joint.GetPrim(),'linear')
  self.key_bbox=np.asarray(json.load(open(self.TASK/'assets/shared/Assets/Object/RoboDojo/Rigid/key/00000/metadata.json'))['geometry']['aligned_bbox']['vertices'])
  self.initial={label:self.pose(label)[0] for label in ['slot','key']}
  self.slot_vertices=np.array([[x,y,z] for x in [-.045,.045] for y in [-.031,.031] for z in [0.,.044]])
  self.initial_low={label:float((v@self.pose(label)[1].T+self.pose(label)[0])[:,2].min()) for label,v in [('key',self.key_bbox),('slot',self.slot_vertices)]}
  self.finger_corners={}
  cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
  for i,side in enumerate(['left','right']):
   key=self.rm.robot_key[i];base=str(key.root_physx_view.prim_paths[0])
   for link in ['panda_leftfinger','panda_rightfinger']:
    prim=None
    for candidate in [base+'/'+link,base.rsplit('/',1)[0]+'/'+link]:
     q=self.stage.GetPrimAtPath(candidate)
     if q:prim=q;break
    if prim is None:raise RuntimeError('Cannot locate measured Franka finger '+side+'/'+link)
    box=cache.ComputeUntransformedBound(prim);rng=box.GetRange();tf=box.GetMatrix();points=np.array([tf.Transform(__import__('pxr.Gf',fromlist=['']).Vec3d(x,y,z)) for x in [rng.GetMin()[0],rng.GetMax()[0]] for y in [rng.GetMin()[1],rng.GetMax()[1]] for z in [rng.GetMin()[2],rng.GetMax()[2]]]);self.finger_corners[(side,link)]=points
  self.contact_probe=g.get('contact_probe');self.performance={};self.physics_trace=None;self.original_sim_step=self.env.sim_step
  def physical_step(render=True):
   began=time.perf_counter();self.original_sim_step(render=render)
   self.add_time('physics_without_observer_s',time.perf_counter()-began)
   if self.capture or getattr(self,'probe_physics',False):
    began=time.perf_counter()
    try:self.observe_physics()
    finally:self.add_time('physics_observer_s',time.perf_counter()-began)
  self.env.sim_step=physical_step
  import planner_tolerance
  self.planner_tolerance=planner_tolerance.apply(self.rm,self.robots,radius_tolerance_m=0.)
 def add_time(self,name,elapsed):
  self.performance[name]=self.performance.get(name,0.)+elapsed
 def pose(self,label):
  p,q=self.rigid[label].get_world_pose();return np.asarray(p,dtype=float),matrix(q)
 def hand(self,s):
  p=np.asarray(self.rm.get_link_pose(self.robots[s],link_name=self.r['tcp_parent_link'],is_relative=False)[0]);return p[:3],matrix(p[3:])
 def relative(self,s,label):
  hp,hr=self.hand(s);p,r=self.pose(label);return hr.T@(p-hp),hr.T@r
 def robot_snapshots(self):
  snapshots={}
  for side,robot in self.robots.items():
   key=self.rm.robot_key[self.rm.robot_list.index(robot)]
   # Read exactly the same IsaacLab world-pose/joint tensors used by public getters.
   links=key.data.body_link_pose_w[0].detach().cpu().numpy().copy()
   joints=key.data.joint_pos[0].detach().cpu().numpy().copy()
   snapshots[side]=dict(links={name:links[i] for i,name in enumerate(key.body_names)},joints=joints[robot.arm_joint_indices],fingers=joints[robot.gripper_joint_indices])
  if not getattr(self,'snapshot_equivalence_checked',False):
   errors=[]
   for side,robot in self.robots.items():
    sample=snapshots[side]
    for name in [self.r['tcp_parent_link'],'panda_leftfinger','panda_rightfinger']:
     original=np.asarray(self.rm.get_link_pose(robot,link_name=name,is_relative=False)[0]);errors.append(float(np.max(np.abs(original-sample['links'][name]))))
    errors.append(float(np.max(np.abs(np.asarray(self.rm.get_joint(robot)[0])-sample['joints']))))
    errors.append(float(np.max(np.abs(np.asarray(self.rm.get_end_effector_real_val(robot)[0])-sample['fingers']))))
   maximum=max(errors)
   if maximum>1e-7:raise RuntimeError('Batched physics snapshot differs from public getters: '+str(maximum))
   self.snapshot_equivalence_checked=True;self.report['snapshot_getter_equivalence_max_abs_error']=maximum
  return snapshots
 def observe_physics(self):
  if self.contact_probe and self.step%self.recipe.get('contact_sample_stride',8)==0:self.contact_probe.sample()
  dt=.004;obs={};poses={label:self.pose(label) for label in ['key','slot','lock_core','shackle']};snapshots=self.robot_snapshots();hands={side:(sample['links'][self.r['tcp_parent_link']][:3],matrix(sample['links'][self.r['tcp_parent_link']][3:])) for side,sample in snapshots.items()}
  for label,s in self.assignment.items():
   registered=label in self.refs;p,r=poses[label];hp,hr=hands[s];rel=(hr.T@(p-hp),hr.T@r)
   if registered:
    old=self.refs[label];drift=float(np.linalg.norm(rel[0]-old[0]));angle=float(np.degrees(Rotation.from_matrix(rel[1]@old[1].T).magnitude()))
   else:drift=angle=1e6
   # Lift evidence is relative to the source supported object origin.
   finger=snapshots[s]['fingers'];closed=bool(np.max(finger)<.039)
   obs[label]=dict(arm=0 if s=='left' else 1,registered=registered,position_drift_m=drift,angle_drift_deg=angle,clearance_m=float(((self.key_bbox if label=='key' else self.slot_vertices)@r.T+p)[:,2].min()-self.initial_low[label]),gripper_closed=closed)
  kp,kr=poses['key'];finger_world=[]
  for link in ['panda_leftfinger','panda_rightfinger']:
   side=self.assignment['key'];fp=snapshots[side]['links'][link];finger_world.extend((self.finger_corners[(side,link)]@matrix(fp[3:]).T+fp[:3]).tolist())
  free_length=float(((np.asarray(finger_world)-kp)@kr)[:,2].min()-self.key_bbox[:,2].min())
  obs['key'].update(free_insertion_length_m=free_length,reserved_segment_clear=free_length>=.048)
  ready=self.bimanual.update(dt,obs,time_s=self.step*.004)
  bp,br=poses['slot'];kp,kr=poses['key'];_,cr=poses['lock_core'];sp,_=poses['shackle']
  m=relative_key_measurement(kp,quat(kr),bp,quat(br),key_tip_z=float(self.key_bbox[:,2].min()))
  core=PADLOCK_HOLE_ROTATION.T@br.T@cr@PADLOCK_HOLE_ROTATION;ca=math.atan2(core[1,0],core[0,0]);opening=float((br.T@(sp-bp))[1])
  if not ready or not self.bimanual.started:m['depth_m']=0.
  was_engaged=self.state.engaged
  self.state.update(dt=dt,**m,core_angle_rad=ca,shackle_open_m=opening)
  if was_engaged and not self.state.engaged:
   self.report.setdefault('engagement_losses',[]).append(dict(phase=self.phase,step=self.step,measurement=m,core_angle_rad=ca));raise RuntimeError('Measured insertion engagement lost: '+str(m))
  metrics=self.report.setdefault('phase_metrics',{}).setdefault(self.phase,dict(min_free_length_m=1.,max_grasp_position_drift_m=0.,max_grasp_angle_drift_deg=0.,max_radial_error_m=0.))
  metrics['min_free_length_m']=min(metrics['min_free_length_m'],free_length)
  if all(x['registered'] for x in obs.values()):
   metrics['max_grasp_position_drift_m']=max(metrics['max_grasp_position_drift_m'],max(x['position_drift_m'] for x in obs.values()));metrics['max_grasp_angle_drift_deg']=max(metrics['max_grasp_angle_drift_deg'],max(x['angle_drift_deg'] for x in obs.values()))
  metrics['max_radial_error_m']=max(metrics['max_radial_error_m'],m['radial_error_m'])
  self.core_drive.GetTargetPositionAttr().Set(min(90.,max(0.,math.degrees(self.state.turn_rad))) if self.state.engaged else 0.)
  if self.state.unlocked and not self.open_released:
   self.shackle_joint.GetUpperLimitAttr().Set(.024);self.shackle_drive.GetTargetPositionAttr().Set(.024);self.open_released=True
  if self.bimanual.violated:raise RuntimeError('Measured bimanual grasp violated during operation')
  if getattr(self,'probe_physics',False) and self.step%25==0:
   self.report.setdefault('qualification_samples',[]).append(dict(step=self.step,phase=self.phase,object_poses={x:[poses[x][0].tolist(),quat(poses[x][1]).tolist()] for x in poses},grasp_observations=obs,measurement=m))
  if self.physics_trace:
   self.physics_trace.write(json.dumps(dict(step=int(self.env.sim.sim.current_time_step_index)-self.origin,phase=self.phase,object_poses={x:[poses[x][0].tolist(),quat(poses[x][1]).tolist()] for x in ['key','slot','lock_core','shackle']},hand_poses={s:[hands[s][0].tolist(),quat(hands[s][1]).tolist()] for s in self.robots},joints={s:snapshots[s]['joints'].tolist() for s in self.robots},fingers={s:snapshots[s]['fingers'].tolist() for s in self.robots},finger_world_corners=finger_world,grasp_observations=obs,measurement=m,core_angle_rad=ca,shackle_open_m=opening))+'\n')
 def tick(self,phase,n=1):
  self.phase=phase
  for _ in range(n):
   if (self.capture or getattr(self,'probe_physics',False)) and self.frames>=2400:raise RuntimeError('80 second recording limit exceeded')
   if self.frames%30==0:
    print('ICL013_TICK',self.frames,phase,flush=True)
    (self.RUNTIME/'heartbeat.json').write_text(json.dumps(dict(pid=os.getpid(),time=time.time(),frame=self.frames,phase=phase,capture=self.capture,source=self.source_case)))
    for log in [self.RUNTIME/'kit.log',self.RUNTIME/'worker.log']:
     if log.exists():
      with log.open('rb') as f:f.seek(max(0,log.stat().st_size-16384));data=f.read()
      if any(x in data for x in [b'PhysX Internal CUDA error',b'Cuda context manager error',b'PhysX ABORT error']):raise RuntimeError('Poisoned PhysX CUDA context: halt and rebuild required')
    for path,minimum in [('/',4),('/root/autodl-tmp',3)]:
     st=os.statvfs(path)
     if st.f_bavail*st.f_frsize<minimum*2**30:raise RuntimeError('Resource floor reached: '+path)
   info={}
   for s,ro in self.robots.items():
    info[self.rm.process_name(ro.arm_name)]={'position':self.targets[s].tolist(),'velocity':[0.]*7}
    info[self.rm.process_name(ro.gripper_name)]={'position':[self.grips[s]]*2,'velocity':[0.,0.]}
   self.env.step([ICL061MetaControl(info)])
   step=capture_step(self.frames,.004,30)
   while self.step<step:self.env.sim_step(render=False);self.step+=1
   if getattr(self,'probe_physics',False) and not self.capture:self.env.sim.sim.forward()
   if self.capture:
    media_began=time.perf_counter()
    self.env.sim.sim.forward();self.modalities.set_context(frame=self.frames,phase=phase,step=self.step,timestamp=self.step*.004,absolute_step=int(self.env.sim.sim.current_time_step_index),targets={s:self.targets[s].tolist() for s in self.robots},gripper_targets={s:[self.grips[s]]*2 for s in self.robots})
    original=self.env.render
    def timed_render():
     began=time.perf_counter()
     try:return original()
     finally:self.add_time('render_s',time.perf_counter()-began)
    self.env.render=timed_render
    try:
     for i,rec in enumerate(self.rec.values()):
      if i:self.env.render=lambda:None
      began=time.perf_counter();rec.capture(force=True);self.add_time('camera_capture_'+str(i)+'_s',time.perf_counter()-began)
    finally:
     self.env.render=original
     self.add_time('all_media_s',time.perf_counter()-media_began)
   self.frames+=1
 def run_path(self,s,path,phase,duration=.2,speed=.8,settle_error=.012):
  if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
  q=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(path['position'])]);ts=np.r_[0,np.cumsum(np.max(np.abs(np.diff(q,axis=0)),axis=1)/speed)];dur=max(duration,float(ts[-1]));count=max(2,math.ceil(dur*30))
  self.report.setdefault('path_execution_metrics',[]).append(dict(phase=phase,arm=s,path_points=len(q),joint_path_length_rad=float(ts[-1]*speed),joint_endpoint_delta_rad=float(np.max(np.abs(q[-1]-q[0]))),requested_duration_s=duration,executed_frames=count,speed_rad_s=speed))
  for t in np.linspace(0,ts[-1],count):
   self.targets[s]=np.array([np.interp(t,ts,q[:,j]) for j in range(7)]);self.tick(phase)
  for _ in range(20):
   self.tick(phase+'_settle')
   if np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-q[-1]))<settle_error:break
  error=float(np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-q[-1])))
  if error>self.gates['free_space_joint_tracking_error_rad']:raise RuntimeError(f'Joint tracking error {phase}: {error}')
 def plan(self,s,p,rot,seed=None):
  planner=self.rm.planner[self.robots[s].robot_name];seed=self.rm.get_joint(self.robots[s])[0] if seed is None else seed
  began=time.perf_counter()
  try:return planner.plan_path(seed,np.r_[p,quat(rot)].tolist(),self.robots[s].entity_origin_pose)
  finally:self.add_time('planner_path_s',time.perf_counter()-began)
 def contact_plan(self,s,p,rot):
  # Small insertion/turn commands must remain on the measured joint branch.
  robot=self.robots[s];planner=self.rm.planner[robot.robot_name];seed=self.rm.get_joint(robot)[0].copy()
  def checked_joint(goal,method):
   began=time.perf_counter();path=planner.plan_joint(seed,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
   if path['status']!='Success':return None
   points=np.asarray(path['position']);excursion=float(np.max(np.abs(points-seed)))
   if excursion>.15:return None
   self.report.setdefault('contact_local_planning',[]).append(dict(phase=getattr(self,'planning_phase',self.phase),method=method,max_joint_excursion_rad=excursion))
   return path
  began=time.perf_counter();ik=planner.solve_ik_to_joint(seed,np.r_[p,quat(rot)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
  if ik['status']=='Success':
   delta=float(np.max(np.abs(np.asarray(ik['joint_value'])-seed)))
   if delta<=.12:
    path=checked_joint(np.asarray(ik['joint_value']),'seeded_native_ik')
    if path is not None:return path
   else:self.report.setdefault('rejected_contact_ik_jumps',[]).append(dict(phase=getattr(self,'planning_phase',self.phase),joint_jump_rad=delta))
  # The measured PhysX world Jacobian was independently calibrated previously.
  hp,hr=self.hand(s);error=np.r_[np.asarray(p)-hp,Rotation.from_matrix(rot@hr.T).as_rotvec()]
  if np.linalg.norm(error[:3])>.015 or np.linalg.norm(error[3:])>math.radians(5.):raise RuntimeError('Contact target outside bounded local servo neighbourhood')
  art=self.rm.robot_key[self.rm.robot_list.index(robot)];jac=art.root_physx_view.get_jacobians().detach().cpu().numpy();idx=art.body_names.index(self.r['tcp_parent_link'])-int(jac.shape[1]==len(art.body_names)-1);j=jac[0,idx][:,robot.arm_joint_indices]
  dq=j.T@np.linalg.solve(j@j.T+np.eye(6)*.02**2,error);dq*=min(1.,.06/max(float(np.max(np.abs(dq))),1e-9))
  for scale in [1.,.5,.25]:
   path=checked_joint(seed+dq*scale,'measured_jacobian_checked_joint')
   if path is not None:return path
  raise RuntimeError('No collision-checked local contact step; refusing global joint-branch jump')
 def local_plan(self,s,p,rot):
  planner=self.rm.planner[self.robots[s].robot_name];seed=self.rm.get_joint(self.robots[s])[0]
  side_policy=self.recipe.get('side_lock_grasp_policy',{}) if getattr(self,'side_grasp_active',False) else {}
  joint_step_limit=side_policy.get('grasp_native_joint_step_limit_rad',.30);path_limit=side_policy.get('grasp_native_path_excursion_limit_rad',.35)
  began=time.perf_counter();ik=planner.solve_ik_to_joint(seed,np.r_[p,quat(rot)].tolist(),self.robots[s].entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
  if ik['status']=='Success' and np.max(np.abs(ik['joint_value']-seed))<joint_step_limit:
   began=time.perf_counter();path=planner.plan_joint(seed,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
   if path['status']=='Success':
    grasp_local=getattr(self,'planning_phase','').startswith(('descend_','trial_lift_'))
    if not grasp_local or np.max(np.abs(np.asarray(path['position'])-seed))<=path_limit:return path
  if getattr(self,'planning_phase','').startswith(('descend_','trial_lift_')):
   robot=self.robots[s];hp,hr=self.hand(s);error=np.r_[np.asarray(p)-hp,Rotation.from_matrix(rot@hr.T).as_rotvec()]
   if np.linalg.norm(error[:3])<=.035 and np.linalg.norm(error[3:])<=math.radians(30. if side_policy else 5.):
    art=self.rm.robot_key[self.rm.robot_list.index(robot)];jac=art.root_physx_view.get_jacobians().detach().cpu().numpy();idx=art.body_names.index(self.r['tcp_parent_link'])-int(jac.shape[1]==len(art.body_names)-1);j=jac[0,idx][:,robot.arm_joint_indices]
    dq=j.T@np.linalg.solve(j@j.T+np.eye(6)*.02**2,error);dq*=min(1.,.08/max(float(np.max(np.abs(dq))),1e-9))
    for scale in [1.,.5,.25]:
     began=time.perf_counter();path=planner.plan_joint(seed,seed+dq*scale);self.add_time('planner_joint_s',time.perf_counter()-began)
     if path['status']=='Success' and np.max(np.abs(np.asarray(path['position'])-seed))<=.15:
      path['measured_local_grasp_fallback']=True;self.report.setdefault('grasp_jacobian_fallback',[]).append(dict(phase=self.planning_phase,initial_position_error_m=float(np.linalg.norm(error[:3])),max_joint_step_rad=float(np.max(np.abs(dq*scale)))));return path
   return dict(status='Failure',diagnostics=dict(reason='No bounded native IK or measured Jacobian grasp path; refusing global joint-branch jump'))
  return self.plan(s,p,rot)
 def refine_hand(self,s,goal,rotation,phase):
  robot=self.robots[s];art=self.rm.robot_key[self.rm.robot_list.index(robot)]
  best_joint=self.rm.get_joint(robot)[0].copy();bp,br=self.hand(s);best_error=float(np.linalg.norm(np.asarray(goal)-bp));best_angle=float(Rotation.from_matrix(rotation@br.T).magnitude())
  max_iterations=15 if phase.startswith(('descend_','trial_lift_')) else 5
  for iteration in range(max_iterations):
   trial_label=phase.removeprefix('trial_lift_') if phase.startswith('trial_lift_') else None
   trial_origin=getattr(self,'trial_lift_start_z',{}).get(trial_label)
   if trial_origin is not None:
    actual_lift=float(self.pose(trial_label)[0][2]-trial_origin)
    if actual_lift>=max(.008,self.gates.get('trial_lift_min_m',.005)):
     self.report.setdefault('measured_trial_refinement_exit',[]).append(dict(label=trial_label,actual_lift_m=actual_lift,reason='Real trial lift already achieved; full subsequent lift, double-finger contacts, reserved key segment and semantic validation still required'));break
   hp,hr=self.hand(s);error=np.r_[np.asarray(goal)-hp,Rotation.from_matrix(rotation@hr.T).as_rotvec()]
   if np.linalg.norm(error[:3])<.0008 and np.linalg.norm(error[3:])<math.radians(.7):break
   if np.linalg.norm(error[:3])>.025:
    self.report.setdefault('optional_refinement_unavailable',[]).append(dict(phase=phase,error_m=float(np.linalg.norm(error[:3])),reason='Outside local25mm range; physical grasp/lift still required'));break
   jac=art.root_physx_view.get_jacobians().detach().cpu().numpy();idx=art.body_names.index(self.r['tcp_parent_link'])-int(jac.shape[1]==len(art.body_names)-1);j=jac[0,idx][:,robot.arm_joint_indices]
   dq=j.T@np.linalg.solve(j@j.T+np.eye(6)*.02**2,error);dq*=min(1.,.06/max(np.max(np.abs(dq)),1e-9));seed=self.rm.get_joint(robot)[0]
   began=time.perf_counter();path=self.rm.planner[robot.robot_name].plan_joint(seed,seed+dq);self.add_time('planner_joint_s',time.perf_counter()-began)
   if path['status']!='Success':
    for scale in [.5,.25]:
     path=self.rm.planner[robot.robot_name].plan_joint(seed,seed+dq*scale)
     if path['status']=='Success':break
   if path['status']!='Success':
    self.report.setdefault('optional_refinement_unavailable',[]).append(dict(phase=phase,error_m=float(np.linalg.norm(error[:3])),reason=path.get('diagnostics')));break
   self.run_path(s,path,phase+'_measured_servo',duration=.10,speed=.4);self.tick(phase+'_servo_settle',3)
   ap,ar=self.hand(s);ae=float(np.linalg.norm(np.asarray(goal)-ap));aa=float(Rotation.from_matrix(rotation@ar.T).magnitude())
   if ae>max(best_error+.001,best_error*1.2) or ae+.05*aa>best_error+.05*best_angle+.001:
    reverse=self.rm.planner[robot.robot_name].plan_joint(self.rm.get_joint(robot)[0],best_joint)
    if reverse['status']=='Success':self.run_path(s,reverse,phase+'_refinement_restore',duration=.10,speed=.4)
    self.report.setdefault('non_improving_refinement_stopped',[]).append(dict(phase=phase,best_error_m=best_error,attempted_error_m=ae,restored=reverse['status']=='Success'));break
   best_error=ae;best_angle=aa;best_joint=self.rm.get_joint(robot)[0].copy()
  hp,hr=self.hand(s);self.report.setdefault('local_measured_servo',[]).append(dict(phase=phase,iterations=iteration+1,position_error_m=float(np.linalg.norm(np.asarray(goal)-hp)),angle_error_deg=float(np.degrees(Rotation.from_matrix(rotation@hr.T).magnitude()))))
 def move(self,s,p,rot,phase,tcp=True,duration=.3,planned_path=None):
  p=np.asarray(p);goal=p-rot@np.array([0,0,self.r['tcp_offset_m']]) if tcp else p
  if planned_path is None and phase in getattr(self,'side_key_branch_hints',{}):
   hint=np.asarray(self.side_key_branch_hints[phase]);planner=self.rm.planner[self.robots[s].robot_name];began=time.perf_counter();ik=planner.solve_ik_to_joint(hint,np.r_[goal,quat(rot)].tolist(),self.robots[s].entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
   if ik['status']!='Success' or np.max(np.abs(np.asarray(ik['joint_value'])-hint))>.35:raise RuntimeError('Measured side key free approach left qualified joint branch')
   began=time.perf_counter();planned_path=planner.plan_joint(self.rm.get_joint(self.robots[s])[0],ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
  began=time.monotonic();seed_before=self.rm.get_joint(self.robots[s])[0].copy();hand_before=self.hand(s)[0].copy();self.planning_phase=phase;path=(self.contact_plan(s,goal,rot) if phase.startswith(('key_insert','key_turn_clockwise')) else self.local_plan(s,goal,rot) if phase.startswith(('descend_','trial_lift_','place_','retreat_')) else self.plan(s,goal,rot)) if planned_path is None else planned_path
  if path['status']!='Success' and phase.startswith('trial_lift_'):
   previous=getattr(self,'last_descent',{}).get(s)
   if previous is not None and np.linalg.norm(previous['hand_before']-goal)<.015:
    self.report.setdefault('reversed_descent_trial_lifts',[]).append(dict(phase=phase,original_planner_diagnostics=path.get('diagnostics'),goal_difference_m=float(np.linalg.norm(previous['hand_before']-goal))))
    path=dict(status='Success',position=previous['positions'][::-1].copy())
  if path['status']=='Success' and phase.startswith('descend_'):
   if not hasattr(self,'last_descent'):self.last_descent={}
   self.last_descent[s]=dict(positions=np.vstack([seed_before,np.asarray(path['position'])]),hand_before=hand_before)
  if path['status']=='Success' and phase.startswith('place_'):
   if not hasattr(self,'placement_joint_starts'):self.placement_joint_starts={}
   self.placement_joint_starts.setdefault(s,[]).append(seed_before.copy())
  self.report.setdefault('plans',[]).append(dict(phase=phase,arm=s,status=path['status'],planning_s=time.monotonic()-began));self.run_path(s,path,phase,duration=duration,speed=self.recipe.get('free_motion_speed_rad_s',.8) if phase.startswith(('return_above_','retreat_','position_lock_for_insertion','park_key_clearance')) else self.recipe.get('clear_approach_lift_speed_rad_s',.8) if phase.startswith(('approach_','lift_')) else .8)
  hp,hr=self.hand(s)
  if phase.endswith('_final') or phase.startswith('trial_lift_') or path.get('measured_local_grasp_fallback'):
   self.refine_hand(s,goal,rot,phase);hp,hr=self.hand(s)
  if phase.startswith(('approach_','descend_')):
   for grasp_correction in range(2):
    delta=goal-hp
    if np.linalg.norm(delta)<.0025:break
    if np.linalg.norm(delta)>.02:break
    correction_goal=goal+delta
    try:correction_path=self.contact_plan(s,correction_goal,rot)
    except RuntimeError as correction_error:
     self.report.setdefault('bounded_grasp_correction_stopped',[]).append(dict(phase=phase,reason=str(correction_error),remaining_error_m=float(np.linalg.norm(delta))));break
    if correction_path['status']!='Success':break
    self.run_path(s,correction_path,phase+'_measured_correction',duration=.10)
    hp,hr=self.hand(s)
   self.report.setdefault('grasp_centering',[]).append(dict(phase=phase,error_m=float(np.linalg.norm(goal-hp))))
  error=float(np.linalg.norm(hp-goal));angle=float(np.degrees(Rotation.from_matrix(hr@rot.T).magnitude()))
  self.report.setdefault('tracking',[]).append(dict(phase=phase,position_error_m=error,angle_error_deg=angle))
  contact=phase.startswith(('key_insert','key_turn_clockwise','key_withdraw'))
  if error>(.015 if contact else self.gates['free_space_cartesian_tracking_error_m']) or angle>(5 if contact else self.gates['free_space_rotation_tracking_error_deg']):raise RuntimeError(f'Cartesian tracking {phase}: {error}m/{angle}deg')
 def object_goal(self,label,p,rot,phase,duration=.4):
  s=self.assignment[label];feedback=phase in ['key_align_far','key_align','key_insert','key_turn_clockwise','key_withdraw'];position_bias=getattr(self,'contact_position_bias',{}).get(label,np.zeros(3)).copy() if feedback else np.zeros(3)
  for correction in range(3 if feedback else 1):
   relp,relr=self.relative(s,label) if feedback or (self.bimanual.completed and phase.startswith(('return_above_','place_'))) else self.refs[label];handrot=rot@relr.T;handpos=np.asarray(p)-handrot@relp
   self.move(s,handpos+position_bias,handrot,phase,tcp=False,duration=duration if correction==0 else .12)
   ap,ar=self.pose(label);pe=float(np.linalg.norm(ap-p));ae=float(np.degrees(Rotation.from_matrix(ar@rot.T).magnitude()))
   # Translation feedback must not integrate an angular-only residual.
   # The source still independently requires <=7deg axis error and real unlock.
   if pe<.0012 and ae<2.:break
   if feedback and pe>=.0012:
    proposed_bias=position_bias+np.asarray(p)-ap
    magnitude=float(np.linalg.norm(proposed_bias))
    if magnitude>.015:
     proposed_bias*=.015/magnitude
     self.report.setdefault('position_feedback_saturation',[]).append(dict(phase=phase,position_error_m=pe,angle_error_deg=ae,unbounded_bias_m=magnitude))
    position_bias=proposed_bias
  if feedback:
   if not hasattr(self,'contact_position_bias'):self.contact_position_bias={}
   self.contact_position_bias[label]=position_bias.copy()
   self.report.setdefault('precision_tracking',[]).append(dict(phase=phase,position_error_m=pe,angle_error_deg=ae,carried_position_bias_m=position_bias.tolist()))
 def begin_recording(self,out):
  from icl061_modalities import ICL061Modalities,VIDEO_FILES
  from shared_runtime.tiled_video_capture import RGBVideoRecorder
  from franka_config import save_task_bundle
  from omegaconf import OmegaConf
  class Recorder(RGBVideoRecorder):
   def warmup(self,**kw):
    self.discard=True
    try:super().warmup(**kw)
    finally:self.discard=False
    assert self._writer is None and self._frame_count==1
   def _append_primary_frame(self,frame):
    if not getattr(self,'discard',False):super()._append_primary_frame(frame)
  self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False);save_task_bundle(self.out,self.bundle)
  (self.out/'motion_recipe_used.json').write_text(json.dumps(self.recipe,indent=2))
  (self.out/'acceptance_policy_used.json').write_text(json.dumps(self.acceptance,indent=2))
  motion_sources=self.out/'executed_motion_source';motion_sources.mkdir()
  for module_name in ['key_control','side_presentation']:
   actual=getattr(self,'runtime_source_identity',{}).get(module_name)
   if actual is None:raise RuntimeError('Missing exact loaded motion source identity: '+module_name)
   source_bytes=Path(actual['source_path']).read_bytes()
   if hashlib.sha256(source_bytes).hexdigest()!=actual['source_sha256']:raise RuntimeError('Motion source changed since exact load: '+module_name)
   (motion_sources/(module_name+'.py')).write_bytes(source_bytes)
  (self.out/'source_contact_readback.json').write_bytes((self.RUNTIME/'source_contact_readback.json').read_bytes())
  (self.out/'source_table_readback.json').write_bytes((self.RUNTIME/'source_table_readback.json').read_bytes())
  if self.source_case.startswith('hard/'):(self.out/'hard_source_readback.json').write_bytes((self.RUNTIME/'hard_source_readback.json').read_bytes())
  for name,data in [('layout.json',self.layout),('effective_scene.json',self.effective),('collection_policy.json',json.load(open(self.TASK/'configs/collection_policy.json')))]: (self.out/name).write_text(json.dumps(data,indent=2))
  (self.out/'native_config_used.yml').write_text(OmegaConf.to_yaml(self.cfg));(self.out/'source_code_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.TASK/'code').glob('*.py')},indent=2))
  self.report=dict(runtime_source_identity=getattr(self,'runtime_source_identity',{}),planner_tolerance=self.planner_tolerance,controller_target_insertion_depth_m=self.recipe['insertion_depth_m'],arm_assignment=self.assignment,operating_workspace_sign=self.workspace_sign,task=self.TASK.name,source_episode=self.source_case,episode_id=int(self.source_case.rsplit('episode',1)[1]),status='recording',accepted=False,robot_task_success=False,pid=os.getpid(),posthoc_speedup_used=False,duration_limit_s=80,source_runtime_sha256=self.effective['source_runtime_sha256'])
  import qualification_scope
  self.report['physical_motion_signature']=qualification_scope.signature(self.TASK,self.recipe,self.common['_sha256'],self.source_case,self.effective)
  self.report['motion_qualification_group']=qualification_scope.group(self.source_case,self.effective)
  self.modalities=ICL061Modalities(self.out,self.env,self.robots,self.rm,self.common,fps=30,chunk_frames=16);self.rec={}
  for name,file in VIDEO_FILES.items():
   rec=Recorder(self.env,self.out/file,camera_name=name,fps=30,every_steps=1,episode_writer=self.modalities);self.rec[name]=rec;rec.warmup(render_frames=10 if len(self.rec)==1 else 1)
  self.modalities.arm_after_warmup();self.physics_trace=(self.out/'task_trace.jsonl').open('x',buffering=131072);self.frames=self.step=0;self.origin=int(self.env.sim.sim.current_time_step_index);self.report['timeline_origin_sim_step']=self.origin;self.report['initial_object_low_z']=self.initial_low;self.performance={};self.capture=True;self.start=time.monotonic()
  import visual_integrity
  self.report['robot_visual_integrity']=visual_integrity.verify(self.env,self.stage,self.rec,self.out)
  import planner_replay
  self.report['qualified_planner_replay']=planner_replay.begin_replay(self)
 def finish_recording(self,error=None):
  import planner_replay
  if error:planner_replay.restore()
  else:
   try:self.report['qualified_planner_replay_result']=planner_replay.finish_replay()
   except Exception as replay_error:error=repr(replay_error)
  closing_began=time.perf_counter();self.capture=False;self.physics_trace.close();self.physics_trace=None
  for r in self.rec.values():r.close()
  self.modalities.close(expected_frames=self.frames)
  self.add_time('media_close_s',time.perf_counter()-closing_began);self.report['performance_seconds']=dict(self.performance)
  self.report.update(status='failed' if error else 'candidate',error=error,video_duration_s=self.frames/30,frames=self.frames,recording_wall_s=time.monotonic()-self.start,mechanism=self.state.report(),bimanual=self.bimanual.report(),robot_task_success=bool(not error and self.state.opened and self.bimanual.completed))
  if self.contact_probe:(self.out/'contacts.json').write_text(json.dumps(self.contact_probe.report(),indent=2))
  (self.out/'result.json').write_text(json.dumps(self.report,indent=2))
 def pickup(self,label):
  s=self.assignment[label];p,rot=self.pose(label)
  if label=='slot' and abs(rot[2,2])<.95:return self.pickup_side_lock()
  if label=='slot':
   grasp_policy=self.recipe.get('slot_grasp_by_source',{}).get(self.source_case,{})
   offset=np.asarray(grasp_policy.get('offset_local_m',self.recipe['slot_grip_offset_local_m']),dtype=float).copy();up_sign=1. if rot[2,2]>=0 else -1.
   if up_sign<0:offset[2]=.044-offset[2]
   tool=topdown(rot[:,1]);self.report['source_pose_lock_grasp']=dict(source_up_axis_world=rot[:,2].tolist(),offset_local_m=offset.tolist(),world_up_sign=up_sign)
  else:offset=np.asarray(self.recipe.get('key_grip_offset_by_source',{}).get(self.source_case,self.recipe['key_grip_offset_local_m']));tool=topdown(rot[:,1])
  grasp=p+rot@offset;self.grips[s]=.04
  candidates=[];feasible=[];start_joint=self.rm.get_joint(self.robots[s])[0]
  for branch in [1.,-1.]:
   trial_tool=topdown(rot[:,1]*branch)
   if label=='slot':trial_tool=Rotation.from_rotvec(-up_sign*math.radians(grasp_policy.get('wrist_back_tilt_deg',self.recipe.get('upright_lock_wrist_back_tilt_deg',self.recipe.get('lock_wrist_back_tilt_deg',0.)) if rot[2,2]>.95 else self.recipe.get('lock_wrist_back_tilt_deg',0.)))*rot[:,0]).as_matrix()@trial_tool
   goal=grasp+[0,0,.09]-trial_tool@np.array([0,0,self.r['tcp_offset_m']]);hint=self.recipe.get('grasp_joint_seed_by_source',{}).get(self.source_case,{}).get(label,{}).get(str(branch))
   if hint is None:trial_path=self.plan(s,goal,trial_tool)
   else:
    planner=self.rm.planner[self.robots[s].robot_name];began=time.perf_counter();ik=planner.solve_ik_to_joint(np.asarray(hint),np.r_[goal,quat(trial_tool)].tolist(),self.robots[s].entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began);trial_path=dict(status='Failure')
    if ik['status']=='Success' and np.max(np.abs(np.asarray(ik['joint_value'])-hint))<=.35:
     began=time.perf_counter();trial_path=planner.plan_joint(start_joint,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
   cost=None
   if trial_path['status']=='Success':
    points=np.vstack([start_joint,np.asarray(trial_path['position'])]);cost=float(np.max(np.abs(np.diff(points,axis=0)),axis=1).sum());feasible.append((cost,trial_tool,trial_path,branch))
   candidates.append(dict(branch=branch,status=trial_path['status'],joint_path_length_rad=cost))
  required_branch=self.recipe.get('grasp_branch_by_source',{}).get(self.source_case,{}).get(label)
  if required_branch is not None:feasible=[item for item in feasible if item[3]==required_branch]
  if not feasible:raise RuntimeError('No feasible grasp approach '+label+': '+str(candidates))
  cost,tool,planned,selected_branch=min(feasible,key=lambda item:item[0]);self.report.setdefault('selected_grasp_branches',{})[label]=selected_branch
  self.report.setdefault('grasp_approach_branches',{})[label]=candidates
  self.move(s,grasp+[0,0,.09],tool,'approach_'+label,planned_path=planned)
  for t in np.linspace(.09,0,6)[1:]:self.move(s,grasp+[0,0,t],tool,'descend_'+label+('_final' if t==0 else ''),duration=.15)
  for v in np.linspace(.04,0,12):self.grips[s]=float(v);self.tick('close_'+label)
  self.tick('grasp_dwell_'+label,12);before=self.pose(label)[0].copy();self.trial_lift_start_z=getattr(self,'trial_lift_start_z',{});self.trial_lift_start_z[label]=float(before[2]);self.move(s,grasp+[0,0,self.recipe.get('trial_lift_command_m',.025)],tool,'trial_lift_'+label,duration=.6)
  lift=float(self.pose(label)[0][2]-before[2]);self.report.setdefault('trial_lifts',{})[label]=lift
  if lift<self.gates.get('trial_lift_min_m',.005):raise RuntimeError('Measured trial lift failed '+label+': '+str(lift))
  self.refs[label]=self.relative(s,label);self.move(s,grasp+[0,0,.19],tool,'lift_'+label,duration=1.)
  self.tick('hold_'+label,8)
  self.report.setdefault('grasp_references',{})[label]=dict(side=s,position=self.refs[label][0].tolist(),rotation=self.refs[label][1].tolist(),step=self.step)
 def pickup_side_lock(self):
  # The native source side-resting core can rotate on the table before grasp.
  # Use fresh object-frame targets, as native X5 attained_grasp_targets does.
  policy=self.recipe['side_lock_grasp_policy'];s=self.assignment['slot'];robot=self.robots[s];planner=self.rm.planner[robot.robot_name]
  p,body_rotation=self.pose('slot');offset=np.asarray(policy['offset_local_m']);slope=math.radians(policy['slope_deg']);grasp=p+body_rotation@offset
  seed=self.rm.get_joint(robot)[0].copy();art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
  rows=[];feasible=[]
  for branch in [1.,-1.]:
   tool=np.column_stack([np.cross(body_rotation[:,2]*branch,-body_rotation[:,0]),body_rotation[:,2]*branch,-body_rotation[:,0]]);tool=Rotation.from_rotvec(slope*body_rotation[:,2]).as_matrix()@tool
   predicted=seed.copy();steps=[];cost=0.;margin=10.;approach_joint=None
   for distance in [.09,.072,.054,.036,.018,0.,.025,.19]:
    target=grasp+(np.array([0,0,distance]) if distance in [.025,.19] else -tool[:,2]*distance)-tool@np.array([0,0,self.r['tcp_offset_m']])
    if distance in [.09,.19]:
     hint=self.recipe.get('grasp_joint_seed_by_source',{}).get(self.source_case,{}).get('slot',{}).get(str(branch)) if distance==.09 else None
     if hint is None:path=self.plan(s,target,tool,seed=predicted)
     else:
      began=time.perf_counter();ik=planner.solve_ik_to_joint(np.asarray(hint),np.r_[target,quat(tool)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began);path=dict(status='Failure')
      if ik['status']=='Success':
       began=time.perf_counter();path=planner.plan_joint(predicted,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
    else:
     began=time.perf_counter();ik=planner.solve_ik_to_joint(predicted,np.r_[target,quat(tool)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began);path=dict(status='Failure')
     if ik['status']=='Success' and np.max(np.abs(np.asarray(ik['joint_value'])-predicted))<policy['grasp_native_joint_step_limit_rad']:
      began=time.perf_counter();path=planner.plan_joint(predicted,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
      if path['status']=='Success' and np.max(np.abs(np.asarray(path['position'])-predicted))>policy['grasp_native_path_excursion_limit_rad']:path=dict(status='Failure')
    item=dict(distance_m=distance,status=path['status']);steps.append(item)
    if path['status']!='Success':break
    points=np.vstack([predicted,np.asarray(path['position'])]);current_margin=float(np.min(np.minimum(points-limits[:,0],limits[:,1]-points)));margin=min(margin,current_margin);item['joint_limit_margin_rad']=current_margin
    if current_margin<policy['minimum_joint_limit_margin_rad']:item.update(status='Failure',reason='Insufficient margin for measured joint tracking error');break
    cost+=float(np.max(np.abs(np.diff(points,axis=0)),axis=1).sum());predicted=points[-1].copy()
    if distance==.09:approach_joint=predicted.copy()
   row=dict(branch=branch,steps=steps,cost_rad=cost,minimum_joint_limit_margin_rad=margin);rows.append(row)
   if len(steps)==8 and all(x['status']=='Success' for x in steps):feasible.append((margin,-cost,tool,approach_joint,branch))
  self.report['side_grasp_readiness']=dict(source_position=p.tolist(),source_rotation=body_rotation.tolist(),candidates=rows)
  if not feasible:raise RuntimeError('No complete bounded side-lock grasp chain at measured current source pose')
  _,_,tool,approach_joint,branch=max(feasible,key=lambda item:(item[0],item[1]));relative_tool=body_rotation.T@tool
  self.report.setdefault('selected_grasp_branches',{})['slot']=branch;self.report['source_pose_lock_grasp']=dict(source_up_axis_world=body_rotation[:,2].tolist(),offset_local_m=offset.tolist(),world_up_sign=1.,policy='Source side pose retained; approach/pinch axes are body-local; measured target refreshed before every stroke')
  self.grips[s]=.04;self.side_grasp_active=True
  try:
   began=time.perf_counter();approach_path=planner.plan_joint(self.rm.get_joint(robot)[0],approach_joint);self.add_time('planner_joint_s',time.perf_counter()-began)
   self.move(s,grasp-tool[:,2]*.09,tool,'approach_slot',planned_path=approach_path)
   for distance in np.linspace(.09,0,6)[1:]:
    live_position,live_rotation=self.pose('slot');grasp=live_position+live_rotation@offset;tool=live_rotation@relative_tool
    self.report.setdefault('live_side_grasp_updates',[]).append(dict(distance_m=float(distance),object_position=live_position.tolist(),object_rotation=live_rotation.tolist()))
    self.move(s,grasp-tool[:,2]*distance,tool,'descend_slot'+('_final' if distance==0 else ''),duration=.15)
   for value in np.linspace(.04,0,12):self.grips[s]=float(value);self.tick('close_slot')
   self.tick('grasp_dwell_slot',12);before=self.pose('slot')[0].copy();self.trial_lift_start_z=getattr(self,'trial_lift_start_z',{});self.trial_lift_start_z['slot']=float(before[2]);closed_hand,closed_rotation=self.hand(s)
   self.move(s,closed_hand+[0,0,self.recipe.get('trial_lift_command_m',.025)],closed_rotation,'trial_lift_slot',tcp=False,duration=.6)
   lift=float(self.pose('slot')[0][2]-before[2]);self.report.setdefault('trial_lifts',{})['slot']=lift
   if lift<self.gates.get('trial_lift_min_m',.005):raise RuntimeError('Measured trial lift failed side slot: '+str(lift))
   self.refs['slot']=self.relative(s,'slot');self.move(s,closed_hand+[0,0,.19],closed_rotation,'lift_slot',tcp=False,duration=1.);self.tick('hold_slot',8)
   self.report.setdefault('grasp_references',{})['slot']=dict(side=s,position=self.refs['slot'][0].tolist(),rotation=self.refs['slot'][1].tolist(),step=self.step)
  finally:self.side_grasp_active=False
 def prepare_operation_grasps(self):
  # Establish the invariant after transport settling, before any insertion/turn.
  before={label:self.relative(side,label) for label,side in self.assignment.items()}
  self.tick('settle_grasps_before_operation',6)
  settled={label:self.relative(side,label) for label,side in self.assignment.items()};proof={}
  settle_windows=[]
  for additional_window in range(6):
   window={label:dict(position_m=float(np.linalg.norm(settled[label][0]-before[label][0])),angle_deg=float(np.degrees(Rotation.from_matrix(settled[label][1]@before[label][1].T).magnitude()))) for label in self.assignment}
   settle_windows.append(window)
   if all(v['position_m']<=.005 and v['angle_deg']<=5. for v in window.values()):break
   if additional_window==5:break
   before=settled;self.tick('settle_grasps_before_operation',6)
   settled={label:self.relative(side,label) for label,side in self.assignment.items()}
  if len(settle_windows)>1:self.report['additional_preoperation_settle_windows']=settle_windows
  for label,side in self.assignment.items():
   rel=settled[label];old=self.refs[label];drift=float(np.linalg.norm(rel[0]-old[0]));angle=float(np.degrees(Rotation.from_matrix(rel[1]@old[1].T).magnitude()));variation=float(np.linalg.norm(rel[0]-before[label][0]));angular_variation=float(np.degrees(Rotation.from_matrix(rel[1]@before[label][1].T).magnitude()))
   if drift>.020 or angle>30.:self.report.setdefault('transport_settling_warnings',[]).append(dict(label=label,position_m=drift,angle_deg=angle,policy='Warning only before insertion; fresh double-finger contacts, closed grip, elevation, steady pose and key free segment remain required'))
   if variation>.005 or angular_variation>5.:raise RuntimeError('Object still moving in gripper before insertion '+label)
   if self.contact_probe is None:raise RuntimeError('Pre-insertion measured finger contacts unavailable')
   filter_index=self.contact_probe.filters.index(str(self.rigid[label].prim_path));forces={}
   for body,view in self.contact_probe.tensor_views:
    if self.contact_probe.sides[body]==side and body.rsplit('/',1)[-1] in ['panda_leftfinger','panda_rightfinger']:
     values=view.get_contact_force_matrix(dt=.004).detach().cpu().numpy().reshape(-1,3);forces[body.rsplit('/',1)[-1]]=float(np.linalg.norm(values[filter_index]))
   if len(forces)!=2 or min(forces.values())<.1:raise RuntimeError('Both fingers must physically hold '+label+': '+str(forces))
   obs=self.bimanual.current[label]
   if not obs['gripper_closed'] or obs['clearance_m']<.005 or not obs.get('reserved_segment_clear',True):raise RuntimeError('Pre-insertion physical hold geometry invalid '+label)
   proof[label]=dict(transport_drift_m=drift,transport_angle_deg=angle,settled_position_variation_m=variation,settled_angle_variation_deg=angular_variation,finger_contact_forces_N=forces)
  self.report['transport_grasp_settling']=proof;self.report['pickup_grasp_references']=json.loads(json.dumps(self.report['grasp_references']))
  for label,side in self.assignment.items():
   self.refs[label]=settled[label]
   self.report['grasp_references'][label]=dict(side=side,position=settled[label][0].tolist(),rotation=settled[label][1].tolist(),step=self.step,reference_policy='measured stable double-finger hold immediately before operation; immutable throughout insertion and turn')
 def lower_side_lock_to_support(self,direct=False):
  # After unlock/withdrawal, exact wrist orientation is not task-semantic.
  # Translate by measured world Jacobian, check every native joint path, and
  # stop from actual body-bottom support clearance rather than command height.
  s=self.assignment['slot'];robot=self.robots[s];planner=self.rm.planner[robot.robot_name];art=self.rm.robot_key[self.rm.robot_list.index(robot)]
  limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
  table=json.load(open(self.RUNTIME/'source_table_readback.json'));top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2)
  def gap():
   position,rotation=self.pose('slot');return float((self.slot_vertices@rotation.T+position)[:,2].min()-top)
  records=[];initial_gap=gap();initial_relative=self.relative(s,'slot')
  for iteration in range(60 if direct else 12):
   current_gap=gap()
   if current_gap<=(.020 if direct else .012):break
   seed=self.rm.get_joint(robot)[0].copy();before_hand,_=self.hand(s);jac=art.root_physx_view.get_jacobians().detach().cpu().numpy();index=art.body_names.index(self.r['tcp_parent_link'])-int(jac.shape[1]==len(art.body_names)-1);j=jac[0,index][:3,robot.arm_joint_indices]
   pinv=j.T@np.linalg.solve(j@j.T+np.eye(3)*.01**2,np.eye(3));error=np.array([0.,0.,-min(.012 if direct else .008,max(.001,current_gap-.008))]);gradient=1/np.maximum(seed-limits[:,0],.01)**2-1/np.maximum(limits[:,1]-seed,.01)**2;gradient/=max(float(np.max(np.abs(gradient))),1.)
   selected=None
   for bias in [0.,.02,.04]:
    dq=pinv@error+(np.eye(7)-pinv@j)@(gradient*bias);dq*=min(1.,(.07 if direct else .05)/max(float(np.max(np.abs(dq))),1e-9))
    for scale in [1.,.5,.25]:
     goal=seed+dq*scale
     if np.any(goal<limits[:,0]+.001) or np.any(goal>limits[:,1]-.001):continue
     if (j@(dq*scale))[2]>-.0005:continue
     began=time.perf_counter();path=planner.plan_joint(seed,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
     if path['status']=='Success' and np.max(np.abs(np.asarray(path['position'])-seed))<=.12:selected=(path,float(np.max(np.abs(dq*scale))));break
    if selected:break
   if selected is None:
    if current_gap<=.035:break
    raise RuntimeError('No bounded measured side-table descent above release height: '+str(current_gap))
   if not direct or iteration%4==0:self.placement_joint_starts.setdefault(s,[]).append(seed.copy())
   self.run_path(s,selected[0],'place_slot_measured_descent',duration=.10,speed=.5,settle_error=.025 if direct else .012)
   if direct:
    actual_relative=self.relative(s,'slot');drift=float(np.linalg.norm(actual_relative[0]-initial_relative[0]));angle=float(np.degrees(Rotation.from_matrix(actual_relative[1]@initial_relative[1].T).magnitude()))
    if drift>.008 or angle>20.:raise RuntimeError('Measured side descent lost physical hold: '+str(dict(drift_m=drift,angle_deg=angle)))
   after_hand,_=self.hand(s);new_gap=gap();records.append(dict(before_gap_m=current_gap,after_gap_m=new_gap,max_joint_step_rad=selected[1],actual_hand_delta_m=(after_hand-before_hand).tolist(),native_collision_checked=True))
   if new_gap>current_gap+.003:raise RuntimeError('Measured side placement raised object instead of lowering it')
  final_gap=gap();self.report.setdefault('measured_side_table_descent',[]).append(dict(initial_gap_m=initial_gap,final_gap_m=final_gap,steps=records,native_collision_checked=True))
  if not -.002<=final_gap<=.035:raise RuntimeError('Measured side placement did not reach close-table release height: '+str(final_gap))
 def retreat_after_release(self,s,label):
  # Return over the same measured joint branch used for the four placement strokes.
  # Every reverse stroke is freshly collision-checked; no new Cartesian IK branch.
  assert self.grips[s]>=.039
  start,rotation=self.hand(s);goals=self.placement_joint_starts.pop(s)
  assert 1<=len(goals)<=16
  for goal in reversed(goals):
   planner=self.rm.planner[self.robots[s].robot_name];seed=self.rm.get_joint(self.robots[s])[0]
   began=time.perf_counter();path=planner.plan_joint(seed,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
   self.run_path(s,path,'retreat_'+label,duration=.12,speed=self.recipe.get('empty_retreat_speed_rad_s',1.35))
  end,hr=self.hand(s);rise=float(end[2]-start[2])
  def measured_clearance():
   vertices=[]
   for link in ['panda_leftfinger','panda_rightfinger']:
    fp=np.asarray(self.rm.get_link_pose(self.robots[s],link_name=link,is_relative=False)[0]);vertices.extend((self.finger_corners[(s,link)]@matrix(fp[3:]).T+fp[:3]).tolist())
   op,orr=self.pose(label);box=self.key_bbox if label=='key' else self.slot_vertices
   return float(np.min(np.asarray(vertices)[:,2])-np.max((box@orr.T+op)[:,2]))
  clearance=measured_clearance()
  if rise<.065 and clearance<.020:
   self.move(s,end+[0,0,.03],hr,'retreat_clearance_'+label,tcp=False,duration=.18);end,_=self.hand(s);rise=float(end[2]-start[2]);clearance=measured_clearance()
  if rise<.065 and clearance<.020:raise RuntimeError('Measured empty-hand retreat clearance insufficient '+label+': '+str(dict(rise_m=rise,finger_above_object_m=clearance)))
  self.report.setdefault('measured_retreat_clearance',{})[label]=dict(rise_m=rise,finger_above_object_m=clearance)
  self.report.setdefault('reverse_placement_retreats',[]).append(dict(label=label,arm=s,segments=len(goals),rise_m=rise,collision_checked=True))
 def operation_lock_rotation(self):
  upside=self.report.get('source_pose_lock_grasp',{}).get('world_up_sign',1.)<0
  yaw_offset=self.recipe.get('operation_lock_yaw_by_source_deg',{}).get(self.source_case,0.)
  if upside:return Rotation.from_euler('z',-self.workspace_sign*90+yaw_offset,degrees=True).as_matrix()@Rotation.from_euler('x',180,degrees=True).as_matrix()
  return Rotation.from_euler('z',self.workspace_sign*90+yaw_offset,degrees=True).as_matrix()
 def run_task(self):
  self.tick('initial_stable',6)
  if abs(self.pose('slot')[1][2,2])<.95:
   self.report['pickup_order']='side_lock_first';self.pickup('slot');lp,lr=self.pose('slot');self.object_goal('slot',np.array([-self.workspace_sign*.28,-.20,max(1.10,float(lp[2]))]),lr,'park_lock_clearance',duration=1.);self.pickup('key');kp,kr=self.pose('key');self.object_goal('key',np.array([self.workspace_sign*.28,-.20,1.06]),kr,'park_key_clearance',duration=1.)
  else:
   self.report['pickup_order']='key_first';self.pickup('key');kp,kr=self.pose('key');self.object_goal('key',np.array([self.workspace_sign*.28,-.20,1.06]),kr,'park_key_clearance',duration=1.);self.pickup('slot')
  if 'side_grasp_readiness' in self.report:
   self.prepare_operation_grasps()
   import side_presentation
   side_presentation.present(self)
  else:self.object_goal('slot',np.array([-self.workspace_sign*.10,.05,1.02]),self.operation_lock_rotation(),'position_lock_for_insertion',duration=1.5)
  self.prepare_operation_grasps();self.tick('both_held',8);self.bimanual.begin_operation(self.step*.004)
  bp,br=self.pose('slot');far_p,far_r=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=self.recipe['far_alignment_depth_m'])
  self.object_goal('key',far_p,far_r,'key_align_far',duration=1.2)
  bp,br=self.pose('slot');base_key_p,base_key_r=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=-.025)
  self.object_goal('key',base_key_p,base_key_r,'key_align',duration=1.)
  for depth in np.linspace(-.025,self.recipe['insertion_depth_m'],30)[1:]:
   bp,br=self.pose('slot');p,rot=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=float(depth));self.object_goal('key',p,rot,'key_insert',duration=.12)
  self.tick('insert_dwell',9)
  if not self.state.engaged:raise RuntimeError('Measured insertion did not engage: '+str(self.state.report()))
  for angle in np.arange(2.5,85.1,2.5):
   bp,br=self.pose('slot');p,rot=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=self.recipe['insertion_depth_m']);rot=rot@Rotation.from_euler('z',-angle,degrees=True).as_matrix();self.object_goal('key',p,rot,'key_turn_clockwise',duration=.14)
   if self.state.opened:break
  self.tick('wait_shackle',12)
  if not self.state.opened:raise RuntimeError('Measured shackle failed to open')
  self.bimanual.end_operation(self.step*.004)
  bp,br=self.pose('slot');p,rot=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=-.04);rot=rot@Rotation.from_euler('z',-math.degrees(self.state.turn_rad),degrees=True).as_matrix();self.object_goal('key',p,rot,'key_withdraw',duration=1.)
  import planner_tolerance
  self.report['planner_return_tolerance']=planner_tolerance.apply(self.rm,self.robots)
  # Reorient to stable source-supported placements and release under gravity.
  for label in ['key','slot']:
   original=self.effective['effective_layout'];o=original['Rigid']['key'][0] if label=='key' else original['Geometry']['key_slot'][0];p=np.asarray(o['default_pos'],float);rot=matrix(o['default_ori'])
   if label=='key':rot=rot@Rotation.from_euler('z',self.recipe.get('key_return_yaw_by_source_deg',{}).get(self.source_case,0.),degrees=True).as_matrix()
   side_release=label=='slot' and 'side_grasp_readiness' in self.report
   if side_release:
    # Final orientation/XY are semantic-free: retain attained tilt and lower
    # vertically on the source table, avoiding a held-object sweep through it.
    actual_position,actual_rotation=self.pose('slot');table=json.load(open(self.RUNTIME/'source_table_readback.json'));center=np.array(table['actual_center_m']);size=np.array(table['actual_size_m']);world=self.slot_vertices@actual_rotation.T+actual_position
    if np.any(world[:,:2].min(axis=0)<center[:2]-size[:2]/2+.01) or np.any(world[:,:2].max(axis=0)>center[:2]+size[:2]/2-.01):raise RuntimeError('Attained side lock vertical projection outside source table')
    self.report['side_stable_release_policy']=dict(basis='Retain attained post-unlock orientation/XY; bounded measured vertical descent; actual gravity release, final support/stability required; source initial scene unchanged')
    self.report.setdefault('release_targets',{})[label]=dict(position=actual_position.tolist(),quaternion_wxyz=quat(actual_rotation).tolist(),semantics='Measured vertical projection on original source tabletop')
    self.lower_side_lock_to_support(direct=True);s=self.assignment[label];self.grips[s]=.04;self.tick('release_'+label,15);self.retreat_after_release(s,label)
    path=self.rm.planner[self.robots[s].robot_name].plan_joint(self.rm.get_joint(self.robots[s])[0],self.home[s]);self.run_path(s,path,'home_'+label,speed=self.recipe.get('empty_home_speed_rad_s',1.));continue
   if side_release:
    actual_position,actual_rotation=self.pose('slot');yaw=math.atan2(actual_rotation[1,0],actual_rotation[0,0]);rot=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('x',40.,degrees=True).as_matrix()
    table=json.load(open(self.RUNTIME/'source_table_readback.json'));top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2);p[2]=top-float((self.slot_vertices@rot.T)[:,2].min())
    self.report['side_stable_release_policy']=dict(tilt_from_broad_face_deg=40.,basis='Actual gravity placement toward broad stable face; source initial side pose/desktop unchanged; final support/stability independently required')
   if label=='slot' and self.recipe.get('slot_return_policy')=='operation_projection_on_source_table':p[:2]=[-self.workspace_sign*.10,.05]
   if label=='key' and self.recipe.get('key_return_policy')=='operation_projection_on_source_table':
    table=json.load(open(self.RUNTIME/'source_table_readback.json'));table_top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2)
    p=np.array([self.workspace_sign*.14,-.06,table_top-float((self.key_bbox@rot.T)[:,2].min())])
   self.report.setdefault('release_targets',{})[label]=dict(position=p.tolist(),quaternion_wxyz=quat(rot).tolist(),semantics='stable source-table placement; broad stable face release for side sources' if side_release else 'stable source-table placement; original source support orientation')
   self.object_goal(label,p+[0,0,.10],rot,'return_above_'+label,duration=1.)
   for height in [.075,.05,.025,.005]:
    if label=='slot' and height<=.025 and self.placement_joint_starts.get(self.assignment[label]):
     actual,actual_rot=self.pose(label);table=json.load(open(self.RUNTIME/'source_table_readback.json'));top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2);gap=float((self.slot_vertices@actual_rot.T+actual)[:,2].min()-top)
     if -.002<=gap<=.012:
      self.report.setdefault('low_table_release_fallback',[]).append(dict(label=label,measured_bottom_gap_m=gap,reason='Already at measured table support; no further downward command required'))
      break
    try:self.object_goal(label,p+[0,0,height],rot,'place_'+label,duration=.18)
    except RuntimeError as exc:
     if ('Planning failed place_'+label) not in str(exc):raise
     if len(self.placement_joint_starts.get(self.assignment[label],[]))<1:raise
     actual,actual_rot=self.pose(label);vertices=self.key_bbox if label=='key' else self.slot_vertices
     table=json.load(open(self.RUNTIME/'source_table_readback.json'));top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2)
     gap=float((vertices@actual_rot.T+actual)[:,2].min()-top)
     if side_release and gap>.035:
      self.lower_side_lock_to_support();actual,actual_rot=self.pose(label);gap=float((vertices@actual_rot.T+actual)[:,2].min()-top)
     if not -.002<=gap<=.035:raise
     self.report.setdefault('low_table_release_fallback',[]).append(dict(label=label,measured_bottom_gap_m=gap,reason=str(exc),semantics='Actual gravity release close to source tabletop; independent support/stability and open grippers/home still required'))
     break
   s=self.assignment[label];self.grips[s]=.04;self.tick('release_'+label,15);self.retreat_after_release(s,label)
   path=self.rm.planner[self.robots[s].robot_name].plan_joint(self.rm.get_joint(self.robots[s])[0],self.home[s]);self.run_path(s,path,'home_'+label,speed=self.recipe.get('empty_home_speed_rad_s',1.))
  self.tick('final_stable',60)
  errors={s:float(np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-self.home[s]))) for s in self.robots};self.report['home_errors_rad']=errors
  if max(errors.values())>self.gates['home_joint_error_rad']:raise RuntimeError('Final home mismatch')
