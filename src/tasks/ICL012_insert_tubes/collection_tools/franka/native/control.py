"""Measured-state Franka motor controls for three physical tube insertions."""
import json,time,hashlib,os,copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from icl061_control import ICL061MetaControl
from icl061_synchronization import capture_step
class Control:
 def __init__(self,g):
  for k in ('env','rm','robots','home','targets','grips','rigid','geometry','common','r','stage','layout','cfg','effective','TASK','RUNTIME','bundle','slot_metadata','rack_repair'):setattr(self,k,g[k])
  self.capture=False;self.frames=0;self.step=0;self.rec={};self.report={};self.history=[]
  p,q=self.geometry['slot'].get_world_pose();self.slotp=np.asarray(p);self.slotR=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
  self.holes=[self.slotp+self.slotR@np.asarray(self.slot_metadata['passive']['support'][f'test_tube_slot/{i}']['center'][0][:3]) for i in range(10)]
  self.offsets={p:p.stat().st_size for p in [self.RUNTIME/'worker.log',self.RUNTIME/'kit.log'] if p.exists()}
 def health(self):
  if getattr(self,'poisoned',None):raise RuntimeError(self.poisoned)
  for p,o in self.offsets.items():
   with p.open('rb') as f:f.seek(o);b=f.read();self.offsets[p]=f.tell()
   for word in [b'PhysX Internal CUDA error',b'Cuda context manager error',b'PhysX ABORT error']:
    if word in b:self.poisoned=word.decode();raise RuntimeError(self.poisoned)
 def pose(self,label):
  p,q=self.rigid[label].get_world_pose();return np.asarray(p),Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
 def hand(self,s):
  p=np.asarray(self.rm.get_real_endpose(self.robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat(p[[4,5,6,3]]).as_matrix()
 def state(self,label):
  p,R=self.pose(label);o=self.rigid[label]
  return dict(tip=p.tolist(),axis=R[:,1].tolist(),quaternion_wxyz=Rotation.from_matrix(R).as_quat()[[3,0,1,2]].tolist(),speed=float(np.linalg.norm(o.get_linear_velocity())),angular_speed=float(np.linalg.norm(o.get_angular_velocity())))
 def tick(self,phase,n=1):
  for _ in range(n):
   if self.frames%30==0:
    self.health()
    from guard import resources,atomic
    res=resources()
    if res['system']['free_bytes']<4*2**30 or res['data']['free_bytes']<5*2**30 or res['fs']['free_inodes']<5000:raise RuntimeError('Resource guard stop: '+str(res))
    atomic(self.RUNTIME/'heartbeat.json',dict(time=time.time(),phase=phase,frame=self.frames,capture=self.capture,pid=os.getpid()))
   if self.capture and self.frames>=1199:raise RuntimeError('Full physical recording must stay strictly below 40 seconds')
   info={}
   for s,ro in self.robots.items():
    info[self.rm.process_name(ro.arm_name)]={'position':self.targets[s].tolist(),'velocity':[0.]*7}
    info[self.rm.process_name(ro.gripper_name)]={'position':[self.grips[s]]*2,'velocity':[0.,0.]}
   self.env.step([ICL061MetaControl(info)])
   nextstep=capture_step(self.frames,self.env.dt,30)
   while self.step<nextstep:self.env.sim_step(render=False);self.step+=1
   if self.capture:
    self.env.sim.sim.forward()
    self.modalities.set_context(frame=self.frames,phase=phase,step=self.step,timestamp=self.step*.004,absolute_step=int(self.env.sim.sim.current_time_step_index),targets={s:self.targets[s].tolist() for s in self.robots},gripper_targets={s:[self.grips[s]]*2 for s in self.robots})
    render=self.env.render
    try:
     for i,rec in enumerate(self.rec.values()):
      if i:self.env.render=lambda:None
      rec.capture(force=True)
    finally:self.env.render=render
    measured_joints={s:self.rm.get_joint(ro)[0] for s,ro in self.robots.items()}
    row={'frame_idx':self.frames,'timestamp':self.step*.004,'phase':phase,'tubes':{k:self.state(k) for k in self.rigid},'home_error_rad':{s:float(np.max(np.abs(measured_joints[s]-self.home[s]))) for s in self.robots},'measured_arm_joints_rad':{s:q.tolist() for s,q in measured_joints.items()},'joint_targets_rad':{s:q.tolist() for s,q in self.targets.items()},'hand_position_m':{s:self.hand(s)[0].tolist() for s in self.robots},'gripper_target_m':dict(self.grips)}
    self.trace.write(json.dumps(row)+'\n');self.history.append(row)
   self.frames+=1
   if self.frames%30==0:print('TICK',self.frames,phase,{k:self.pose(k)[0].tolist() for k in self.rigid},flush=True)
 def native_self_valid(self,s,path):
  if path.get('status')!='Success':return False
  if path.get('_native_link25_checked_side')==s:return True
  if not hasattr(self,'native_self_clearance'):
   from self_clearance import NativeLink25SelfClearance
   self.native_self_clearance=NativeLink25SelfClearance(self)
  collision=self.native_self_clearance.collision(s,path['position'])
  if collision:
   self.report['native_link25_self_rejections']=self.report.get('native_link25_self_rejections',0)+1
   self.report['last_native_link25_self_rejection']=collision
   return False
  path['_native_link25_checked_side']=s
  return True
 def path(self,s,path,phase,speed=1.6,duration=.15):
  if path['status']!='Success':raise RuntimeError('Plan failed '+phase+str(path.get('diagnostics')))
  if not self.native_self_valid(s,path):raise RuntimeError('Native link2/link5 self collision path '+phase)
  pts=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(path['position'])]);length=np.max(np.abs(np.diff(pts,axis=0)),axis=1);times=np.r_[0,np.cumsum(length/speed)]
  n=max(2,int(np.ceil(max(times[-1],duration)*30)))
  for t in np.linspace(0,times[-1],n):
   self.targets[s]=np.array([np.interp(t,times,pts[:,j]) for j in range(7)]);self.tick(phase)
  for i in range(18):
   self.tick(phase+'_settle')
   # Intermediate convergence only. Cartesian motions retain their measured
   # precision checks; final home/stability acceptance is independent.
   if np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-pts[-1]))<.025:break
  err=float(np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-pts[-1])))
  self.report.setdefault('motions',[]).append(dict(phase=phase,arm=s,frames=n+i+1,error_rad=err,speed_rad_s=speed))
  if err>.035:raise RuntimeError('Joint tracking '+phase+': '+str(err))
 def plan(self,s,p,R):
  q=Rotation.from_matrix(R).as_quat();path=self.rm.planner[self.robots[s].robot_name].plan_path(self.rm.get_joint(self.robots[s])[0],list(p)+[q[3],*q[:3]],self.robots[s].entity_origin_pose)
  if path['status']=='Success' and not self.native_self_valid(s,path):return dict(status='NativeSelfCollision',diagnostics=self.report['last_native_link25_self_rejection'])
  return path
 def move(self,s,p,R,phase,tcp=True,duration=.15,speed=1.6):
  goal=np.asarray(p)-R@np.array([0,0,self.r['tcp_offset_m']]) if tcp else np.asarray(p)
  path=self.plan(s,goal,R);self.path(s,path,phase,duration=duration,speed=speed)
  err=float(np.linalg.norm(self.hand(s)[0]-goal))
  if err>.02:raise RuntimeError('Cartesian tracking '+phase+': '+str(err))
 def closest_ik(self,s,point,rot,measured,all_solutions=False):
  from env.planner_manager.curobo_planner import calculate_target_pose
  planner=self.rm.planner[self.robots[s].robot_name];q=Rotation.from_matrix(rot).as_quat()
  target=calculate_target_pose(self.robots[s].entity_origin_pose,planner.robot_origin_pose,list(point)+[q[3],*q[:3]])
  pp,qq=planner._trans_from_world_to_base(np.asarray(planner.robot_origin_pose,dtype=np.float32),np.asarray(target,dtype=np.float32));pp+=planner.frame_bias
  if not all_solutions:
   # Differential IK stays on the measured branch for short Cartesian segments.
   from curobo._src.robot.kinematics.kinematics import Kinematics
   if not hasattr(self,'local_fk'):self.local_fk={}
   if s not in self.local_fk:self.local_fk[s]=Kinematics(planner.ik_solver.kinematics.config,compute_jacobian=True)
   model=self.local_fk[s];limits=model.get_joint_limits().position.detach().cpu().numpy();joints=np.asarray(measured).copy();targetR=Rotation.from_quat(np.asarray(qq)[[1,2,3,0]]).as_matrix()
   for _ in range(30):
    fk=model.compute_kinematics(planner._build_joint_state(joints));position=fk.tool_poses.position.detach().cpu().numpy().reshape(-1,3)[0];quat=fk.tool_poses.quaternion.detach().cpu().numpy().reshape(-1,4)[0];rotation=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
    error=np.r_[pp-position,Rotation.from_matrix(targetR@rotation.T).as_rotvec()]
    if np.linalg.norm(error[:3])<.0003 and np.linalg.norm(error[3:])<.002:return joints
    jac=fk.tool_jacobians.detach().cpu().numpy().reshape(6,7);delta=jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*1e-5,error);delta*=min(1.,.08/max(np.max(np.abs(delta)),1e-9));joints=np.clip(joints+delta,limits[0]+1e-4,limits[1]-1e-4)
    if np.max(np.abs(joints-measured))>.28:break
  ik=planner.ik_solver.solve_pose(goal_tool_poses=planner._build_goal_pose(pp,qq),current_state=planner._build_joint_state(measured),return_seeds=32)
  values=ik.js_solution.position.detach().cpu().numpy().reshape(-1,len(ik.js_solution.joint_names));valid=ik.success.detach().cpu().numpy().reshape(-1)
  indices=[list(ik.js_solution.joint_names).index(name) for name in planner.active_joints_name];solutions=values[valid][:,indices]
  if all_solutions:return solutions
  if len(solutions)==0:return None
  return min(solutions,key=lambda v:np.linalg.norm(v-measured)).copy()
 def straight_plan(self,s,start,startR,goal,R,seed):
  n=max(3,int(np.ceil(np.linalg.norm(goal-start)/.008)));interpolation=Slerp([0,1],Rotation.from_matrix([startR,R]));points=[];previous=np.asarray(seed).copy()
  for u in np.linspace(0,1,n):
   joints=self.closest_ik(s,start+(goal-start)*u,interpolation(u).as_matrix(),previous)
   if joints is None or np.max(np.abs(joints-previous))>.3:
    self.report['last_straight_rejection']={'reason':'ik_no_solution' if joints is None else 'ik_branch_jump','arm':s,'fraction':float(u),'start_m':np.asarray(start).tolist(),'goal_m':np.asarray(goal).tolist(),'seed_rad':previous.tolist(),'joint_delta_rad':None if joints is None else float(np.max(np.abs(joints-previous)))}
    return None
   points.append(joints);previous=joints
  # Native link6 collision geometry is substantially larger than the
  # planner's sphere proxy. Reject table-intersecting Cartesian corridors.
  if not hasattr(self,'native_table_clearance'):
   from table_clearance import NativeLink6TableClearance
   self.native_table_clearance=NativeLink6TableClearance(self)
  clearance=self.native_table_clearance.minimum(s,points)
  if clearance<.001:
   self.report['last_straight_rejection']={'reason':'native_link6_table','arm':s,'clearance_m':float(clearance)}
   self.report['native_link6_table_rejections']=self.report.get('native_link6_table_rejections',0)+1
   self.report['minimum_rejected_link6_table_clearance_m']=min(self.report.get('minimum_rejected_link6_table_clearance_m',float('inf')),clearance)
   return None
  if self.grips[s]<.01 and hasattr(self,'pickup_rack_clearance'):
   collision=self.pickup_rack_clearance.collision(s,points)
   if collision:
    self.report['last_straight_rejection']={'reason':'held_gripper_rack','arm':s,'collision':collision}
    self.report['held_gripper_rack_rejections']=self.report.get('held_gripper_rack_rejections',0)+1
    self.report['last_held_gripper_rack_rejection']=collision
    return None
  path=dict(status='Success',position=np.asarray(points))
  if not self.native_self_valid(s,path):
   self.report['last_straight_rejection']={'reason':'native_link25_self','arm':s,'collision':self.report.get('last_native_link25_self_rejection')}
   return None
  return path
 def linear(self,s,p,R,phase,tcp=True,duration=.45,plan_override=None):
  goal=np.asarray(p)-R@np.array([0,0,self.r['tcp_offset_m']]) if tcp else np.asarray(p)
  start,startR=self.hand(s);seed=self.rm.get_joint(self.robots[s])[0]
  plan=plan_override if plan_override is not None else self.straight_plan(s,start,startR,goal,R,seed)
  if plan is None:raise RuntimeError('No continuous Cartesian path '+phase)
  self.path(s,plan,phase,speed=2.0,duration=duration)
  for _ in range(24):
   if np.linalg.norm(self.hand(s)[0]-goal)<.005 and np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-self.targets[s]))<.015:break
   self.tick(phase+'_precision_settle')
  error=float(np.linalg.norm(self.hand(s)[0]-goal));self.report.setdefault('linear_motions',[]).append(dict(phase=phase,error_m=error))
  if error>.008:raise RuntimeError('Local Cartesian tracking '+phase+': '+str(error))
 def object_move(self,s,label,tip,R,phase,duration=.2):
  op,oR=self.pose(label);hp,hR=self.hand(s);relp=hR.T@(op-hp);relR=hR.T@oR
  desiredR=R@relR.T;desiredp=np.asarray(tip)-desiredR@relp
  self.linear(s,desiredp,desiredR,phase,tcp=False,duration=duration)
  actual,actualR=self.pose(label);err=float(np.linalg.norm(actual-tip));tilt=float(Rotation.from_matrix(actualR@R.T).magnitude())
  self.report.setdefault('object_tracking',[]).append(dict(phase=phase,error_m=err,angle_rad=tilt))
  if err>.025 or tilt>.2:raise RuntimeError('Lost grasp or object tracking '+phase+': '+str((err,tilt)))
 def insert(self,s,label,hole,R):
  started=self.frames;start_z=float(self.pose(label)[0][2]);depth_history=[]
  dither=float(getattr(self,'repair_policy',{}).get('insertion_dither_m',{}).get(label,0.));assert 0<=dither<=.0025
  for index in range(90):
   tip,oR=self.pose(label);axis=oR[:,1];depth=hole[2]-tip[2];cross=tip[:2]+axis[:2]*depth/max(axis[2],1e-6)
   depth_history.append(float(depth))
   # Task depth is strictly >45 mm. Keep a 0.5 mm control margin; final
   # acceptance independently checks all 61 released stability frames.
   if depth>.0455 and np.linalg.norm(cross-hole[:2])<.010 and axis[2]>np.cos(np.radians(15)):
    self.targets[s]=self.rm.get_joint(self.robots[s])[0].copy();self.report.setdefault('contact_insertions',[]).append(dict(tube=label,depth_m=float(depth),frames=self.frames-started));return
   target=np.asarray(hole).copy();target[2]=max(start_z-.0035*(index+1),tip[2]-.015,hole[2]-.055)
   if dither and index>=30 and depth_history[-1]-depth_history[-11]<.0005:
    angle=2*np.pi*(index-30)/12;target[:2]+=dither*np.array([np.sin(angle),np.cos(angle)])
    self.report['insertion_dither_steps']=self.report.get('insertion_dither_steps',0)+1
   hp,hR=self.hand(s);relp=hR.T@(tip-hp);relR=hR.T@oR;delta=Rotation.from_matrix(R@oR.T).as_rotvec();nextR=Rotation.from_rotvec(delta*min(1.,.03/max(np.linalg.norm(delta),1e-9))).as_matrix()@oR
   handR=nextR@relR.T;handp=target-handR@relp;measured=self.rm.get_joint(self.robots[s])[0];joints=self.closest_ik(s,handp,handR,measured)
   if joints is None or np.max(np.abs(joints-measured))>.18:raise RuntimeError('Insertion servo IK '+label)
   if hasattr(self,'native_table_clearance') and self.native_table_clearance.minimum(s,[joints])<.001:raise RuntimeError('Insertion feedback target intersects native table '+label)
   if dither and hasattr(self,'pickup_rack_clearance') and self.pickup_rack_clearance.collision(s,[joints]):raise RuntimeError('Insertion feedback target intersects native rack '+label)
   self.targets[s]=joints;self.tick(label+'_insert_feedback')
  raise RuntimeError('Insertion servo did not reach native depth '+label)
 def home_plan(self,s,phase):
  planner=self.rm.planner[self.robots[s].robot_name];bounds=planner.ik_solver.kinematics.get_joint_limits().position.detach().cpu().numpy();measured=self.rm.get_joint(self.robots[s])[0]
  if np.min(np.minimum(measured-bounds[0],bounds[1]-measured))<.003:
   self.targets[s]=np.clip(measured,bounds[0]+.02,bounds[1]-.02)
   for _ in range(24):
    self.tick(phase+'_physical_limit_margin')
    if np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-self.targets[s]))<.003:break
   self.report.setdefault('physical_limit_margin_recoveries',[]).append(s)
  return planner.plan_joint(self.rm.get_joint(self.robots[s])[0],self.home[s])
 def return_home(self,s,phase):
  self.path(s,self.home_plan(s,phase),phase,duration=.3,speed=2.0)
 def parallel_paths(self,paths,phase):
  schedules={}
  for side,path in paths.items():
   if path['status']!='Success':raise RuntimeError('Parallel path planning '+phase)
   if not self.native_self_valid(side,path):raise RuntimeError('Native link2/link5 self collision parallel path '+phase)
   pts=np.vstack([self.rm.get_joint(self.robots[side])[0],path['position']]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(pts,axis=0)),axis=1)/2.)];schedules[side]=(pts,times)
  duration=max(v[1][-1] for v in schedules.values());n=max(2,int(np.ceil(duration*30)))
  for t in np.linspace(0,duration,n):
   for side,(pts,times) in schedules.items():self.targets[side]=np.array([np.interp(t,times,pts[:,j]) for j in range(7)])
   self.tick(phase)
  settle_errors=[]
  for index in range(30):
   self.tick(phase+'_settle');errors={side:float(np.max(np.abs(self.rm.get_joint(self.robots[side])[0]-pts[-1]))) for side,(pts,_) in schedules.items()};settle_errors.append(max(errors.values()))
   if max(errors.values())<.06:break
   # The measured source009 return was still converging at frame14. Allow
   # bounded additional real physics only while error keeps decreasing.
   if index>=13 and settle_errors[-1]>.09 and settle_errors[-1]>=.9*settle_errors[-5]:raise RuntimeError('Parallel tracking stalled '+str(errors))
  if max(errors.values())>.09:raise RuntimeError('Parallel joint tracking '+str(errors))
  self.report.setdefault('parallel_motions',[]).append(dict(phase=phase,frames=n+index+1,joint_errors=errors,arms=list(paths)))
 def reset(self,case='clean/episode_000'):
  if self.capture:raise RuntimeError('Cannot reset recording scene')
  from franka_config import load_task_bundle,apply_native_home
  effective=json.loads((self.TASK/'inputs/franka'/case/'effective_scene.json').read_text());bundle=load_task_bundle(config_path=self.TASK/'configs/franka.yml')
  assert bundle['common']['_sha256']==effective['hardware_authority']['config_sha256']
  from scene_adapter import apply_source_visuals
  apply_source_visuals(self,effective)
  self.effective=copy.deepcopy(effective);self.layout=copy.deepcopy(effective['runtime_layout']);self.source_case=case;self.bundle=bundle
  self.source_pose_adjustments=[]
  for obj in self.layout['Rigid']['test_tube']:
   delta=getattr(self,'repair_policy',{}).get('pose_translation_m',{}).get(obj['label'])
   if delta is None:continue
   delta=np.asarray(delta,dtype=float);assert delta.shape==(3,) and np.all(np.isfinite(delta)) and np.linalg.norm(delta)<=.035
   original=list(obj['default_pos']);obj['default_pos']=(np.asarray(original)+delta).tolist()
   self.source_pose_adjustments.append({'tube':obj['label'],'original_pos_m':original,'delta_m':delta.tolist(),'effective_pos_m':obj['default_pos'],'authorization':'流程_ICL012.txt: frequently failing experiments may micro-adjust object position or orientation without changing task semantics','before_recording':True})
  self.effective['runtime_layout']=copy.deepcopy(self.layout);self.effective['source_pose_adjustments']=self.source_pose_adjustments
  apply_native_home(self.env,self.common,['left','right'])
  import torch
  for s in self.robots:self.targets[s]=self.home[s].copy();self.grips[s]=.04
  for obj in self.layout['Rigid']['test_tube']:
   o=self.rigid[obj['label']];o.set_world_pose(torch.tensor(obj['default_pos']),torch.tensor(obj['default_ori']));o.set_linear_velocity(torch.zeros(3));o.set_angular_velocity(torch.zeros(3))
  # Slot remains the only static active fixture, relocated only before recording.
  obj=self.layout['Geometry']['test_tube_slot'][0];self.geometry['slot'].set_world_pose(np.asarray(obj['default_pos']),np.asarray(obj['default_ori']))
  p,q=self.geometry['slot'].get_world_pose();self.slotp=np.asarray(p);self.slotR=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix();self.holes=[self.slotp+self.slotR@np.asarray(self.slot_metadata['passive']['support'][f'test_tube_slot/{i}']['center'][0][:3]) for i in range(10)]
  self.frames=0;self.step=0;self.tick('initial_settle',20)
  extra_settle=int(getattr(self,'repair_policy',{}).get('settle_frames',0));assert 0<=extra_settle<=180
  if extra_settle:self.tick('source_passive_settle',extra_settle)
  self.pre_capture_settle_frames=20+extra_settle;self.frames=0;self.step=0
  self.env.sim.sim.forward();self.qualify_initial_state()
 def qualify_initial_state(self):
  table=self.layout['Table'];tableR=Rotation.from_quat(np.asarray(table['default_ori'])[[1,2,3,0]]).as_matrix();center=np.asarray(table['default_pos']);top=float(table['scale'][2])/2
  rows={};failed=[]
  for obj in self.layout['Rigid']['test_tube']:
   label=obj['label'];state=self.state(label);position=np.asarray(state['tip']);expected=np.asarray(obj['default_pos']);local=tableR.T@(position-center)
   row={'expected_pos_m':expected.tolist(),'state':state,'horizontal_error_m':float(np.linalg.norm((position-expected)[:2])),'height_error_m':float(abs(position[2]-expected[2])),'table_surface_clearance_m':float(local[2]-top)}
   row['passed']=bool(row['horizontal_error_m']<.04 and row['height_error_m']<.03 and local[2]>top-.005 and abs(np.asarray(state['axis'])@tableR[:,2])<.35 and state['speed']<.1 and state['angular_speed']<5.)
   rows[label]=row
   if not row['passed']:failed.append(label)
  self.initial_state_qualification={'source':self.source_case,'time':time.time(),'passed':not failed,'failed_tubes':failed,'tubes':rows,'pose_adjustments':self.source_pose_adjustments}
  from guard import atomic
  output=self.TASK/'reports/initial_state_qualification';output.mkdir(exist_ok=True);atomic(output/(self.source_case.replace('/','_')+'.json'),self.initial_state_qualification)
  if failed:raise RuntimeError('Source initial state not qualified: '+','.join(failed))
 def begin(self,name):
  from icl061_modalities import ICL061Modalities,VIDEO_FILES
  from shared_runtime.tiled_video_capture import RGBVideoRecorder
  from franka_config import save_task_bundle
  from omegaconf import OmegaConf
  import yaml
  class TimelineRecorder(RGBVideoRecorder):
   def warmup(self,**kwargs):
    self.discard=True
    try:
     import faulthandler
     faulthandler.dump_traceback_later(90,repeat=False)
     super().warmup(**kwargs)
    finally:
     faulthandler.cancel_dump_traceback_later();self.discard=False
    assert self._writer is None and self._frame_count==1
   def _append_primary_frame(self,frame):
    if not getattr(self,'discard',False):super()._append_primary_frame(frame)
  self.out=self.TASK/'attempts'/name;self.out.mkdir(exist_ok=False);save_task_bundle(self.out,self.bundle)
  for filename,value in [('layout.json',self.layout),('effective_scene.json',self.effective),('rack_repair.json',self.rack_repair)]: (self.out/filename).write_text(json.dumps(value,indent=2))
  (self.out/'native_config_used.yml').write_text(OmegaConf.to_yaml(self.cfg));(self.out/'source_scene_config.yml').write_text(yaml.safe_dump(self.effective['source_layout']));(self.out/'scene_config_used.yml').write_text(yaml.safe_dump(self.layout))
  (self.out/'source').mkdir()
  source_names=['initialize.py','control.py','strategy.py','resident.py','run_case.py','validate.py','finalize.py','guard.py','storage_accounting.py','scene_adapter.py','scene_validate.py','table_clearance.py','pickup_clearance.py','self_clearance.py','third_insertion.py']
  sources=[self.TASK/'code'/name for name in source_names]
  for src in sources:(self.out/'source'/src.name).write_bytes(src.read_bytes())
  (self.out/'code_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))
  self.report={'task':'ICL012_insert_tubes','source_episode':self.source_case,'robot':'franka','pid':os.getpid(),'status':'recording','accepted':False,'posthoc_speedup_used':False,'tube_pose_commands_after_recording_start':0,'grasp_attachment_constraints':0,'duration_limit_exclusive_s':40,'source_layout_sha256':self.effective['source_layout_sha256'],'holes_world_m':[x.tolist() for x in self.holes]}
  self.initial={k:self.state(k) for k in self.rigid};self.report['initial_tubes']=self.initial
  self.report['pre_capture_passive_settle_frames']=self.pre_capture_settle_frames
  self.report['initial_state_qualification']=self.initial_state_qualification
  self.record_actual_scene()
  self.modalities=ICL061Modalities(self.out,self.env,self.robots,self.rm,self.common,fps=30,chunk_frames=16);self.rec={}
  for name,filename in VIDEO_FILES.items():
   rec=TimelineRecorder(self.env,self.out/filename,camera_name=name,fps=30,every_steps=1,episode_writer=self.modalities);self.rec[name]=rec;rec.warmup(render_frames=10 if len(self.rec)==1 else 1)
  self.trace=(self.out/'task_trace.jsonl').open('x');self.modalities.arm_after_warmup();self.frames=0;self.step=0;self.history=[];self.capture=True;self.started=time.monotonic()
  self.report['timeline_origin_sim_step']=int(self.env.sim.sim.current_time_step_index)
  self.save()
 def record_actual_scene(self):
  from pxr import UsdGeom,Usd,UsdShade,UsdLux
  table=self.env.scene_manager._tables[0];prim=self.stage.GetPrimAtPath(table.prim_path)
  actual={'table':{'world_matrix':np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T.tolist(),'source_expected':self.layout['Table'],'prim_path':str(prim.GetPath())},'lights':[],'robots':{s:list(ro.entity_origin_pose) for s,ro in self.robots.items()},'initial_tubes':{k:self.state(k) for k in self.rigid},'slot_world':self.slotp.tolist()}
  shader=self.stage.GetPrimAtPath(table.prim_path+'/Ego2SimVisualColor/Shader')
  # Inspect all bound PreviewSurface shaders, preserving actual values and paths.
  actual['table']['shaders']={str(p.GetPath()):{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith('inputs:')} for p in Usd.PrimRange(prim) if p.IsA(UsdShade.Shader)}
  for p in self.stage.Traverse():
   if p.HasAPI(UsdLux.LightAPI):
    actual['lights'].append({'path':str(p.GetPath()),'type':p.GetTypeName(),'active':p.IsActive(),'world_matrix':np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T.tolist(),'attributes':{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith('inputs:')}})
  actual['cameras']={}
  manager=self.env.camera_manager
  for name,camera in zip(manager.camera_names[0],manager.cameras[0]):
   prim=self.stage.GetPrimAtPath(camera.prim_path);cam=UsdGeom.Camera(prim)
   actual['cameras'][name]={'prim_path':camera.prim_path,'world_matrix':np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T.tolist(),'focal_length_mm':float(cam.GetFocalLengthAttr().Get()),'horizontal_aperture_mm':float(cam.GetHorizontalApertureAttr().Get()),'vertical_aperture_mm':float(cam.GetVerticalApertureAttr().Get()),'clipping_range_m':list(cam.GetClippingRangeAttr().Get())}
  from scene_adapter import readback
  actual['source_visual_readback']=readback(self,self.effective)
  from scene_validate import validate_source_visuals
  checks=validate_source_visuals(actual,self.effective,self.TASK)
  assert all(checks.values()),{k:v for k,v in checks.items() if not v}
  (self.out/'actual_scene.json').write_text(json.dumps(actual,indent=2))
 def save(self):
  if hasattr(self,'out'):(self.out/'result.json').write_text(json.dumps(self.report,indent=2))
 def finish(self,error=None):
  self.capture=False;self.trace.close();close_errors=[];modalities=None
  for rec in self.rec.values():
   try:rec.close()
   except Exception as exc:close_errors.append(repr(exc))
  try:modalities=self.modalities.close(expected_frames=self.frames)
  except Exception as exc:close_errors.append(repr(exc))
  if close_errors:
   # Preserve the capture/motor exception when closing a partial camera frame
   # also fails, so the batch can retain a terminal failed result and evidence.
   if error is None:error={'error':'Capture finalization failed','stage':'storage_close'}
   error=dict(error,storage_close_errors=close_errors)
  self.report.update(status='failed' if error else 'candidate',error=error,frames=self.frames,video_duration_s=self.frames/30,modalities=modalities,wall_s=time.monotonic()-self.started,home_positions={s:x.tolist() for s,x in self.home.items()})
  self.save()
  if close_errors:raise RuntimeError('Capture finalization failed; primary='+str(error))
