"""Franka-only joint control and synchronized recording for ICL011."""
import json,time,hashlib,copy,os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from icl061_control import ICL061MetaControl
from icl061_synchronization import capture_step
from planner_boundary import LOWER,UPPER
class PilotControl:
 def __init__(self,g):
  for k in ['env','rm','robots','home','targets','grips','rigid','common','r','stage','layout','cfg','effective','TASK','RUNTIME','bundle']:setattr(self,k,g[k])
  self.performance={'seconds':{},'phase_seconds':{},'sampled_ticks':0};self.frames=0;self.step=0;self.capture=False;self.report={};self.rec={};self.source_case=g.get('selected_case','clean/episode000');self.route_variant=int(g.get('route_variant',0))
 def pose(self,name):
  p,q=self.rigid[name].get_world_pose();q=np.asarray(q);return np.asarray(p),Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
 def states(self):
  out={}
  for n,o in self.rigid.items():
   p,q=o.get_world_pose();v=np.asarray(o.get_linear_velocity());w=np.asarray(o.get_angular_velocity());out[n]={'position_m':np.asarray(p).tolist(),'quaternion_wxyz':np.asarray(q).tolist(),'speed':float(np.linalg.norm(v)),'angular_speed':float(np.linalg.norm(w))}
  return out
 def hand(self,s):
  p=np.asarray(self.rm.get_real_endpose(self.robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat(p[[4,5,6,3]]).as_matrix()
 def add_time(self,key,started):
  d=self.performance['seconds'];d[key]=d.get(key,0.)+time.perf_counter()-started
 def save(self):
  self.report['performance']=self.performance
  if hasattr(self,'out'):(self.out/'result.json').write_text(json.dumps(self.report,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
 def tick(self,phase,n=1):
  for _ in range(n):
   tick_started=time.perf_counter()
   if self.capture and self.frames>=1199:raise RuntimeError('Strict under-40-second recording limit reached')
   if self.frames%30==0:
    for name,path,minimum in [('system','/',4),('data',self.RUNTIME,3)]:
     st=os.statvfs(path)
     if st.f_bavail*st.f_frsize<minimum*2**30:raise RuntimeError('Resource stop '+name)
    (self.RUNTIME/'heartbeat.json').write_text(json.dumps({'time':time.time(),'source':self.source_case,'frames':self.frames,'phase':phase,'capture':self.capture}))
   info={}
   for s,ro in self.robots.items():
    info[self.rm.process_name(ro.arm_name)]={'position':self.targets[s].tolist(),'velocity':[0.]*7}
    info[self.rm.process_name(ro.gripper_name)]={'position':[self.grips[s]]*2,'velocity':[0.,0.]}
   ts=time.perf_counter()
   self.env.step([ICL061MetaControl(info)])
   desired=capture_step(self.frames,.004,30)
   self.add_time('control_dispatch',ts)
   ts=time.perf_counter();guard_s=0.
   while self.step<desired:
    self.env.sim_step(render=False);self.step+=1
    if self.capture and hasattr(self,'hard_guard'):
     gs=time.perf_counter();self.hard_guard.check();guard_s+=time.perf_counter()-gs
   self.add_time('physics_and_guard',ts)
   d=self.performance['seconds'];d['guard']=d.get('guard',0.)+guard_s
   if self.capture:
    ts=time.perf_counter();self.env.sim.sim.forward();self.add_time('physics_forward',ts)
    if hasattr(self,'hard_guard'):
     if self.frames==0:self.hard_guard.check()
     self.hard_guard.report['checked_frames']+=1
    ts=time.perf_counter()
    self.modalities.set_context(frame=self.frames,phase=phase,step=self.step,timestamp=self.step*.004,absolute_step=int(self.env.sim.sim.current_time_step_index),targets={s:self.targets[s].tolist() for s in self.robots},gripper_targets={s:[self.grips[s]]*2 for s in self.robots})
    self.add_time('modalities_context',ts)
    render=self.env.render
    def timed_render():
     rs=time.perf_counter()
     try:return render()
     finally:self.add_time('render',rs)
    self.env.render=timed_render
    ts=time.perf_counter()
    try:
     for i,rec in enumerate(self.rec.values()):
      if i:self.env.render=lambda:None
      rec.capture(force=True)
    finally:self.env.render=render
    self.add_time('capture_including_render',ts)
    ts=time.perf_counter()
    state=self.states();joints={s:np.asarray(self.rm.get_joint(ro)[0]).tolist() for s,ro in self.robots.items()};fingers={s:np.asarray(self.rm.get_end_effector_real_val(ro)[0]).tolist() for s,ro in self.robots.items()}
    row={'frame_idx':self.frames,'step':self.step,'timestamp':self.step*.004,'phase':phase,'joint_targets':{s:self.targets[s].tolist() for s in self.robots},'states':state,'joints':joints,'fingers':fingers}
    if getattr(self,'return_trace_side',None):self.return_joint_trace.append(np.asarray(joints[self.return_trace_side],dtype=float))
    if getattr(self,'aux_trace_side',None):self.aux_joint_trace.append(np.asarray(joints[self.aux_trace_side],dtype=float))
    self.trace.write(json.dumps(row)+'\n')
    if phase=='final_stable':self.final_window.append(row)
    self.add_time('trace_and_state',ts)
   self.frames+=1
   self.performance['sampled_ticks']+=1
   phases=self.performance['phase_seconds'];phases[phase]=phases.get(phase,0.)+time.perf_counter()-tick_started
   if self.capture and self.frames%30==0:
    print('ICL011_FRAME',self.frames,phase,self.pose('charger')[0],flush=True)
    (self.RUNTIME/'performance.json').write_text(json.dumps({'time':time.time(),'source':self.source_case,'frames':self.frames,**self.performance}))
 def run_path(self,s,path,phase,speed=1.5,minimum=.1):
  # Only the extra socket-first Hard recovery needs a shorter physical free-
  # motion schedule. Keep all local contact/insert speeds and final dwell intact.
  recovery_free={'socket_approach','socket_transfer','socket_arm_home','approach_charger','raise_clear','move_to_clear_rotation_workspace','orient_blades_down','orient_blades_down_in_clear_workspace','transfer_above_socket','transfer_high_above_socket','raise_for_orientation_recovery','temporarily_fold_left_arm','temporarily_fold_right_arm','restore_left_arm_after_clearance','restore_right_arm_after_clearance','withdraw_and_return_measured_path','withdraw_and_return_planned_path'}
  if self.report.get('hard_socket_first_recovery') and phase in recovery_free:
   requested=speed;speed=max(speed,2.1 if phase.startswith('withdraw_and_return') else 2.0)
   self.report.setdefault('physical_recovery_motion_schedule',[]).append({'phase':phase,'requested_rad_s':requested,'executed_rad_s':speed,'contact_speed_unchanged':True})
  if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
  points=np.vstack([np.asarray(self.rm.get_joint(self.robots[s])[0]),np.asarray(path['position'])]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(points,axis=0)),axis=1)/speed)];duration=max(float(times[-1]),minimum);ticks=max(2,int(np.ceil(duration*30)))
  for t in np.linspace(0,float(times[-1]),ticks):
   self.targets[s]=np.array([np.interp(t,times,points[:,j]) for j in range(7)]);self.tick(phase)
  for _ in range(12 if phase in ('insert_blades','fine_insert_feedback','approach_holes') else 18):
   self.tick(phase+'_settle')
   if np.max(np.abs(np.asarray(self.rm.get_joint(self.robots[s])[0])-points[-1]))<.025:break
  # Bounded measured motor correction, following the source X5 servo's
  # measured-feedback principle. This changes commands, never measured poses.
  if phase in ('align_above_holes','approach_holes','insert_blades','fine_insert_feedback'):
   goal=points[-1];servo=[]
   for correction in range(4 if phase=='insert_blades' else 8):
    measured=np.asarray(self.rm.get_joint(self.robots[s])[0]);error=goal-measured
    if np.max(np.abs(error))>.08:raise RuntimeError('Contact branch physically blocked: measured joint deflection exceeds 0.08rad')
    if np.max(np.abs(error))<.0015:break
    self.targets[s]=np.clip(goal+np.clip(self.targets[s]-measured,-.03,.03),LOWER+1e-5,UPPER-1e-5)
    self.tick(phase+'_motor_feedback',2)
    servo.append({'joint_error_rad':float(np.max(np.abs(error))),'command_bias_rad':(self.targets[s]-goal).tolist()})
   self.report.setdefault('motor_feedback',[]).append({'phase':phase,'samples':servo,'final_error_rad':float(np.max(np.abs(np.asarray(self.rm.get_joint(self.robots[s])[0])-goal)))})
  self.report.setdefault('motion_paths',[]).append({'phase':phase,'frames':ticks,'speed_rad_s':speed,'final_joint_target_rad':points[-1].tolist(),'final_measured_joints_rad':np.asarray(self.rm.get_joint(self.robots[s])[0]).tolist(),'max_final_joint_error_rad':float(np.max(np.abs(np.asarray(self.rm.get_joint(self.robots[s])[0])-points[-1])))});self.save()
 def move_hand(self,s,p,rot,phase,speed=1.5):
  planner=self.rm.planner[self.robots[s].robot_name];q=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
  checked=False
  for workspace_round in range(2 if hasattr(self,'hard_guard') else 1):
   fingerprints=set();blocked=[]
   for candidate in range(3 if hasattr(self,'hard_guard') else 1):
    path=planner.plan_path(np.asarray(self.rm.get_joint(self.robots[s])[0]),np.r_[p,q].tolist(),self.robots[s].entity_origin_pose)
    if path['status']!='Success':continue
    fingerprint=hashlib.sha256(np.asarray(path['position'],dtype=np.float32).tobytes()).hexdigest()
    if fingerprint in fingerprints:continue
    fingerprints.add(fingerprint)
    if hasattr(self,'hard_guard') and not self.hard_guard.path_clear(s,path['position']):
     rejection=self.hard_guard.report.get('nominal_route_rejections',[])[-1:];obstacle=rejection[0]['clutter'] if rejection else None;blocked.append(obstacle)
     self.report.setdefault('actual_plan_rejections',[]).append({'phase':phase,'candidate':candidate,'workspace_round':workspace_round,'path_sha256':fingerprint,'obstacle':obstacle});self.save();continue
    if phase=='align_above_holes' and hasattr(self,'hard_guard'):
     contact_seed=np.asarray(path['position'][-1]).copy();contact_points=[contact_seed.copy()];hand_start=np.asarray(p).copy();contact_reason=None
     try:
      for dz in [.0105]+list(np.linspace(.011,.026,21)):
       hand_end=np.asarray(p)-np.array([0.,0.,float(dz)])
       count=max(1,int(np.ceil(np.linalg.norm(hand_end-hand_start)/.004)))
       for u in np.linspace(0,1,count+1)[1:]:
        contact_seed=self.kinematics.solve(contact_seed,hand_start+u*(hand_end-hand_start),rot,np.asarray(self.robots[s].entity_origin_pose));contact_points.append(contact_seed.copy())
       hand_start=hand_end
      if not self.hard_guard.path_clear(s,contact_points):contact_reason='measured-grasp downstream local stroke intersects guarded geometry'
     except RuntimeError as exc:contact_reason=str(exc)
     if contact_reason:
      self.report.setdefault('measured_alignment_contact_rejections',[]).append({'candidate':candidate,'workspace_round':workspace_round,'path_sha256':fingerprint,'reason':contact_reason});self.save();continue
    checked=True;break
   if checked or not hasattr(self,'hard_guard'):break
   if workspace_round==0 and blocked:
    from park_helper import clear_other_arm
    if clear_other_arm(self,s,phase,blocked):continue
   break
  if hasattr(self,'hard_guard') and not checked and path['status']=='Success':raise RuntimeError('Actual free-space path intersects source clutter, table or parked arm')
  self.run_path(s,path,phase,speed=speed)
  actual,rr=self.hand(s);error=float(np.linalg.norm(actual-p))
  self.report.setdefault('tracking',[]).append({'phase':phase,'requested_hand_position_m':np.asarray(p).tolist(),'measured_hand_position_m':actual.tolist(),'position_error_m':error,'angle_error_rad':float(Rotation.from_matrix(rr@rot.T).magnitude())});self.save()
  if .02<error<.08:
   self.line_hand(s,np.asarray(p),rot,phase+'_measured_correction',speed=.65)
   actual,rr=self.hand(s);error=float(np.linalg.norm(actual-p))
   self.report.setdefault('measured_endpoint_corrections',[]).append({'phase':phase,'final_error_m':error});self.save()
  if error>.08:raise RuntimeError('Measured hand tracking error '+phase+': '+str(error))
 def move(self,s,p,rot,phase):
  return self.move_hand(s,p,rot,phase)
 def line_hand(self,s,end,rot,phase,spacing=.005,speed=.7):
  from contact_kinematics import ContactKinematics
  import yaml
  if not hasattr(self,'kinematics'):
   cfg=yaml.safe_load((self.RUNTIME/'franka_curobo.yml').read_text());self.kinematics=ContactKinematics(cfg['robot_cfg']['kinematics']['urdf_path'])
  start,rr=self.hand(s);end=np.asarray(end);seed=np.asarray(self.rm.get_joint(self.robots[s])[0]);base=np.asarray(self.robots[s].entity_origin_pose);checkp,checkr=self.kinematics.fk(seed,base)
  if np.linalg.norm(checkp-start)>.002:raise RuntimeError('Panda FK identity mismatch')
  points=[seed];count=max(1,int(np.ceil(np.linalg.norm(end-start)/spacing)))
  try:
   for u in np.linspace(0,1,count+1)[1:]:
    seed=self.kinematics.solve(seed,start+u*(end-start),rot,base);points.append(seed)
  except RuntimeError as exc:
   if phase not in ('descend_to_body','lift_charger') or not str(exc).startswith('No continuous local contact IK'):raise
   self.report.setdefault('free_motion_IK_recovery',[]).append({'phase':phase,'reason':str(exc),'strategy':'one collision-aware plan to identical measured endpoint before any local-path execution','endpoint_m':end.tolist()});self.save()
   return self.move_hand(s,end,rot,phase,speed=speed)
  if hasattr(self,'hard_guard') and not self.hard_guard.path_clear(s,points):
   from park_helper import clear_other_arm
   rejection=self.hard_guard.report.get('nominal_route_rejections',[])[-1:];blocked=[rejection[0]['clutter']] if rejection else []
   cleared=clear_other_arm(self,s,phase,blocked)
   if not cleared or not self.hard_guard.path_clear(s,points):
    self.report['contact_route_rejection']=self.hard_guard.report;self.save()
    raise RuntimeError('Measured-grasp contact path intersects table, parked arm or Hard clutter')
  self.run_path(s,{'status':'Success','position':np.asarray(points)},phase,speed=speed)
 def reset(self):
  import torch
  from franka_config import apply_native_home
  apply_native_home(self.env,self.common,['left','right'])
  for s in self.robots:self.targets[s]=self.home[s].copy();self.grips[s]=.04
  for group in self.layout['Rigid'].values():
   for inst in group:
    o=self.rigid[inst['label']];o.set_world_pose(torch.tensor(inst['default_pos'],dtype=torch.float32),torch.tensor(inst['default_ori'],dtype=torch.float32));o.set_linear_velocity(torch.zeros(3));o.set_angular_velocity(torch.zeros(3))
  self.frames=0;self.step=0;self.tick('source_initial_settle',12);self.initial_states=self.states()
 def begin_recording(self,out):
  begin_started=time.perf_counter()
  from icl061_modalities import ICL061Modalities,VIDEO_FILES
  from shared_runtime.tiled_video_capture import RGBVideoRecorder
  from franka_config import save_task_bundle
  from omegaconf import OmegaConf
  class TimelineRecorder(RGBVideoRecorder):
   def warmup(self,**kwargs):
    self.discard=True
    try:super().warmup(**kwargs)
    finally:self.discard=False
    assert self._writer is None and self._frame_count==1
   def _append_primary_frame(self,frame):
    if not getattr(self,'discard',False):super()._append_primary_frame(frame)
  from pxr import Usd,UsdPhysics
  body_paths={name:[str(p.GetPath()) for p in Usd.PrimRange(self.stage.GetPrimAtPath(o.prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False] for name,o in self.rigid.items()}
  assert all(len(paths)==1 for paths in body_paths.values()),body_paths
  self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False);save_task_bundle(self.out,self.bundle)
  (self.out/'recording_physics_readback.json').write_text(json.dumps(body_paths,indent=2))
  (self.out/'actual_scene.json').write_bytes((self.RUNTIME/'actual_scene.json').read_bytes());(self.out/'effective_scene.json').write_text(json.dumps(self.effective,indent=2));(self.out/'layout.json').write_text(json.dumps(self.layout,indent=2));(self.out/'native_config_used.yml').write_text(OmegaConf.to_yaml(self.cfg));(self.out/'source_layout.json').write_bytes((self.TASK/'source/x5'/self.source_case/'source_layout.json').read_bytes())
  self.report={'task':'ICL011_plug_in_charger','source_episode':self.source_case,'route_variant':self.route_variant,'episode_id':0,'status':'recording','accepted':False,'robot_task_success':False,'duration_limit_strictly_less_s':40,'physics_dt_s':.004,'video_fps':30,'initial_states':self.initial_states,'home_joint_positions':{s:v.tolist() for s,v in self.home.items()},'posthoc_speedup_used':False,'object_pose_commands_after_recording_start':0,'grasp_attachment_constraints':0,'table_authority':'exact source experiment per latest user correction'}
  self.modalities=ICL061Modalities(self.out,self.env,self.robots,self.rm,self.common,fps=30,chunk_frames=8)
  for name,filename in VIDEO_FILES.items():
   rec=TimelineRecorder(self.env,self.out/filename,camera_name=name,fps=30,every_steps=1,episode_writer=self.modalities);self.rec[name]=rec;rec.warmup(render_frames=10 if len(self.rec)==1 else 1)
  self.trace=(self.out/'task_trace.jsonl').open('x',buffering=131072);self.final_window=[];self.modalities.arm_after_warmup();self.frames=0;self.step=0;self.capture=True;self.add_time('recording_setup',begin_started);self.save()
 def finish_recording(self,evaluation=None,error=None):
  finish_started=time.perf_counter()
  if hasattr(self,'hard_guard'):self.report['hard_motion_clearance']=self.hard_guard.report
  self.capture=False;self.trace.close()
  for rec in self.rec.values():rec.close()
  self.report.update(status='failed' if error else 'finalizing',error=error,frames=self.frames);self.save()
  metadata=self.modalities.close(expected_frames=self.frames)
  self.add_time('recording_finalize',finish_started)
  perf_dir=self.TASK/'reports/performance';perf_dir.mkdir(parents=True,exist_ok=True)
  perf_path=perf_dir/(self.source_case.replace('/','_')+'.json')
  perf_path.write_text(json.dumps({'source':self.source_case,'frames':self.frames,'attempt':str(self.out),'time':time.time(),'performance':self.performance},indent=2))
  self.report['timeline_origin_sim_step']=int(json.loads((self.out/'video_frames.jsonl').read_text().splitlines()[0])['absolute_step']) if self.frames else None
  self.report.update(status='completed' if evaluation and evaluation['passed'] else 'failed',robot_task_success=bool(evaluation and evaluation['passed']),evaluation=evaluation,error=error,frames=self.frames,video_duration_s=self.frames/30,modalities=metadata,accepted=False);self.save()
