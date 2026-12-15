"""Physical measured-state controls; simulation and planner persist across attempts."""
import json,os,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from icl061_control import ICL061MetaControl
from icl061_synchronization import capture_step
import importlib.util
_guard_spec=importlib.util.spec_from_file_location('icl053_run_guard',Path(__file__).with_name('run_guard.py'))
_guard=importlib.util.module_from_spec(_guard_spec);_guard_spec.loader.exec_module(_guard)
class PilotControl:
 def __init__(self,g):
  self.__dict__.update({k:g[k] for k in ('env','rm','robots','home','targets','grips','rigid','fixture','common','r','stage','cab','block','layout','cfg','effective','TASK','RUNTIME','bundle')})
  self.frames=0;self.step=0;self.origin=int(self.env.sim.sim.current_time_step_index);self.rec={};self.modalities=None;self.report={};self.timers={};self.capture=False
  health_log=self.RUNTIME/'worker_batch.log';kit_log=self.RUNTIME/'kit.log'
  self.health_log_offsets={health_log:int(os.environ.get('ICL053_WORKER_LOG_OFFSET',health_log.stat().st_size if health_log.exists() else 0)),
                           kit_log:kit_log.stat().st_size if kit_log.exists() else 0}
 def check_physics_health(self):
  if getattr(self,'physics_failure',None):
   raise RuntimeError(self.physics_failure)
  for log,offset in self.health_log_offsets.items():
   if log.exists():
    with log.open('rb') as stream:
     stream.seek(offset);data=stream.read();self.health_log_offsets[log]=stream.tell()
    for marker in (b'PhysX Internal CUDA error',b'Cuda context manager error',b'PhysX ABORT error'):
     if marker in data:
      self.physics_failure='Physics context failed: '+marker.decode()
      raise RuntimeError(self.physics_failure)
 def save(self):
  if hasattr(self,'timing'):self.report['component_timing_s']=self.timing
  if hasattr(self,'out'):(self.out/'result.json').write_text(json.dumps(self.report,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
 def pose(self,label):
  p,q=self.rigid[label].get_world_pose();p=np.asarray(p);q=np.asarray(q)
  return p,Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
 def hand(self,s):
  p=np.asarray(self.rm.get_real_endpose(self.robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat(p[[4,5,6,3]]).as_matrix()
 def tick(self,phase,n=1):
  if not hasattr(self,'timing'):self.timing={}
  for _ in range(n):
   if self.frames%30==0:
    self.check_physics_health()
    _guard.atomic_json(self.RUNTIME/'heartbeat.json',{'time':time.time(),'capture':self.capture,'frame':self.frames,'phase':phase,'source':getattr(self,'source_case',None),'attempt':str(getattr(self,'out',''))})
    if self.capture:
     gate=_guard.admission('emergency')
     if not gate['passed']:raise RuntimeError('Resource safety stop: '+str(gate['errors']))
   if self.capture and self.frames>=1500:raise RuntimeError('Direct collection exceeded 50 seconds at 30 FPS')
   t_physics=time.monotonic()
   info={}
   for s,ro in self.robots.items():
    if not np.isfinite(self.targets[s]).all():raise RuntimeError('Nonfinite control target: '+s)
    info[self.rm.process_name(ro.arm_name)]={'position':self.targets[s].tolist(),'velocity':[0.]*7}
    info[self.rm.process_name(ro.gripper_name)]={'position':[self.grips[s]]*2,'velocity':[0.,0.]}
   self.env.step([ICL061MetaControl(info)])
   nextstep=capture_step(self.frames,self.env.dt,30)
   while self.step<nextstep:self.env.sim_step(render=False);self.step+=1
   for s,ro in self.robots.items():
    if not np.isfinite(self.rm.get_joint(ro)[0]).all():raise RuntimeError('Nonfinite physical robot state: '+s)
   if self.capture:
    other_drawers=np.asarray(self.fixture.get_joint_positions())[[0,2]]
    if np.max(np.abs(other_drawers))>.008:
     raise RuntimeError('Unintended other-drawer contact/opening: '+str(other_drawers.tolist()))
   self.timing['physics']=self.timing.get('physics',0)+time.monotonic()-t_physics
   if self.capture:
    t_capture=time.monotonic();previous_render=self.timing.get('render',0)
    self.env.sim.sim.forward()
    self.modalities.set_context(frame=self.frames,phase=phase,step=self.step,timestamp=self.step*.004,absolute_step=int(self.env.sim.sim.current_time_step_index),targets={s:self.targets[s].tolist() for s in self.robots},gripper_targets={s:[self.grips[s]]*2 for s in self.robots})
    render=self.env.render
    def timed_render():
     t=time.monotonic();render();self.timing['render']=self.timing.get('render',0)+time.monotonic()-t
    self.env.render=timed_render
    try:
     for i,rec in enumerate(self.rec.values()):
      if i:self.env.render=lambda:None
      rec.capture(force=True)
    finally:self.env.render=render
    self.timing['capture_io']=self.timing.get('capture_io',0)+time.monotonic()-t_capture-(self.timing.get('render',0)-previous_render)
   if self.capture:
    p,rot=self.pose('target')
    t_trace=time.monotonic()
    self.trace_stream.write(json.dumps({'frame_idx':self.frames,'phase':phase,'timestamp':self.step*.004,'cube_world':p.tolist(),'cube_rotation':rot.tolist(),'drawer_joints_m':np.asarray(self.fixture.get_joint_positions()).tolist()})+'\n')
    if self.frames%30==0:self.trace_stream.flush()
    self.timing['trace_io']=self.timing.get('trace_io',0)+time.monotonic()-t_trace
   self.frames+=1
   if self.frames%30==0:print('TICK',self.frames,phase,'drawer',self.fixture.get_joint_positions(),'cube',self.pose('target')[0],flush=True)
 def run_path(self,s,path,phase,duration=None):
  if path['status']!='Success':raise RuntimeError('Plan failed '+phase+str(path.get('diagnostics','')))
  started_frame=self.frames;started_wall=time.monotonic()
  contact=phase in ('handle_engage','pull_drawer','clear_handle','cube_descend','cube_lift','push_closed')
  joint_speed=getattr(self,'contact_joint_speed',1.0) if contact else getattr(self,'free_joint_speed',1.25)
  points=np.asarray(path['position']);points=np.vstack([self.rm.get_joint(self.robots[s])[0],points]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(points,axis=0)),axis=1)/joint_speed)]
  dur=max(float(times[-1]),duration or .2);ticks=max(2,int(np.ceil(dur*30)))
  for t in np.linspace(0,float(times[-1]),ticks):
   self.targets[s]=np.array([np.interp(t,times,points[:,j]) for j in range(7)]);self.tick(phase)
  contact=phase in ('handle_engage','pull_drawer','clear_handle','cube_descend','cube_lift','push_closed')
  # A fixed eight-frame hold can end while a fast free-space trajectory is
  # still converging (observed 0.4 rad lag at Panda joint6). Wait for measured
  # joints, with a finite cap; move()/line() retain their geometric tolerances.
  for _ in range(5 if contact else 45):
   self.tick(phase+'_settle')
   if not contact and np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-points[-1]))<.015:break
  self.report.setdefault('motion_paths',[]).append({'phase':phase,'arm':s,'points':len(points),
   'joint_path_length_max_norm_rad':float(times[-1]*joint_speed),'speed_rad_s':joint_speed,
   'trajectory_frames':ticks,'settle_frames':self.frames-started_frame-ticks,
   'total_frames':self.frames-started_frame,'wall_s':time.monotonic()-started_wall})
 def move(self,s,p,rot,phase,tcp=True,duration=None):
  p=np.asarray(p,dtype=float);rot=np.asarray(rot);goal=p-rot@np.array([0,0,self.r['tcp_offset_m']]) if tcp else p
  q=Rotation.from_matrix(rot).as_quat();planner=self.rm.planner[self.robots[s].robot_name]
  t=time.monotonic()
  if phase=='cube_approach' and getattr(self,'grasp_plan',None) and self.grasp_plan['case']==self.source_case:
   path=self.grasp_plan['approach_path']
  elif phase in ('cube_above_drawer','cube_place'):
   from contact_kinematics import _prepare_push
   start=self.hand(s)[0];n=max(1,int(np.ceil(np.linalg.norm(goal-start)/.025)))
   goals=[start+(goal-start)*i/n for i in range(1,n+1)]
   prepared=_prepare_push(self,s,goals,rot,np.asarray(self.rm.get_joint(self.robots[s])[0]),global_approach=False)
   path={'status':'Success','position':np.concatenate([p['position'] for p,g in prepared])}
  else:path=planner.plan_path(self.rm.get_joint(self.robots[s])[0],goal.tolist()+[q[3],*q[:3]],self.robots[s].entity_origin_pose)
  self.report.setdefault('plans',[]).append({'phase':phase,'arm':s,'status':path['status'],'planning_s':time.monotonic()-t,'goal_hand':goal.tolist()});self.save()
  self.run_path(s,path,phase,duration)
  actual,_=self.hand(s);err=float(np.linalg.norm(actual-goal));print('MOVE_DONE',phase,s,err,actual,flush=True)
  tolerance=.030 if phase=='pull_drawer' else .035 if phase in ('handle_approach','cube_approach','cube_transfer_lift',
   'cube_transfer_high','cube_above_drawer','cube_retreat','close_approach','close_retreat') else .025
  if err>tolerance:raise RuntimeError('Tracking error '+phase+': '+str(err))
 def line(self,s,end,rot,phase,step=.015):
  p,hr=self.hand(s);start=p+hr@np.array([0,0,self.r['tcp_offset_m']]);end=np.asarray(end);rot=np.asarray(rot)
  n=max(1,int(np.ceil(np.linalg.norm(end-start)/step)));q=Rotation.from_matrix(rot).as_quat()
  planner=self.rm.planner[self.robots[s].robot_name];seed=self.rm.get_joint(self.robots[s])[0];prepared=[]
  position_tolerance=.002;rotation_tolerance=.015
  if self.source_case.startswith('hard/') and phase in ('cube_descend','cube_lift'):
   width=float(self.report.get('grasp_transfer_preflight',{}).get('grasp_width_m',.08))
   position_tolerance=min(.010,max(.002,(.0795-width)/4))
   rotation_tolerance=.025
   self.report.setdefault('grasp_control_ik_tolerances_m',{})[phase]=position_tolerance
   self.report.setdefault('grasp_control_rotation_tolerances_rad',{})[phase]=rotation_tolerance
  if phase in ('clear_handle','clear_handle_up','cube_transfer_lift','cube_transfer_high') or (phase in ('cube_descend','cube_lift') and getattr(self,'grasp_plan',None) and self.grasp_plan['case']==self.source_case):
   # A short retreat must not use unrelated redundant IK branches between
   # Cartesian samples. Keep local continuity and all collision checks.
   from contact_kinematics import _prepare_push
   angle=float(Rotation.from_matrix(hr.T@rot).magnitude())
   if self.source_case.startswith('hard/') and angle>.03:
    from scipy.spatial.transform import Slerp
    n=max(n,int(np.ceil(angle/.10)))
    rotations=Slerp([0.,1.],Rotation.from_matrix(np.stack([hr,rot])))(np.arange(1,n+1)/n).as_matrix()
    goals=[start+(end-start)*i/n-rotations[i-1]@np.array([0,0,self.r['tcp_offset_m']]) for i in range(1,n+1)]
    spec=importlib.util.spec_from_file_location('icl053_rotating_contact',Path(__file__).with_name('contact_kinematics.py'))
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    prepared=helper._prepare_push(self,s,goals,rot,np.asarray(seed),global_approach=False,rotations=rotations,position_tolerance=position_tolerance,rotation_tolerance=rotation_tolerance)
    self.report.setdefault('orientation_interpolation',[]).append({'phase':phase,'angle_rad':angle,'waypoints':n,'max_angular_step_rad':angle/n})
   else:
    goals=[start+(end-start)*i/n-rot@np.array([0,0,self.r['tcp_offset_m']]) for i in range(1,n+1)]
    prepared=_prepare_push(self,s,goals,rot,np.asarray(seed),global_approach=False,position_tolerance=position_tolerance,rotation_tolerance=rotation_tolerance)
  for i in ([] if prepared else range(1,n+1)):
   point=start+(end-start)*i/n;goal=point-rot@np.array([0,0,self.r['tcp_offset_m']])
   path=planner.plan_path(seed,goal.tolist()+[q[3],*q[:3]],self.robots[s].entity_origin_pose)
   if path['status']!='Success':
    measured=np.asarray(self.rm.get_joint(self.robots[s])[0],dtype=float)
    for _ in range(3):
     path=planner.plan_path(measured,goal.tolist()+[q[3],*q[:3]],self.robots[s].entity_origin_pose)
     if path['status']=='Success':break
    if path['status']=='Success':seed=measured
   if path['status']!='Success':raise RuntimeError('Cartesian line preflight failed '+phase+': '+str(path.get('diagnostics','')))
   prepared.append((path,goal));seed=np.asarray(path['position'])[-1]
  combined=np.concatenate([np.asarray(path['position']) for path,_ in prepared],axis=0)
  self.run_path(s,{'status':'Success','position':combined},phase,duration=.12)
  actual,_=self.hand(s);goal=prepared[-1][1];err=float(np.linalg.norm(actual-goal))
  tolerance=.055 if phase=='cube_transfer_high' else .035 if phase=='cube_transfer_lift' else .030 if phase=='cube_descend' else .025
  if err>tolerance:raise RuntimeError('Tracking error '+phase+': '+str(err))
  if hasattr(self,'report'):
   self.report.setdefault('cartesian_preflight',[]).append({'phase':phase,'waypoints':n,'branch':'continuous sequential preflight; execution starts measured'})
 def reset(self):
  # Initialization only; no object or fixture pose commands occur during rollout.
  from franka_config import apply_native_home
  apply_native_home(self.env,self.common,['left','right'])
  for s in self.robots:self.targets[s]=self.home[s].copy();self.grips[s]=.04
  import torch
  self.fixture.set_joint_positions(torch.zeros(3));self.fixture.set_joint_velocities(torch.zeros(3))
  p=[*self.block['pos_xy'],.765+self.block['raw_half_extent_m']*self.block['scale']+.001]
  self.rigid['target'].set_world_pose(torch.tensor(p),torch.tensor([1.,0,0,0]));self.rigid['target'].set_linear_velocity(torch.zeros(3));self.rigid['target'].set_angular_velocity(torch.zeros(3))
  self.frames=0;self.step=0;self.origin=int(self.env.sim.sim.current_time_step_index);self.tick('initial_settle',12)
 def begin_recording(self,out):
  from icl061_modalities import ICL061Modalities as BaseModalities,VIDEO_FILES
  from shared_runtime.tiled_video_capture import RGBVideoRecorder
  owner=self
  class ICL061Modalities(BaseModalities):
   def record_depth(writer,camera_name,depth):
    try:return super().record_depth(camera_name,depth)
    except ValueError as exc:
     if 'empty or invalid 640x480 depth' not in str(exc):raise
     a=np.asarray(depth);finite=a[np.isfinite(a)]
     detail={'frame':owner.frames,'camera':camera_name,'shape':list(a.shape),'finite_count':int(finite.size),'positive_count':int(np.count_nonzero(a>0)), 'finite_min':float(finite.min()) if finite.size else None,'finite_max':float(finite.max()) if finite.size else None}
     owner.report.setdefault('depth_read_failures',[]).append(detail)
     raise ValueError(str(exc)+'; raw='+json.dumps(detail)) from exc
  class TimelineRecorder(RGBVideoRecorder):
   def capture(rec,*args,**kwargs):
    before=rec._frame_count
    for retry in range(3):
     try:return super().capture(*args,**kwargs)
     except ValueError as exc:
      if 'empty or invalid 640x480 depth' not in str(exc) or retry==2:raise
      # Invalid depth is rejected before this camera writes RGB/depth/state.
      # Re-render the same physical state; never skip or fabricate a frame.
      if rec._frame_count!=before:raise RuntimeError('Unsafe partial camera retry') from exc
      owner.report.setdefault('depth_render_retries',[]).append({'frame':owner.frames,'retry':retry+1,'error':str(exc)})
      owner.env.sim.sim.render()

   # Prime/validate the renderer normally, without encoding an unpaired frame.
   # Keep the upstream callback counter: ICL061Modalities expects that offset.
   def warmup(self,**kwargs):
    self._discarding_warmup=True
    try:super().warmup(**kwargs)
    finally:self._discarding_warmup=False
    assert self._writer is None and self._frame_count==1
   def _append_primary_frame(self,frame):
    if not getattr(self,'_discarding_warmup',False):super()._append_primary_frame(frame)
  from franka_config import save_task_bundle
  import yaml,hashlib,shutil,os
  self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
  save_task_bundle(self.out,self.bundle)
  for name,x in [('layout.json',self.layout),('effective_scene.json',self.effective)]:
   (self.out/name).write_text(json.dumps(x,indent=2))
  if self.effective.get('layout_adjustment'):
   (self.out/'layout_adjustment.json').write_text(json.dumps(self.effective['layout_adjustment'],ensure_ascii=False,indent=2))
   (self.out/'original_effective_scene.json').write_bytes((self.TASK/'inputs/franka'/self.source_case/'effective_scene.json').read_bytes())
  if self.source_case.startswith('hard/'):
   (self.out/'target_geometry.json').write_text(json.dumps(self.target_geometry,indent=2))
  (self.out/'native_config_used.yml').write_text(__import__('omegaconf').OmegaConf.to_yaml(self.cfg))
  used=json.loads(json.dumps(self.effective['runtime_source_scene_config']))
  used['robots']=self.common['robot'];used['cameras']=self.common['cameras'];used['table']={'size':self.common['table']['size_m'],'center':self.common['table']['center_m']};used['objects']['cabinet']=self.cab
  (self.out/'source_scene_config.yml').write_text(yaml.safe_dump(self.effective['source_scene_config'],sort_keys=False))
  (self.out/'scene_config_used.yml').write_text(yaml.safe_dump(used,sort_keys=False))
  (self.out/'source').mkdir()
  cache=self.TASK/'source/code_objects';cache.mkdir(exist_ok=True)
  for src in (self.TASK/'code').glob('*.py'):
   data=src.read_bytes();digest=hashlib.sha256(data).hexdigest();frozen=cache/(digest+'.py')
   if not frozen.exists():
    with frozen.open('xb') as stream:stream.write(data)
   os.link(frozen,self.out/'source'/src.name)
  (self.out/'code_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.TASK/'code').glob('*.py')},indent=2))
  from pxr import UsdGeom,UsdPhysics,Usd
  root=self.stage.GetPrimAtPath('/World/Fixture')
  actual={'cabinet_root_transform':np.asarray(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).tolist(),'cabinet_dof_names':self.fixture.dof_names,'initial_drawer_joints_m':np.asarray(self.fixture.get_joint_positions()).tolist(),'target_position_m':self.pose('target')[0].tolist(),'table':self.layout['Table'],'robot_bases':{s:list(self.robots[s].entity_origin_pose) for s in self.robots},'floor_colliders':[str(p.GetPath()) for p in Usd.PrimRange(root) if p.GetName()=='icl053_floor']}
  actual['cabinet_physical_pose']=[np.asarray(v).tolist() for v in self.fixture.get_world_pose()]
  (self.out/'actual_scene.json').write_text(json.dumps(actual,indent=2))
  __import__('shutil').copy2(self.TASK/'configs/collection_policy.json',self.out/'collection_policy.json')
  speed_policy=json.loads((self.TASK/'configs/speed_policy.json').read_text())
  speed_policy.update(held_joint_speed_rad_s=getattr(self,'held_joint_speed',None),free_joint_speed_rad_s=getattr(self,'free_joint_speed',1.25),contact_joint_speed_rad_s=getattr(self,'contact_joint_speed',1.0))
  (self.out/'speed_policy.json').write_text(json.dumps(speed_policy,indent=2))
  self.report={'task':'ICL053_put_object_cabinet','source_episode':getattr(self,'source_case','clean/ICL053_episode_001'),'episode_id':getattr(self,'output_index',0),'robot':'franka','status':'recording','duration_limit_s':50,'video_variant':'direct_under_50s','slow_version_required':False,'posthoc_speedup_used':False,'robot_task_success':False,'accepted':False,'pid':os.getpid(),'source_layout_sha256':self.effective['source_layout_sha256'],'ignored_assets':['camera_stand/Image_0.png'],'motion_policy':'robot joint targets only during rollout; object and drawer move by physical contact'}
  self.modalities=ICL061Modalities(self.out,self.env,self.robots,self.rm,self.common,fps=30,chunk_frames=16)
  self.report['parquet_chunk_frames']=16
  self.rec={}
  for name,filename in VIDEO_FILES.items():
   rec=TimelineRecorder(self.env,self.out/filename,camera_name=name,fps=30,every_steps=1,episode_writer=self.modalities);self.rec[name]=rec;rec.warmup(render_frames=10 if len(self.rec)==1 else 1)
  self.trace_stream=(self.out/'task_trace.jsonl').open('x',buffering=131072)
  self.modalities.arm_after_warmup();self.frames=0;self.step=0;self.origin=int(self.env.sim.sim.current_time_step_index);self.capture=True
  self.report['timeline_origin_sim_step']=self.origin;self.report['warmup_policy']='renderer primed and validated; unpaired warmup RGB not encoded; upstream callback offset retained';self.timing={};self.save();self.record_started=time.monotonic()
 def finish_recording(self,evaluation=None,error=None):
  self.capture=False
  close_errors=[]
  try:self.trace_stream.close()
  except Exception as exc:close_errors.append({'writer':'trace','error':repr(exc)})
  for name,rec in self.rec.items():
   try:rec.close()
   except Exception as exc:close_errors.append({'writer':name,'error':repr(exc)})
  m=None
  try:m=self.modalities.close(expected_frames=self.frames)
  except Exception as exc:close_errors.append({'writer':'modalities','error':repr(exc)})
  if close_errors and error is None:error={'message':'Capture finalization failed','close_errors':close_errors}
  success=bool(evaluation and evaluation['passed'] and not error and not close_errors)
  self.report.update(status='completed' if success else 'failed',evaluation=evaluation,error=error,frames=self.frames,video_duration_s=self.frames/30,robot_task_success=success,accepted=False,modalities=m,capture_close_errors=close_errors,recording_wall_s=time.monotonic()-self.record_started)
  self.save()
  # Run the full video/storage/task gates once in the publication process.
  # Closed writers permit the resident simulator to start the next scene.
  self.report['postprocessing_status']='pending independent publication gates';self.save()
  _guard.atomic_json(self.RUNTIME/'heartbeat.json',{'time':time.time(),'capture':False,'frame':self.frames,'phase':'writers_closed','source':getattr(self,'source_case',None),'attempt':str(self.out)})
