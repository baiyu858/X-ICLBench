import json,os,time,hashlib,copy
from pathlib import Path
from source_io import read_json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom
from icl061_control import ICL061MetaControl
from icl061_synchronization import capture_step
class Control:
 def __init__(self,g):
  self.__dict__.update({k:g[k] for k in ('env','rm','robots','home','targets','grips','rigid','geometry','common','r','stage','layout','cfg','effective','TASK','RUNTIME','bundle')})
  self.objects={**self.rigid,**{k:v for k,v in self.geometry.items() if k and k.startswith('basket')}}
  self.frames=0;self.step=0;self.capture=False;self.report={};self.bounds={};self.active=None;self.held=None
  self.manifest=read_json(self.effective['original_manifest']);self.models={x['label']:x for x in self.manifest['objects']}
  for k,m in self.models.items():self.bounds[k]=(np.asarray(m['low_m']),np.asarray(m['high_m']))
  self.log_offset=(self.RUNTIME/'worker.log').stat().st_size
 def save(self):
  if hasattr(self,'out'):(self.out/'result.json').write_text(json.dumps(self.report,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
 def pose(self,label):
  if getattr(self,'body_observer',None) is not None:return self.body_observer.pose(label)
  p,q=self.objects[label].get_world_pose();q=np.asarray(q);return np.asarray(p),Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
 def hand(self,s):
  p=np.asarray(self.rm.get_real_endpose(self.robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat(p[[4,5,6,3]]).as_matrix()
 def state(self):
  if getattr(self,'body_observer',None) is not None:return self.body_observer.state()
  out={}
  for label,o in self.objects.items():
   p,r=self.pose(label);q=Rotation.from_matrix(r).as_quat();static=label.startswith('basket')
   out[label]={'position_m':p.tolist(),'quaternion_wxyz':q[[3,0,1,2]].tolist(),'linear_velocity_mps':[0.]*3 if static else np.asarray(o.get_linear_velocity()).tolist(),'angular_velocity_radps':[0.]*3 if static else np.asarray(o.get_angular_velocity()).tolist()}
  return out
 def trace_state(self,phase):
  states=self.state();hands={s:self.hand(s) for s in self.robots}
  opened=all(float(np.min(np.asarray(self.rm.get_end_effector_real_val(self.robots[s])[0])))>.035 for s in self.robots)
  homes=all(np.max(np.abs(np.asarray(self.rm.get_joint(ro)[0])-self.home[s]))<.06 for s,ro in self.robots.items())
  clear=all(all(np.linalg.norm(hands[s][0]+hands[s][1]@np.array([0,0,self.r['tcp_offset_m']])-np.asarray(states[n]['position_m']))>.075 for n in self.rigid) for s in self.robots)
  return {'frame_idx':self.frames,'timestamp':self.step*.004,'step':self.step,'phase':phase,'objects':states,'grippers_open':bool(opened),'robot_back_to_origin':bool(homes),'grippers_retreated':bool(clear)}
 def tick(self,phase,n=1):
  for _ in range(n):
   started=time.perf_counter();timing={}
   if getattr(self,'record_diagnostic',False) and (self.RUNTIME/'STOP_QUALIFICATION').exists():raise RuntimeError('Cooperative qualification stop requested; scene retained')
   stop=self.RUNTIME/'STOP_CAPTURE'
   if self.capture and stop.exists():
    reason=stop.read_text();stop.unlink();raise RuntimeError('Controlled capture stop: '+reason)
   if (self.capture and self.frames>=int(self.report.get('physical_clock_limit_s',59.9)*30)) or (getattr(self,'diagnostic_mode',False) and self.frames>=3600):raise RuntimeError('Complete-episode physical clock limit reached')
   if self.frames%30==0:
    with (self.RUNTIME/'worker.log').open('rb') as log:
     log.seek(max(0,self.log_offset-256));text=log.read();self.log_offset=log.tell()
    if any(x in text for x in [b'PhysX Internal CUDA error',b'Cuda context manager error',b'PhysX ABORT error']):
     (self.RUNTIME/'POISONED').write_text(text[-5000:].decode(errors='replace'));raise RuntimeError('Poisoned physics context; rebuild required')
    if self.capture:
     allocated=sum(p.stat().st_blocks*512 for p in self.out.rglob('*') if p.is_file());self.report['peak_staging_allocated_bytes']=max(allocated,self.report.get('peak_staging_allocated_bytes',0))
    st=os.statvfs('/root/autodl-tmp')
    if st.f_bavail*st.f_frsize<5*2**30:raise RuntimeError('Data disk below 5 GiB; preserve attempt and hold')
   info={}
   for s,ro in self.robots.items():
    info[self.rm.process_name(ro.arm_name)]={'position':self.targets[s].tolist(),'velocity':[0.]*7};info[self.rm.process_name(ro.gripper_name)]={'position':[self.grips[s]]*2,'velocity':[0.,0.]}
   self.env.step([ICL061MetaControl(info)]);nextstep=capture_step(self.frames,.004,30)
   if getattr(self,'fast_substeps',False):
    n=nextstep-self.step;sim=self.env.sim.unwrapped;sim.scene.write_data_to_sim()
    for _ in range(n):sim.sim.step(render=False);sim._sim_step_counter+=1;self.step+=1
    sim.scene.update(dt=n*.004);sim.episode_length_buf+=n;sim.common_step_counter+=n
   else:
    while self.step<nextstep:self.env.sim_step(render=False);self.step+=1
   timing['physics']=time.perf_counter()-started;sample_started=time.perf_counter()
   for label in self.rigid:
    pos,_=self.pose(label)
    if not np.isfinite(pos).all() or pos[2]<.745:raise RuntimeError('Dropped or nonfinite object '+label)
   if self.held is not None:
    label,side,offset=self.held;hp,hr=self.hand(side);drift=float(np.linalg.norm(hr.T@(self.pose(label)[0]-hp)-offset))
    peak=self.report.setdefault('held_drift_peak_m',{})
    peak[label]=max(peak.get(label,0.),drift)
    # A small change inside the fingers is not a task-semantic failure.
    # Keep a gross-loss abort; independently judge the released final bin state.
    if drift>.06:raise RuntimeError('Held object slipped '+label+': '+str(drift))
   self.env.sim.sim.forward()
   timing['physics_checks_forward']=time.perf_counter()-sample_started;render_started=time.perf_counter()
   if self.capture:
    self.modalities.set_context(frame=self.frames,phase=phase,step=self.step,timestamp=self.step*.004,absolute_step=int(self.env.sim.sim.current_time_step_index),targets={s:self.targets[s].tolist() for s in self.robots},gripper_targets={s:[self.grips[s]]*2 for s in self.robots})
    render=self.env.render
    try:
     for i,rec in enumerate(self.rec.values()):
      if i:self.env.render=lambda:None
      rec.capture(force=True)
    finally:self.env.render=render
    timing['five_camera_capture']=time.perf_counter()-render_started;trace_started=time.perf_counter()
    self.trace.write(json.dumps(self.trace_state(phase))+'\n');timing['trace']=time.perf_counter()-trace_started
   if getattr(self,'record_diagnostic',False):
    self.diagnostic_rows.append({'phase':phase,'targets':{s:self.targets[s].tolist() for s in self.robots},'grips':dict(self.grips),'held':None if self.held is None else [self.held[0],self.held[1],self.held[2].tolist()]});self.diagnostic_samples.append(self.trace_state(phase))
   if self.capture:
    for key,value in timing.items():self.report.setdefault('capture_profile_wall_s',{}).setdefault(key,0.);self.report['capture_profile_wall_s'][key]+=value
   self.frames+=1
   if self.frames%30==0:
    print('ICL030_TICK',self.frames,phase,flush=True);(self.RUNTIME/'heartbeat.json').write_text(json.dumps({'pid':os.getpid(),'time':time.time(),'frame':self.frames,'phase':phase,'capture':self.capture,'attempt':str(getattr(self,'out',''))}))
 def run_path(self,s,path,phase,duration=None,settle=True):
  if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics','')))
  points=np.vstack([np.asarray(self.rm.get_joint(self.robots[s])[0]),np.asarray(path['position'])]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(points,axis=0))/getattr(self,'joint_velocity_limits',np.full(7,1.8)),axis=1))];ticks=max(2,int(np.ceil(max(times[-1],duration or 0)*30)))
  for t in np.linspace(0,times[-1],ticks):self.targets[s]=np.array([np.interp(t,times,points[:,j]) for j in range(7)]);self.tick(phase)
  if settle:
   contact=any(key in phase for key in ('tighten_','ratchet_reset','preorient'))
   tolerance=getattr(self,'home_settle_tolerance_rad',.025) if 'home' in phase else getattr(self,'path_settle_tolerance_rad',.05)
   if any(part in phase for part in ('_approach','_descend','_lift')):tolerance=.05
   for _ in range(6 if contact else 18):
    self.tick(phase+'_settle')
    if np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-points[-1]))<tolerance:break
 def move(self,s,p,rot,phase,tcp=True,duration=None):
  p=np.asarray(p);goal=p-rot@np.array([0,0,self.r['tcp_offset_m']]) if tcp else p;q=Rotation.from_matrix(rot).as_quat();planner=self.rm.planner[self.robots[s].robot_name];path=planner.plan_path(self.rm.get_joint(self.robots[s])[0],goal.tolist()+[q[3],*q[:3]],self.robots[s].entity_origin_pose);self.run_path(s,path,phase,duration)
  err=float(np.linalg.norm(self.hand(s)[0]-goal));print('ICL030_MOVE',phase,s,err,flush=True)
  if err>.02:
   self.tick(phase+'_tracking_feedback',4);err=float(np.linalg.norm(self.hand(s)[0]-goal))
  self.report.setdefault('move_tracking',[]).append({'phase':phase,'position_error_m':err,'frame':self.frames})
  if err>(.07 if phase.endswith('_retreat') else .035):raise RuntimeError('Tracking error '+phase+': '+str(err))
 def local(self,s,goal,rot,phase,duration=.12):
  from contact_kinematics import ContactKinematics
  import yaml
  if not hasattr(self,'fk'):self.fk=ContactKinematics(yaml.safe_load((self.RUNTIME/'franka_curobo.yml').read_text())['robot_cfg']['kinematics']['urdf_path'])
  seed=np.asarray(self.rm.get_joint(self.robots[s])[0]);path,q=self.contact_plan(s,seed,np.asarray(goal),rot);self.run_path(s,path,phase,duration,settle=False)
 def contact_plan(self,s,seed,goal,rotation):
  planner=self.rm.planner[self.robots[s].robot_name];base=np.asarray(self.robots[s].entity_origin_pose);path={'status':'Fail'};reason=None
  try:
   q=self.fk.solve(seed,goal,rotation,base);path=planner.plan_joint(seed,q)
  except RuntimeError as exc:reason=str(exc)
  if path['status']!='Success':
   quat=Rotation.from_matrix(rotation).as_quat();candidate=planner.plan_path(seed,np.r_[goal,quat[3],quat[:3]].tolist(),self.robots[s].entity_origin_pose)
   if candidate['status']=='Success':
    points=np.asarray(candidate['position']);q=points[-1];p,r=self.fk.fk(q,base)
    if np.linalg.norm(p-goal)<=.008 and Rotation.from_matrix(r@rotation.T).magnitude()<=.06:
     path=candidate;self.report.setdefault('contact_branch_recovery',[]).append({'frame':self.frames,'arm':s,'max_joint_delta':float(np.max(np.abs(points-np.asarray(seed)))),'reason':reason or 'collision rejection of first IK goal'})
  if path['status']!='Success':raise RuntimeError('No collision-checked continuous contact plan: '+str({'ik_reason':reason,'goal':np.asarray(goal).tolist(),'seed':np.asarray(seed).tolist(),'diagnostics':path.get('diagnostics',getattr(planner,'last_joint_plan_diagnostics',None))}))
  return path,np.asarray(path['position'])[-1]
 def line_hand(self,s,goal,rot,phase,speed=.15):
  start=self.hand(s)[0];goal=np.asarray(goal);n=max(1,int(np.ceil(np.linalg.norm(goal-start)/.012)))
  for i in range(1,n+1):self.local(s,start+(goal-start)*i/n,rot,phase,duration=max(1/30,np.linalg.norm(goal-start)/n/speed))
  self.tick(phase+'_settle',3)
 def begin(self,out):
  from icl061_modalities import VIDEO_FILES
  from storage_tuning import TunedModalities as ICL061Modalities
  from shared_runtime.tiled_video_capture import RGBVideoRecorder
  from franka_config import save_task_bundle
  from omegaconf import OmegaConf
  class Recorder(RGBVideoRecorder):
   def warmup(self,**kwargs):
    self.discard=True
    try:super().warmup(**kwargs)
    finally:self.discard=False
    assert self._writer is None and self._frame_count==1
   def _append_primary_frame(self,frame):
    if not getattr(self,'discard',False):super()._append_primary_frame(frame)
  self.out=Path(out);self.out.mkdir(exist_ok=False);save_task_bundle(self.out,self.bundle)
  for name,data in [('effective_scene.json',self.effective),('layout.json',self.layout),('bbox_local.json',{k:[a.tolist() for a in v] for k,v in self.bounds.items()})]:(self.out/name).write_text(json.dumps(data,indent=2))
  (self.out/'native_config_used.yml').write_text(OmegaConf.to_yaml(self.cfg));(self.out/'scene_config_used.yml').write_text(__import__('yaml').safe_dump(self.layout));(self.out/'code_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.TASK/'code').glob('*.py')},indent=2))
  (self.out/'source').mkdir()
  for source in (self.TASK/'code').glob('*.py'):(self.out/'source'/source.name).write_bytes(source.read_bytes())
  self.report={'task':'ICL030_classify_objects_bins','source_episode':self.effective['source_episode'],'delivery_relative':self.effective['delivery_relative'],'status':'recording','accepted':False,'robot_task_success':False,'posthoc_speedup_used':False,'unpaired_warmup_discarded_at_capture':True,'duration_limit_s':59.9,'duration_target_s':59.9,'physical_clock_limit_s':59.9,'slow_transition_per_source_workflow':False,'home_joint_positions':{s:q.tolist() for s,q in self.home.items()},'source_layout_sha256':self.effective['original_layout_sha256'],'hardware_sha256':self.common['_sha256'],'object_pose_commands_after_recording_start':0,'grasp_attachment_constraints':0,'motion_policy':'robot joint/gripper targets only; source visual meshes, analytic basket walls and pen hull contacts preserved'}
  self.modalities=ICL061Modalities(self.out,self.env,self.robots,self.rm,self.common,fps=30,chunk_frames=16);self.rec={}
  warmup_step=int(self.env.sim.sim.current_time_step_index)
  warmup_joints={s:np.asarray(self.rm.get_joint(ro)[0]).copy() for s,ro in self.robots.items()}
  for name,filename in VIDEO_FILES.items():
   rec=Recorder(self.env,self.out/filename,camera_name=name,fps=30,every_steps=1,episode_writer=self.modalities);self.rec[name]=rec;rec.warmup(render_frames=10 if len(self.rec)==1 else 1,advance_physics=lambda **kwargs:None)
  assert int(self.env.sim.sim.current_time_step_index)==warmup_step,'Renderer warmup advanced physics'
  joint_delta=max(float(np.max(np.abs(np.asarray(self.rm.get_joint(ro)[0])-warmup_joints[s]))) for s,ro in self.robots.items())
  assert joint_delta<1e-8,('Renderer warmup changed robot state',joint_delta)
  self.report['renderer_warmup']={'physics_steps':0,'max_joint_delta_rad':joint_delta,'policy':'Render only after source reset settling; preserve qualified initial physics state'}
  self.modalities.arm_after_warmup();self.frames=0;self.step=0;self.report['physics_execution']='250Hz native implicit PD; held-target submissions per camera frame' if getattr(self,'fast_substeps',False) else 'native per-physics-step submission';self.report['timeline_origin_sim_step']=int(self.env.sim.sim.current_time_step_index);self.recording_started_perf=time.perf_counter();self.capture=True;self.trace=(self.out/'task_trace.jsonl').open('x',buffering=131072);self.save()
 def finish(self,error=None):
  self.capture=False;self.trace.close()
  for rec in self.rec.values():rec.close()
  self.report['collection_wall_s']=time.perf_counter()-self.recording_started_perf
  self.report['ik_profile']={'calls':getattr(self.fk,'solve_calls',0),'wall_s':getattr(self.fk,'solve_wall_s',0.)} if hasattr(self,'fk') else {}
  self.report.update(status='failed' if error else 'candidate',error=error,frames=self.frames,video_duration_s=self.frames/30,modalities=self.modalities.close(expected_frames=self.frames));self.save()
  (self.RUNTIME/'heartbeat.json').write_text(json.dumps({'pid':os.getpid(),'time':time.time(),'frame':self.frames,'phase':'closed_error' if error else 'closed_candidate','capture':False,'attempt':str(self.out)}))
