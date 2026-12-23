import json,os,time,hashlib,copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom
from icl061_control import ICL061MetaControl
from icl061_synchronization import capture_step
class Control:
 def __init__(self,g):
  self.__dict__.update({k:g[k] for k in ('env','rm','robots','home','targets','grips','rigid','geometry','common','r','stage','layout','cfg','effective','TASK','RUNTIME','bundle')})
  self.frames=0;self.step=0;self.capture=False;self.report={};self.bounds={};bb=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
  for label,obj in {**self.rigid,**self.geometry}.items():
   if label and (label.startswith('nut') or label.startswith('bolt')):
    box=bb.ComputeUntransformedBound(self.stage.GetPrimAtPath(obj.usd_prim_path)).ComputeAlignedRange();self.bounds[label]=(np.array(box.GetMin()),np.array(box.GetMax()))
  self.log_offset=(self.RUNTIME/'worker.log').stat().st_size
  probe=self.RUNTIME/'held_target_probe.json';self.fast_substeps=probe.is_file() and json.loads(probe.read_text()).get('passed',False)
 def save(self):
  if hasattr(self,'out'):(self.out/'result.json').write_text(json.dumps(self.report,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
 def pose(self,label):
  p,q=({**self.rigid,**self.geometry}[label]).get_world_pose();q=np.asarray(q);return np.asarray(p),Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
 def hand(self,s):
  p=np.asarray(self.rm.get_real_endpose(self.robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat(p[[4,5,6,3]]).as_matrix()
 def box(self,label):
  lo,hi=self.bounds[label];p,r=self.pose(label);cs=np.array([[a,b,c] for a in (lo[0],hi[0]) for b in (lo[1],hi[1]) for c in (lo[2],hi[2])])@r.T+p;return cs.min(0),cs.max(0)
 def metric(self,i):
  nut='nut'+str(i);bolt='bolt'+str(i);np_,nr=self.pose(nut);bp,br=self.pose(bolt);nb=self.box(nut);bb=self.box(bolt)
  return {'nut':nut,'bolt':bolt,'position':np_.tolist(),'rotation':nr.tolist(),'bolt_position':bp.tolist(),'bolt_rotation':br.tolist(),'nut_bbox':[a.tolist() for a in nb],'bolt_bbox':[a.tolist() for a in bb],'xy_m':float(np.linalg.norm(np_[:2]-bp[:2])),'axis_deg':float(np.degrees(np.arccos(np.clip(nr[2,2],-1,1)))),'depth_m':float(bb[1][2]-nb[0][2])}
 def tick(self,phase,n=1):
  for _ in range(n):
   stop=self.RUNTIME/'STOP_CAPTURE'
   if self.capture and stop.exists():
    reason=stop.read_text();stop.unlink();raise RuntimeError('Controlled capture stop: '+reason)
   if (self.capture and self.frames>=int(self.report.get('physical_clock_limit_s',80)*30)) or (getattr(self,'diagnostic_mode',False) and self.frames>=3600):raise RuntimeError('Complete-episode physical clock limit reached')
   if self.frames%30==0:
    with (self.RUNTIME/'worker.log').open('rb') as worker_log:
     if os.fstat(worker_log.fileno()).st_size<self.log_offset:self.log_offset=0
     worker_log.seek(self.log_offset);text=worker_log.read();self.log_offset=worker_log.tell()
    if any(x in text for x in [b'PhysX Internal CUDA error',b'Cuda context manager error',b'PhysX ABORT error']):
     (self.RUNTIME/'POISONED').write_text(text[-5000:].decode(errors='replace'));raise RuntimeError('Poisoned physics context; rebuild required')
    if self.capture:
     allocated=sum(p.stat().st_blocks*512 for p in self.out.rglob('*') if p.is_file());self.report['peak_staging_allocated_bytes']=max(allocated,self.report.get('peak_staging_allocated_bytes',0))
    st=os.statvfs('/data0')
    if st.f_bavail*st.f_frsize<5*2**30:raise RuntimeError('Data disk below 5 GiB; preserve attempt and hold')
   frame_timer=time.perf_counter() if self.capture else None
   info={}
   for s,ro in self.robots.items():
    info[self.rm.process_name(ro.arm_name)]={'position':self.targets[s].tolist(),'velocity':[0.]*7};info[self.rm.process_name(ro.gripper_name)]={'position':[self.grips[s]]*2,'velocity':[0.,0.]}
   if getattr(self,'record_motion_history',False):
    if not hasattr(self,'motion_history'):self.motion_history={s:[] for s in self.robots}
    for s in self.robots:self.motion_history[s].append(np.asarray(self.targets[s]).copy())
   self.env.step([ICL061MetaControl(info)]);nextstep=capture_step(self.frames,.004,30)
   if self.capture:targets_done=time.perf_counter()
   if getattr(self,'fast_substeps',False):
    n=nextstep-self.step;sim=self.env.sim.unwrapped;sim.scene.write_data_to_sim()
    for _ in range(n):sim.sim.step(render=False);sim._sim_step_counter+=1;self.step+=1
    sim.scene.update(dt=n*.004);sim.episode_length_buf+=n;sim.common_step_counter+=n
   else:
    while self.step<nextstep:self.env.sim_step(render=False);self.step+=1
   if self.capture:physics_done=time.perf_counter()
   self.env.sim.sim.forward()
   if self.capture:forward_done=time.perf_counter()
   if getattr(self,'diagnostic_mode',False):
    if self.frames%30==0:self.env.render()
    self.diagnostic_trace.write(json.dumps({'frame_idx':self.frames,'timestamp':self.step*.004,'phase':phase,'pairs':[self.metric(i) for i in range(3)],'target':np.concatenate([np.r_[self.targets[s],self.grips[s],self.grips[s]] for s in ('left','right')]).tolist()})+'\n')
   if self.capture:
    self.modalities.set_context(frame=self.frames,phase=phase,step=self.step,timestamp=self.step*.004,absolute_step=int(self.env.sim.sim.current_time_step_index),targets={s:self.targets[s].tolist() for s in self.robots},gripper_targets={s:[self.grips[s]]*2 for s in self.robots})
    render=self.env.render
    try:
     for i,rec in enumerate(self.rec.values()):
      if i:self.env.render=lambda:None
      rec.capture(force=True)
    finally:self.env.render=render
    cameras_done=time.perf_counter()
    self.trace.write(json.dumps({'frame_idx':self.frames,'timestamp':self.step*.004,'step':self.step,'phase':phase,'pairs':[self.metric(i) for i in range(3)]})+'\n')
    for key,elapsed in (('target_submission_s',targets_done-frame_timer),('physics_substeps_s',physics_done-targets_done),('physics_forward_s',forward_done-physics_done),('render_read_encode_modalities_s',cameras_done-forward_done),('task_trace_s',time.perf_counter()-cameras_done)):
     self.capture_phase_wall_s[key]=self.capture_phase_wall_s.get(key,0.)+elapsed
   self.frames+=1
   if self.frames%30==0:
    print('ICL014_TICK',self.frames,phase,flush=True);(self.RUNTIME/'heartbeat.json').write_text(json.dumps({'pid':os.getpid(),'time':time.time(),'frame':self.frames,'phase':phase,'capture':self.capture,'attempt':str(getattr(self,'out',''))}))
 def run_path(self,s,path,phase,duration=None,settle=True):
  if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics','')))
  points=np.vstack([np.asarray(self.rm.get_joint(self.robots[s])[0]),np.asarray(path['position'])]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(points,axis=0))/getattr(self,'joint_velocity_limits',np.full(7,1.8)),axis=1))];ticks=max(2,int(np.ceil(max(times[-1],duration or 0)*30)))
  for t in np.linspace(0,times[-1],ticks):self.targets[s]=np.array([np.interp(t,times,points[:,j]) for j in range(7)]);self.tick(phase)
  if settle:
   contact=any(key in phase for key in ('tighten_','ratchet_reset','preorient'))
   tolerance=.025 if 'home' in phase else .05
   for _ in range(6 if contact else 18):
    self.tick(phase+'_settle')
    if np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-points[-1]))<tolerance:break
 def move(self,s,p,rot,phase,tcp=True,duration=None):
  p=np.asarray(p);goal=p-rot@np.array([0,0,self.r['tcp_offset_m']]) if tcp else p;q=Rotation.from_matrix(rot).as_quat();planner=self.rm.planner[self.robots[s].robot_name];path=planner.plan_path(self.rm.get_joint(self.robots[s])[0],goal.tolist()+[q[3],*q[:3]],self.robots[s].entity_origin_pose);self.run_path(s,path,phase,duration)
  err=float(np.linalg.norm(self.hand(s)[0]-goal));print('ICL014_MOVE',phase,s,err,flush=True)
  if err>.02:
   self.tick(phase+'_tracking_feedback',4);err=float(np.linalg.norm(self.hand(s)[0]-goal))
  self.report.setdefault('move_tracking',[]).append({'phase':phase,'position_error_m':err,'frame':self.frames})
  if err>.035:raise RuntimeError('Tracking error '+phase+': '+str(err))
 def local(self,s,goal,rot,phase,duration=.12):
  from contact_kinematics import ContactKinematics
  import yaml
  if not hasattr(self,'fk'):self.fk=ContactKinematics(yaml.safe_load((self.RUNTIME/'franka_curobo.yml').read_text())['robot_cfg']['kinematics']['urdf_path'])
  seed=np.asarray(self.rm.get_joint(self.robots[s])[0])
  previous_phase=self.__dict__.get('_local_phase_context');self._local_phase_context=phase
  try:path,q=self.contact_plan(s,seed,np.asarray(goal),rot)
  except RuntimeError:
   self.report.setdefault('local_motion_failure_context',[]).append({'frame':self.frames,'phase':phase,'arm':s,'goal_hand_position':np.asarray(goal).tolist(),'measured_hand_position':self.hand(s)[0].tolist(),'seed':seed.tolist()});raise
  finally:
   if previous_phase is None:self.__dict__.pop('_local_phase_context',None)
   else:self._local_phase_context=previous_phase
  self.run_path(s,path,phase,duration,settle=False)
 def contact_plan(self,s,seed,goal,rotation):
  planner=self.rm.planner[self.robots[s].robot_name];base=np.asarray(self.robots[s].entity_origin_pose);path={'status':'Fail'};reason=None;q=None;joint_diagnostics=None;fallback_rejection=None
  try:
   q=self.fk.solve(seed,goal,rotation,base);path=planner.plan_joint(seed,q)
   if path['status']!='Success':joint_diagnostics=path.get('diagnostics',getattr(planner,'last_joint_plan_diagnostics',None))
  except RuntimeError as exc:reason=str(exc)
  if path['status']!='Success':
   quat=Rotation.from_matrix(rotation).as_quat();candidate=planner.plan_path(seed,np.r_[goal,quat[3],quat[:3]].tolist(),self.robots[s].entity_origin_pose)
   if candidate['status']=='Success':
    points=np.asarray(candidate['position']);q=points[-1];p,r=self.fk.fk(q,base)
    phase=getattr(self,'_local_phase_context','');position_tolerance=.005 if phase.endswith('_descend') else .003
    branch_allowed=np.max(np.abs(points-np.asarray(seed)))<=.65
    if not branch_allowed and hasattr(self,'assess_contact_branch'):branch_allowed=self.assess_contact_branch(s,seed,goal,rotation,candidate)
    if branch_allowed and np.linalg.norm(p-goal)<=position_tolerance and Rotation.from_matrix(r@rotation.T).magnitude()<=.025:
     path=candidate;self.report.setdefault('contact_branch_recovery',[]).append({'frame':self.frames,'arm':s,'max_joint_delta':float(np.max(np.abs(points-np.asarray(seed)))),'phase':phase,'position_error_m':float(np.linalg.norm(p-goal)),'position_tolerance_m':position_tolerance,'reason':reason or 'collision rejection of first IK goal'})
    else:fallback_rejection={'max_joint_excursion_rad':float(np.max(np.abs(points-np.asarray(seed)))),'position_error_m':float(np.linalg.norm(p-goal)),'rotation_error_rad':float(Rotation.from_matrix(r@rotation.T).magnitude())}
  if path['status']!='Success':
   detail={'frame':self.frames,'arm':s,'seed':np.asarray(seed).tolist(),'goal_hand_position':np.asarray(goal).tolist(),'goal_rotation':np.asarray(rotation).tolist(),'ik_error':reason,'joint_plan_diagnostics':joint_diagnostics,'pose_plan_status':candidate.get('status'),'pose_plan_diagnostics':candidate.get('diagnostics'),'pose_plan_rejection':fallback_rejection}
   self.report.setdefault('contact_plan_failures',[]).append(detail)
   raise RuntimeError('No collision-checked continuous contact plan: '+json.dumps(detail,default=str))
  return path,np.asarray(path['position'])[-1]
 def line_hand(self,s,goal,rot,phase,speed=.15):
  start=self.hand(s)[0];goal=np.asarray(goal);n=max(1,int(np.ceil(np.linalg.norm(goal-start)/.012)))
  for i in range(1,n+1):self.local(s,start+(goal-start)*i/n,rot,phase,duration=max(1/30,np.linalg.norm(goal-start)/n/speed))
  self.tick(phase+'_settle',3)
 def begin(self,out):
  from icl061_modalities import VIDEO_FILES
  import hotload
  ICL061Modalities=hotload.load('storage_tuning',self.TASK/'code/storage_tuning.py').TunedModalities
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
  isolation=json.loads((self.RUNTIME/'scene_isolation_audit.json').read_text())
  assert isolation['passed'] and isolation['delivery']==self.effective['delivery_relative']
  actual_bolts={str(p.GetPath()) for p in self.stage.GetPrimAtPath('/World/envs/env_0/geometry/factory_bolt').GetChildren()}
  assert actual_bolts==set(isolation['actual_bolt_paths']) and len(actual_bolts)==3
  self.out=Path(out);self.out.mkdir(exist_ok=False);save_task_bundle(self.out,self.bundle)
  (self.out/'scene_isolation_audit.json').write_text(json.dumps(isolation,indent=2))
  for name,data in [('effective_scene.json',self.effective),('layout.json',self.layout),('bbox_local.json',{k:[a.tolist() for a in v] for k,v in self.bounds.items()})]:(self.out/name).write_text(json.dumps(data,indent=2))
  (self.out/'native_config_used.yml').write_text(OmegaConf.to_yaml(self.cfg));(self.out/'scene_config_used.yml').write_text(__import__('yaml').safe_dump(self.layout));code_bytes={p.name:p.read_bytes() for p in (self.TASK/'code').glob('*.py')};(self.out/'code_sha256.json').write_text(json.dumps({name:hashlib.sha256(raw).hexdigest() for name,raw in code_bytes.items()},indent=2))
  (self.out/'source').mkdir()
  import tarfile,io
  archive_path=self.out/'source/code.tar.gz'
  with tarfile.open(archive_path,'w:gz') as archive:
   for name,raw in sorted(code_bytes.items()):
    info=tarfile.TarInfo(name);info.size=len(raw);info.mode=0o644;archive.addfile(info,io.BytesIO(raw))
  with tarfile.open(archive_path) as archive:
   assert {member.name:hashlib.sha256(archive.extractfile(member).read()).hexdigest() for member in archive if member.isfile()}=={name:hashlib.sha256(raw).hexdigest() for name,raw in code_bytes.items()}

  self.report={'task':'ICL014_fasten_screws','source_episode':self.effective['source_episode'],'delivery_relative':self.effective['delivery_relative'],'status':'recording','accepted':False,'robot_task_success':False,'posthoc_speedup_used':False,'duration_limit_s':120,'duration_target_s':80,'physical_clock_limit_s':120,'slow_transition_per_source_workflow':True,'home_joint_positions':{s:q.tolist() for s,q in self.home.items()},'source_layout_sha256':self.effective['original_layout_sha256'],'hardware_sha256':self.common['_sha256'],'object_pose_commands_after_recording_start':0,'grasp_attachment_constraints':0,'motion_policy':'robot joint/gripper targets only; native nut and bolt collision geometry unchanged'}
  self.capture_phase_wall_s={}
  self.modalities=ICL061Modalities(self.out,self.env,self.robots,self.rm,self.common,fps=30,chunk_frames=16);self.rec={}
  for name,filename in VIDEO_FILES.items():
   rec=Recorder(self.env,self.out/filename,camera_name=name,fps=30,every_steps=1,episode_writer=self.modalities);self.rec[name]=rec;rec.warmup(render_frames=10 if len(self.rec)==1 else 1)
  self.modalities.arm_after_warmup();self.frames=0;self.step=0;self.report['physics_execution']='250Hz native implicit PD; held-target submissions per camera frame' if getattr(self,'fast_substeps',False) else 'native per-physics-step submission';self.report['timeline_origin_sim_step']=int(self.env.sim.sim.current_time_step_index);self.recording_started_perf=time.perf_counter();self.capture=True;self.trace=(self.out/'task_trace.jsonl').open('x',buffering=131072);self.save()
 def finish(self,error=None):
  self.capture=False;self.trace.close()
  for rec in self.rec.values():rec.close()
  self.report['collection_wall_s']=time.perf_counter()-self.recording_started_perf
  self.report['capture_phase_wall_s']=dict(self.capture_phase_wall_s)
  self.report['ik_profile']={'calls':getattr(self.fk,'solve_calls',0),'wall_s':getattr(self.fk,'solve_wall_s',0.)} if hasattr(self,'fk') else {}
  self.report.update(status='failed' if error else 'candidate',error=error,frames=self.frames,video_duration_s=self.frames/30,modalities=self.modalities.close(expected_frames=self.frames));self.save()
  (self.RUNTIME/'heartbeat.json').write_text(json.dumps({'pid':os.getpid(),'time':time.time(),'frame':self.frames,'phase':'closed_error' if error else 'closed_candidate','capture':False,'attempt':str(self.out)}))
