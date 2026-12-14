"""Physical measured-state controls; simulation and planner persist across attempts."""
import json,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from icl061_control import ICL061MetaControl
from icl061_synchronization import capture_step
class PilotControl:
 def __init__(self,g):
  self.__dict__.update({k:g[k] for k in ('env','rm','robots','home','targets','grips','rigid','fixture','common','r','stage','cab','block','layout','cfg','effective','TASK','RUNTIME','bundle')})
  self.frames=0;self.step=0;self.origin=int(self.env.sim.sim.current_time_step_index);self.rec={};self.modalities=None;self.report={};self.timers={};self.capture=False
 def check_physics_health(self):
  log=self.RUNTIME/'worker_batch.log'
  if log.exists():
   with log.open('rb') as stream:
    stream.seek(getattr(self,'health_log_offset',0));data=stream.read();self.health_log_offset=stream.tell()
   for marker in (b'PhysX Internal CUDA error',b'Cuda context manager error',b'PhysX ABORT error'):
    if marker in data:raise RuntimeError('Physics context failed: '+marker.decode())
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
   if self.frames%30==0:self.check_physics_health()
   if self.capture and self.frames>=1500:raise RuntimeError('Direct collection exceeded 50 seconds at 30 FPS')
   t_physics=time.monotonic()
   info={}
   for s,ro in self.robots.items():
    info[self.rm.process_name(ro.arm_name)]={'position':self.targets[s].tolist(),'velocity':[0.]*7}
    info[self.rm.process_name(ro.gripper_name)]={'position':[self.grips[s]]*2,'velocity':[0.,0.]}
   self.env.step([ICL061MetaControl(info)])
   nextstep=capture_step(self.frames,self.env.dt,30)
   while self.step<nextstep:self.env.sim_step(render=False);self.step+=1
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
  contact=phase in ('handle_engage','pull_drawer','clear_handle','cube_descend','cube_lift','push_closed')
  joint_speed=1.0 if contact else 1.25
  points=np.asarray(path['position']);points=np.vstack([self.rm.get_joint(self.robots[s])[0],points]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(points,axis=0)),axis=1)/joint_speed)]
  dur=max(float(times[-1]),duration or .2);ticks=max(2,int(np.ceil(dur*30)))
  for t in np.linspace(0,float(times[-1]),ticks):
   self.targets[s]=np.array([np.interp(t,times,points[:,j]) for j in range(7)]);self.tick(phase)
  contact=phase in ('handle_engage','pull_drawer','clear_handle','cube_descend','cube_lift','push_closed')
  for _ in range(5 if contact else 24):
   self.tick(phase+'_settle')
   if not contact and np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-points[-1]))<.008:break
 def move(self,s,p,rot,phase,tcp=True,duration=None):
  p=np.asarray(p,dtype=float);rot=np.asarray(rot);goal=p-rot@np.array([0,0,self.r['tcp_offset_m']]) if tcp else p
  q=Rotation.from_matrix(rot).as_quat();planner=self.rm.planner[self.robots[s].robot_name]
  t=time.monotonic();path=planner.plan_path(self.rm.get_joint(self.robots[s])[0],goal.tolist()+[q[3],*q[:3]],self.robots[s].entity_origin_pose)
  self.report.setdefault('plans',[]).append({'phase':phase,'arm':s,'status':path['status'],'planning_s':time.monotonic()-t,'goal_hand':goal.tolist()});self.save()
  self.run_path(s,path,phase,duration)
  actual,_=self.hand(s);err=float(np.linalg.norm(actual-goal));print('MOVE_DONE',phase,s,err,actual,flush=True)
  if err>.025:raise RuntimeError('Tracking error '+phase+': '+str(err))
 def line(self,s,end,rot,phase,step=.015):
  p,hr=self.hand(s);start=p+hr@np.array([0,0,self.r['tcp_offset_m']]);end=np.asarray(end)
  for i in range(1,max(1,int(np.ceil(np.linalg.norm(end-start)/step)))+1):
   n=max(1,int(np.ceil(np.linalg.norm(end-start)/step)));self.move(s,start+(end-start)*i/n,rot,phase,tcp=True,duration=.12)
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
  from icl061_modalities import ICL061Modalities,VIDEO_FILES
  from shared_runtime.tiled_video_capture import RGBVideoRecorder
  from franka_config import save_task_bundle
  import yaml,hashlib,shutil,os
  self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
  save_task_bundle(self.out,self.bundle)
  for name,x in [('layout.json',self.layout),('effective_scene.json',self.effective)]:
   (self.out/name).write_text(json.dumps(x,indent=2))
  (self.out/'native_config_used.yml').write_text(__import__('omegaconf').OmegaConf.to_yaml(self.cfg))
  used=json.loads(json.dumps(self.effective['runtime_source_scene_config']))
  used['robots']=self.common['robot'];used['cameras']=self.common['cameras'];used['table']={'size':self.common['table']['size_m'],'center':self.common['table']['center_m']};used['objects']['cabinet']=self.cab
  (self.out/'source_scene_config.yml').write_text(yaml.safe_dump(self.effective['source_scene_config'],sort_keys=False))
  (self.out/'scene_config_used.yml').write_text(yaml.safe_dump(used,sort_keys=False))
  (self.out/'source').mkdir()
  for src in (self.TASK/'code').glob('*.py'):shutil.copy2(src,self.out/'source'/src.name)
  (self.out/'code_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.TASK/'code').glob('*.py')},indent=2))
  from pxr import UsdGeom,UsdPhysics,Usd
  root=self.stage.GetPrimAtPath('/World/Fixture')
  actual={'cabinet_root_transform':np.asarray(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).tolist(),'cabinet_dof_names':self.fixture.dof_names,'initial_drawer_joints_m':np.asarray(self.fixture.get_joint_positions()).tolist(),'target_position_m':self.pose('target')[0].tolist(),'table':self.layout['Table'],'robot_bases':{s:list(self.robots[s].entity_origin_pose) for s in self.robots},'floor_colliders':[str(p.GetPath()) for p in Usd.PrimRange(root) if p.GetName()=='icl053_floor']}
  actual['cabinet_physical_pose']=[np.asarray(v).tolist() for v in self.fixture.get_world_pose()]
  (self.out/'actual_scene.json').write_text(json.dumps(actual,indent=2))
  __import__('shutil').copy2(self.TASK/'configs/collection_policy.json',self.out/'collection_policy.json')
  __import__('shutil').copy2(self.TASK/'configs/speed_policy.json',self.out/'speed_policy.json')
  self.report={'task':'ICL053_put_object_cabinet','source_episode':getattr(self,'source_case','clean/ICL053_episode_001'),'episode_id':getattr(self,'output_index',0),'robot':'franka','status':'recording','duration_limit_s':50,'video_variant':'direct_under_50s','slow_version_required':False,'posthoc_speedup_used':False,'robot_task_success':False,'accepted':False,'pid':os.getpid(),'source_layout_sha256':self.effective['source_layout_sha256'],'ignored_assets':['camera_stand/Image_0.png'],'motion_policy':'robot joint targets only during rollout; object and drawer move by physical contact'}
  self.modalities=ICL061Modalities(self.out,self.env,self.robots,self.rm,self.common,fps=30)
  self.rec={}
  for name,filename in VIDEO_FILES.items():
   rec=RGBVideoRecorder(self.env,self.out/filename,camera_name=name,fps=30,every_steps=1,episode_writer=self.modalities);self.rec[name]=rec;rec.warmup(render_frames=10 if len(self.rec)==1 else 1)
  self.trace_stream=(self.out/'task_trace.jsonl').open('x',buffering=131072)
  self.modalities.arm_after_warmup();self.frames=0;self.step=0;self.origin=int(self.env.sim.sim.current_time_step_index);self.capture=True
  self.report['timeline_origin_sim_step']=self.origin;self.timing={};self.save();self.record_started=time.monotonic()
 def finish_recording(self,evaluation=None,error=None):
  self.capture=False
  self.trace_stream.close()
  for rec in self.rec.values():rec.close()
  m=self.modalities.close(expected_frames=self.frames)
  self.report.update(status='completed' if evaluation and evaluation['passed'] else 'failed',evaluation=evaluation,error=error,frames=self.frames,video_duration_s=self.frames/30,robot_task_success=bool(evaluation and evaluation['passed']),accepted=False,modalities=m,recording_wall_s=time.monotonic()-self.record_started)
  self.save()
  from icl061_finalize import finalize
  finalize(self.out,self.frames)
  from validate_storage_v2 import validate_storage
  self.report['storage_validation']=validate_storage(self.out);self.save()
