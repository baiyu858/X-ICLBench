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
from contact_acceptance import CRITICAL_KINDS
from resource_policy import DATA_RUNTIME_FLOOR_BYTES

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
  self.step=0;self.frames=0;self.capture=False;self.report={};self.refs={};self.placement_joint_starts={};self.assignment=({'slot':'left','key':'right'} if self.pose('key')[0][0]>=self.pose('slot')[0][0] else {'slot':'right','key':'left'});self.workspace_sign=1 if self.assignment['key']=='right' else -1;self.state=PadlockState();self.bimanual=make_bimanual_state(self.acceptance);self.phase='idle';self.open_released=False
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
  self.contact_probe=g.get('contact_probe');self.performance={};self.physics_trace=None;self.original_sim_step=self.env.sim_step;self.origin=int(self.env.sim.sim.current_time_step_index)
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
  empty_return=self.bimanual.completed and self.phase.startswith(('retreat_','home_'))
  if self.contact_probe and (empty_return or self.step%self.recipe.get('contact_sample_stride',8)==0):self.contact_probe.sample()
  if self.contact_probe:
   if self.contact_probe.errors:raise RuntimeError('Contact observer error: '+str(self.contact_probe.errors))
   for row in self.contact_probe.rows.values():
    if row.get('last_step',0)>=self.origin and row['kind'] in CRITICAL_KINDS and row.get('max_impulse_Ns',0)>1e-7:
     raise RuntimeError('Actual unintended robot contact: '+str(row))
  if self.bimanual.completed and self.phase.startswith(('retreat_','home_')) and self.contact_probe:
   for row in self.contact_probe.rows.values():
    if row['phase']!=self.phase or row.get('last_step',0)<self.origin:continue
    if row['kind']=='inter_arm' and row['max_impulse_Ns']>1e-7:raise RuntimeError('Actual interarm contact during empty return: '+str(row))
    if row['kind']!='same_arm':continue
    pair={row['actor0'].rsplit('/',1)[-1],row['actor1'].rsplit('/',1)[-1]}
    if pair=={'panda_link2','panda_link5'} and row['max_impulse_Ns']>1e-7:raise RuntimeError('Actual forearm self contact during empty return: '+str(row))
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
  if self.bimanual.completed:
   for label,value in obs.items():
    if label in getattr(self,'released_labels',set()):continue
    if value['position_drift_m']>.030 or value['angle_drift_deg']>45.:
     self.report.setdefault('post_unlock_hold_losses',[]).append(dict(phase=self.phase,label=label,step=self.step,observation=value))
     raise RuntimeError('Post-unlock object lost before commanded release '+label)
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
 def wait_for_recording_resource_headroom(self,phase,proof,guard):
  # A projected shortfall at a frame boundary need not lose the prefix.
  # With no new frames or physics steps, allow existing writers to drain.
  def projected_only(snapshot):
   return (snapshot['errors']==['system_free_after_pending_below5GiB']
           and snapshot['resources']['system']['available_bytes']>=5*2**30)
  if not self.capture or not projected_only(proof):return proof
  deadline=time.monotonic()+270.
  initial_frames=self.frames
  initial_step=int(self.env.sim.sim.current_time_step_index)
  event=dict(frame=initial_frames,phase=phase,physics_step=self.step,
             began=time.time(),checks=[],status='waiting')
  self.report.setdefault('recording_resource_pauses',[]).append(event)
  while not proof['passed'] and projected_only(proof):
   event['checks'].append(dict(time=time.time(),system_available_bytes=proof['resources']['system']['available_bytes'],
                               system_pending_bytes=proof['system_pending_bytes']))
   remaining=deadline-time.monotonic()
   if remaining<=0:break
   (self.RUNTIME/'heartbeat.json').write_text(json.dumps(dict(
    pid=os.getpid(),time=time.time(),frame=self.frames,phase=phase,capture=True,source=self.source_case,
    waiting_for_recording_resource=True,resource_errors=proof['errors'])))
   print('ICL013_RECORDING_RESOURCE_PAUSE',self.frames,phase,proof['errors'],flush=True)
   time.sleep(min(45.,remaining))
   if self.frames!=initial_frames or int(self.env.sim.sim.current_time_step_index)!=initial_step:
    raise RuntimeError('Recording frame or physics advanced during resource pause')
   proof=guard()
  event.update(status='resumed' if proof['passed'] else 'ended_with_hold',
               ended=time.time(),errors=proof['errors'])
  return proof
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
    import shutil
    def runtime_guard():
     free=shutil.disk_usage(self.out.parent).free
     errors=[] if free>=DATA_RUNTIME_FLOOR_BYTES else ['Recording disk space below the runtime floor']
     return dict(passed=not errors,errors=errors,free_bytes=free)
    resource_proof=runtime_guard()
    if not resource_proof['passed']:resource_proof=self.wait_for_recording_resource_headroom(phase,resource_proof,runtime_guard)
    if not resource_proof['passed']:raise RuntimeError('Resource protection hold: '+str(resource_proof['errors']))
   info={}
   for s,ro in self.robots.items():
    info[self.rm.process_name(ro.arm_name)]={'position':self.targets[s].tolist(),'velocity':[0.]*7}
    info[self.rm.process_name(ro.gripper_name)]={'position':[self.grips[s]]*2,'velocity':[0.,0.]}
   self.env.step([ICL061MetaControl(info)])
   step=capture_step(self.frames,.004,30)
   while self.step<step:self.env.sim_step(render=False);self.step+=1
   if getattr(self,'probe_physics',False) and not self.capture:
    self.env.sim.sim.forward()
    if (self.recipe.get('slot_return_offset_xy_by_source_m',{}).get(self.source_case) is not None
        and phase.startswith(('return_above_slot','place_slot','release_slot','retreat_slot','home_','final_stable'))):
     from shared_runtime.lerobot_storage import encode_depth_uint16_mm
     wrist='cam_'+self.assignment['slot']+'_wrist';manager=self.env.camera_manager
     index=list(manager.camera_names[0]).index(wrist)
     absolute=int(self.env.sim.sim.current_time_step_index)
     self.env.render()
     payload=self.env.capture_manager.step(env_ids=[0],cam_ids=[index])[0]
     encoded=encode_depth_uint16_mm(payload['distance_to_image_plane'][0]['data'])
     count=int(np.count_nonzero(encoded))
     assert int(self.env.sim.sim.current_time_step_index)==absolute
     result=self.report.setdefault('slot_post_release_depth_qualification',dict(camera=wrist,frames_checked=0,minimum_valid_pixels=640*480,unchanged_physics_tick=True,no_media_writes=True))
     result['frames_checked']+=1;result['minimum_valid_pixels']=min(result['minimum_valid_pixels'],count)
     if encoded.shape!=(480,640) or not count:
      raise RuntimeError(f'Source post-unlock wrist depth occlusion {wrist} frame {self.frames} {phase}')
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
      began=time.perf_counter()
      try:rec.capture(force=True)
      except ValueError as exc:
       # The shared recorder validates all tiled depths before appending
       # any video. Re-render once at the same physics tick if a wrist
       # depth read failed before the first shared writer could append.
       retries=self.report.setdefault('same_tick_wrist_depth_retries',[])
       if not (i==0 and str(exc) in ('cam_right_wrist: empty or invalid 640x480 depth',
                                     'cam_left_wrist: empty or invalid 640x480 depth')
               and not self.modalities.callbacks and self.modalities.frames==self.frames
               and rec._frame_count==self.frames+1 and len(retries)<3):raise
       absolute=int(self.env.sim.sim.current_time_step_index)
       self.modalities.depths.clear()
       retry=dict(frame=self.frames,phase=phase,absolute_step=absolute,initial_error=str(exc),passed=False)
       retries.append(retry)
       rec.capture(force=True)
       if int(self.env.sim.sim.current_time_step_index)!=absolute:raise RuntimeError('Depth retry advanced physics')
       retry['passed']=True
      finally:self.add_time('camera_capture_'+str(i)+'_s',time.perf_counter()-began)
    finally:
     self.env.render=original
     self.add_time('all_media_s',time.perf_counter()-media_began)
   self.frames+=1
 def key_pickup_path_clearance(self,s,path,check_carried=False,relative_pose=None):
  from interarm_geometry import sweep,proximal_arm_sweep,forearm_self_sweep,carried_key_sweep
  if path.get('status')!='Success':return dict(passed=False,native_status=path.get('status'))
  checks=dict(interarm=sweep(self,s,path),proximal=proximal_arm_sweep(self,s,path),forearm_self=forearm_self_sweep(self,s,path))
  margin=float(self.recipe.get('key_pickup_proximal_margin_by_source_m',{}).get(self.source_case,.003));assert .001<=margin<=.003
  checks['proximal']=dict(checks['proximal'],passed=checks['proximal']['minimum_proximal_collider_box_axis_gap_m']>=margin,required_gap_m=margin,nominal_auxiliary_gap_m=.003)
  pairs=self.recipe.get('diagnosed_self_pairs_by_source',{}).get(self.source_case,{}).get(s,[])
  if pairs:
   from diagnosed_self_pair_screen import screen
   checks['diagnosed_self_pairs']=screen(self,s,path,pairs)
  if check_carried:checks['carried_key']=carried_key_sweep(self,s,path,relative_pose=relative_pose)
  return dict(passed=all(value['passed'] for value in checks.values()),checks=checks,native_collision_checked=True)
 def run_path(self,s,path,phase,duration=.2,speed=.8,settle_error=.012):
  if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
  pairs=self.recipe.get('diagnosed_self_pairs_by_source',{}).get(self.source_case,{}).get(s,[])
  if pairs:
   from diagnosed_self_pair_screen import screen
   clearance=screen(self,s,dict(status='Success',position=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(path['position'])])),pairs)
   self.report.setdefault('diagnosed_self_pair_executed_path_clearances',[]).append(dict(phase=phase,**clearance))
   if not clearance['passed']:raise RuntimeError('Refusing diagnosed nonadjacent self collision '+phase+': '+str(clearance))
  if self.bimanual.completed and phase.startswith(('return_above_','place_')):
   from interarm_geometry import distal_arm_sweep
   clearance=distal_arm_sweep(self,s,dict(status='Success',position=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(path['position'])])))
   self.report.setdefault('post_unlock_distal_path_clearances',[]).append(dict(phase=phase,**clearance))
   if not clearance['passed']:raise RuntimeError('Refusing post-unlock elbow/palm crossing '+phase+': '+str(clearance))
  if s==self.assignment['key'] and phase.startswith(('approach_key','descend_key','trial_lift_key','lift_key')):
   dense=dict(status='Success',position=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(path['position'])]))
   clearance=self.key_pickup_path_clearance(s,dense,check_carried='key' in self.refs or phase.startswith(('trial_lift_key','lift_key')))
   self.report.setdefault('key_pickup_executed_path_clearances',[]).append(dict(phase=phase,**clearance))
   if not clearance['passed']:raise RuntimeError('Refusing unsafe full key pickup path '+phase+': '+str(clearance))
  if self.bimanual.completed and phase.startswith(('return_above_key','place_key')):
   from interarm_geometry import forearm_self_sweep
   clearance=forearm_self_sweep(self,s,dict(status='Success',position=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(path['position'])])))
   self.report.setdefault('forearm_self_executed_path_previews',[]).append(dict(phase=phase,**clearance))
   if not clearance['passed']:raise RuntimeError('Refusing key placement into diagnosed forearm self collision: '+str(clearance))
  if self.bimanual.completed and phase.startswith(('retreat_','home_')):
   clearance=self.empty_return_clearance(s,path,allow_initial_exit=phase.endswith('_unfold') or phase in ['retreat_slot_empty_clearance','retreat_key_empty_clearance'])
   self.report.setdefault('empty_return_path_clearances',[]).append(dict(phase=phase,**clearance))
   if not clearance['passed']:raise RuntimeError('Refusing unsafe empty-hand return '+phase+': '+str(clearance))
  q=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(path['position'])]);ts=np.r_[0,np.cumsum(np.max(np.abs(np.diff(q,axis=0)),axis=1)/speed)];dur=max(duration,float(ts[-1]));count=max(2,math.ceil(dur*30))
  self.report.setdefault('path_execution_metrics',[]).append(dict(phase=phase,arm=s,path_points=len(q),joint_path_length_rad=float(ts[-1]*speed),joint_endpoint_delta_rad=float(np.max(np.abs(q[-1]-q[0]))),requested_duration_s=duration,executed_frames=count,speed_rad_s=speed))
  for t in np.linspace(0,ts[-1],count):
   self.targets[s]=np.array([np.interp(t,ts,q[:,j]) for j in range(7)]);self.tick(phase)
  for _ in range(20):
   self.tick(phase+'_settle')
   target=getattr(self,'active_object_goal',None)
   if target is not None and target['phase']==phase and phase in ['key_insert','key_turn_clockwise','key_withdraw']:
    actual_position,actual_rotation=self.pose(target['label']);pe=float(np.linalg.norm(actual_position-target['position']));ae=float(np.degrees(Rotation.from_matrix(actual_rotation@target['rotation'].T).magnitude()))
    if pe<.0012 and ae<2.:
     self.report.setdefault('actual_object_settle_exits',[]).append(dict(phase=phase,settle_frames=_+1,position_error_m=pe,angle_error_deg=ae,joint_command_error_rad=float(np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-q[-1]))),basis='Actual task object reached this segment target; all per-physics insertion/hold/core checks remain active'));break
   if np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-q[-1]))<settle_error:break
  error=float(np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-q[-1])))
  if error>self.gates['free_space_joint_tracking_error_rad']:raise RuntimeError(f'Joint tracking error {phase}: {error}')
 def plan(self,s,p,rot,seed=None):
  planner=self.rm.planner[self.robots[s].robot_name];seed=self.rm.get_joint(self.robots[s])[0] if seed is None else seed
  began=time.perf_counter()
  try:return planner.plan_path(seed,np.r_[p,quat(rot)].tolist(),self.robots[s].entity_origin_pose)
  finally:self.add_time('planner_path_s',time.perf_counter()-began)
 def pickup_lift_plan(self,s,p,rot,seed):
  hint=self.recipe.get('pickup_lift_joint_seed_by_source',{}).get(self.source_case,{}).get('key')
  if hint is None:return self.plan(s,p,rot,seed=seed)
  robot=self.robots[s];planner=self.rm.planner[robot.robot_name];hint=np.asarray(hint)
  began=time.perf_counter();ik=planner.solve_ik_to_joint(hint,np.r_[p,quat(rot)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
  if ik['status']!='Success' or np.max(np.abs(np.asarray(ik['joint_value'])-hint))>.35:return dict(status='Failure',diagnostics=dict(reason='Pickup lift left measured-source native branch hint'))
  began=time.perf_counter();path=planner.plan_joint(seed,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
  if path['status']=='Success':
   art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:];points=np.vstack([seed,np.asarray(path['position'])]);margin=float(np.minimum(points-limits[:,0],limits[:,1]-points).min())
   self.report.setdefault('source_pickup_lift_branch_previews',[]).append(dict(minimum_margin_rad=margin,native_collision_checked=True))
   required_margin=float(self.recipe.get('key_pickup_joint_margin_by_source_rad',{}).get(self.source_case,.02));assert .005<=required_margin<=.02
   if margin<required_margin:return dict(status='Failure',diagnostics=dict(reason='Pickup lift branch below source auxiliary margin',minimum_margin_rad=margin,required_margin_rad=required_margin))
  return path
 def source_key_stage_hint(self,height,branch):
  scoped=self.recipe.get('key_pickup_stage_joint_seeds_by_source',{}).get(self.source_case,{})
  if scoped.get('branch')!=branch:return None
  entry=scoped['joint_seeds_by_height_m'].get(f'{height:.3f}')
  return None if entry is None else np.asarray(entry,dtype=float)
 def source_key_stage_plan(self,s,goal,rot,live_joint,hint,phase,check_carried=False,relative_pose=None):
  self.fresh_source_key_stage_active=True
  try:return self._source_key_stage_plan(s,goal,rot,live_joint,hint,phase,check_carried,relative_pose)
  finally:self.fresh_source_key_stage_active=False
 def _source_key_stage_plan(self,s,goal,rot,live_joint,hint,phase,check_carried,relative_pose):
  robot=self.robots[s];planner=self.rm.planner[robot.robot_name];art=self.rm.robot_key[self.rm.robot_list.index(robot)]
  limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
  row=dict(phase=phase,live_joint=np.asarray(live_joint).tolist(),hint=hint.tolist())
  self.report.setdefault('source_key_stage_seed_checks',[]).append(row)
  def fail(reason):
   row.update(passed=False,error=reason);return dict(status='Failure',diagnostics=row)
  began=time.perf_counter();ik=planner.solve_ik_to_joint(hint,np.r_[goal,quat(rot)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
  row['native_ik_status']=ik['status']
  if ik['status']!='Success':return fail('Fresh native IK failed for stage hint')
  joint=np.asarray(ik['joint_value']);row.update(resolved_joint=joint.tolist(),hint_delta_rad=float(np.max(np.abs(joint-hint))),joint_jump_rad=float(np.max(np.abs(joint-live_joint))))
  if row['hint_delta_rad']>.15 or row['joint_jump_rad']>=.30:return fail('Fresh IK departed bounded pickup branch')
  began=time.perf_counter();path=planner.plan_joint(live_joint,joint);self.add_time('planner_joint_s',time.perf_counter()-began)
  if path['status']!='Success':return fail('Native joint path rejected pickup stage')
  points=np.vstack([live_joint,np.asarray(path['position'])]);row.update(maximum_path_excursion_rad=float(np.max(np.abs(points-live_joint))),minimum_margin_rad=float(np.minimum(points-limits[:,0],limits[:,1]-points).min()))
  if row['maximum_path_excursion_rad']>.35 or row['minimum_margin_rad']<.02:return fail('Pickup stage does not meet excursion or joint margin')
  row['clearance']=self.key_pickup_path_clearance(s,dict(status='Success',position=points),check_carried=check_carried,relative_pose=relative_pose)
  if not row['clearance']['passed']:return fail('Pickup stage does not meet clearance')
  row['passed']=True;return path
 def continuous_side_lift_plan(self,s,p,rot,seed):
  robot=self.robots[s];planner=self.rm.planner[robot.robot_name];began=time.perf_counter()
  ik=planner.solve_ik_to_joint(seed,np.r_[p,quat(rot)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
  if ik['status']!='Success':return dict(status='Failure',diagnostics=dict(reason='No native IK for continuous side-lock lift'))
  began=time.perf_counter()
  try:return planner.plan_joint(seed,ik['joint_value'])
  finally:self.add_time('planner_joint_s',time.perf_counter()-began)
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
  # Insertion/turn commands are already close to the measured hand. Avoid
  # approximate IK endpoint variation by correcting the measured pose directly.
  if getattr(self,'planning_phase','').startswith(('key_insert','key_turn_clockwise','key_withdraw')):
   hp,hr=self.hand(s);error=np.r_[np.asarray(p)-hp,Rotation.from_matrix(rot@hr.T).as_rotvec()]
   if np.linalg.norm(error[:3])<=.015 and np.linalg.norm(error[3:])<=math.radians(5.):
    art=self.rm.robot_key[self.rm.robot_list.index(robot)];jac=art.root_physx_view.get_jacobians().detach().cpu().numpy();idx=art.body_names.index(self.r['tcp_parent_link'])-int(jac.shape[1]==len(art.body_names)-1);j=jac[0,idx][:,robot.arm_joint_indices]
    dq=j.T@np.linalg.solve(j@j.T+np.eye(6)*.01**2,error);dq*=min(1.,.06/max(float(np.max(np.abs(dq))),1e-9))
    for scale in [1.,.5,.25]:
     path=checked_joint(seed+dq*scale,'measured_contact_pose_first')
     if path is not None:return path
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
  if phase.startswith('descend_'):
   label=phase.removeprefix('descend_').split('_',1)[0];limit=self.recipe.get('descent_refinement_iterations_by_source',{}).get(self.source_case,{}).get(label)
   if limit is not None:
    assert 1<=int(limit)<=15
    max_iterations=min(max_iterations,int(limit))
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
 def post_unlock_return_plan(self,s,goal,rot,phase,nominal):
  """Search finite native return routes before moving either held object."""
  from interarm_geometry import sweep
  from side_presentation import free_limit_exit
  robot=self.robots[s];planner=self.rm.planner[robot.robot_name];start=self.rm.get_joint(robot)[0].copy();home=self.home[s]
  art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
  attempts=[]
  def inspect(path,seed,name):
   row=dict(candidate=name,native_status=path.get('status'));attempts.append(row)
   if path.get('status')!='Success':return False
   points=np.vstack([seed,np.asarray(path['position'])]);margin=float(np.minimum(points-limits[:,0],limits[:,1]-points).min());row['joint_limit_margin_rad']=margin
   if margin<.005 and free_limit_exit(points,seed,limits,required=.005) is None:return False
   dense_path=dict(status='Success',position=points);clearance=sweep(self,s,dense_path);row['interarm_clearance']=clearance
   from interarm_geometry import proximal_arm_sweep,carried_key_sweep
   proximal=proximal_arm_sweep(self,s,dense_path);row['proximal_clearance']=proximal
   if not clearance['passed'] or not proximal['passed']:return False
   from interarm_geometry import distal_arm_sweep
   row['distal_arm_clearance']=distal_arm_sweep(self,s,dense_path)
   if not row['distal_arm_clearance']['passed']:return False
   from interarm_geometry import hand_collider_sweep
   row['hand_collider_clearance']=hand_collider_sweep(self,s,dense_path)
   if not row['hand_collider_clearance']['passed']:return False
   if s==self.assignment['key']:
    from interarm_geometry import forearm_self_sweep
    row['forearm_self_clearance']=forearm_self_sweep(self,s,dense_path)
    if not row['forearm_self_clearance']['passed']:return False
    key_clearance=carried_key_sweep(self,s,dense_path);row['carried_key_clearance']=key_clearance
    if not key_clearance['passed']:return False
    from interarm_geometry import opposite_held_lock_sweep
    lock_clearance=opposite_held_lock_sweep(self,s,dense_path);row['held_lock_clearance']=lock_clearance
    if not lock_clearance['passed']:return False
   return True
  def finish(path,name):
   self.report.setdefault('post_unlock_return_searches',[]).append(dict(phase=phase,selected=name,attempts=attempts))
   self.report.setdefault('interarm_executed_path_clearances',[]).append(dict(phase=phase,**attempts[-1]['interarm_clearance']))
   return path
  if s==self.assignment['key']:
   hint=self.recipe.get('key_return_joint_seed_by_source',{}).get(self.source_case)
   if hint is not None:
    hint=np.asarray(hint);began=time.perf_counter();ik=planner.solve_ik_to_joint(hint,np.r_[goal,quat(rot)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
    if ik['status']=='Success' and np.max(np.abs(np.asarray(ik['joint_value'])-hint))<=.35:
     began=time.perf_counter();hinted=planner.plan_joint(start,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
     if inspect(hinted,start,'source_complete_release_chain_hint'):return finish(hinted,'source_complete_release_chain_hint')
  if inspect(nominal,start,'nominal'):return finish(nominal,'nominal')
  seeds=[('current',start),('home',home),('blend_half',.5*(start+home)),('blend_near_current',.75*start+.25*home)]
  def alternate(seed,hp,hr,branch):
   began=time.perf_counter();ik=planner.solve_ik_to_joint(seed,np.r_[hp,quat(hr)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
   if ik['status']!='Success':return dict(status=ik['status'])
   began=time.perf_counter();path=planner.plan_joint(branch,np.asarray(ik['joint_value']));self.add_time('planner_joint_s',time.perf_counter()-began);return path
  for name,seed in seeds:
   path=alternate(seed,goal,rot,start)
   if inspect(path,start,'direct_'+name):return finish(path,'direct_'+name)
  hp,hr=self.hand(s);other='right' if s=='left' else 'left';away=hp-self.hand(other)[0];away[2]=0.
  away=away/max(float(np.linalg.norm(away)),1e-9)
  waypoints=[('outward',hp+.12*away),('up_outward',hp+.10*away+[0,0,.10]),('up',hp+[0,0,.14]),('wide_outward',hp+.20*away+[0,0,.05])]
  for waypoint_name,wp in waypoints:
   first=self.plan(s,wp,hr)
   if not inspect(first,start,waypoint_name+'_exit'):continue
   branch=np.asarray(first['position'])[-1]
   for name,seed in [('waypoint',branch),('home',home),('blend_half',.5*(branch+home))]:
    second=alternate(seed,goal,rot,branch)
    if not inspect(second,branch,waypoint_name+'_return_'+name):continue
    combined=dict(status='Success',position=np.vstack([start,np.asarray(first['position']),np.asarray(second['position'])]))
    if inspect(combined,start,waypoint_name+'_complete_'+name):return finish(combined,waypoint_name+'_complete_'+name)
  self.report.setdefault('post_unlock_return_searches',[]).append(dict(phase=phase,selected=None,attempts=attempts))
  raise RuntimeError('No interarm-safe native post-unlock return route '+phase)
 def move(self,s,p,rot,phase,tcp=True,duration=.3,planned_path=None):
  p=np.asarray(p);goal=p-rot@np.array([0,0,self.r['tcp_offset_m']]) if tcp else p
  if planned_path is None and phase=='lift_slot' and getattr(self,'side_grasp_active',False) and self.recipe.get('continuous_side_lift_by_source',{}).get(self.source_case,False):
   planned_path=self.continuous_side_lift_plan(s,goal,rot,self.rm.get_joint(self.robots[s])[0].copy())
  if planned_path is None and phase=='lift_key' and self.recipe.get('pickup_lift_joint_seed_by_source',{}).get(self.source_case,{}).get('key') is not None:
   planned_path=self.pickup_lift_plan(s,goal,rot,self.rm.get_joint(self.robots[s])[0].copy())
   if planned_path['status']=='Success':
    from interarm_geometry import sweep,proximal_arm_sweep,carried_key_sweep
    dense=dict(status='Success',position=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(planned_path['position'])]));checks=[sweep(self,s,dense),proximal_arm_sweep(self,s,dense),carried_key_sweep(self,s,dense)]
    pickup_proximal_margin=float(self.recipe.get('key_pickup_proximal_margin_by_source_m',{}).get(self.source_case,.003));assert .001<=pickup_proximal_margin<=.003
    checks[1]=dict(checks[1],passed=checks[1]['minimum_proximal_collider_box_axis_gap_m']>=pickup_proximal_margin,required_gap_m=pickup_proximal_margin,nominal_auxiliary_gap_m=.003)
    self.report.setdefault('source_pickup_lift_clearances',[]).append(checks)
    if not all(check['passed'] for check in checks):raise RuntimeError('Source pickup lift branch approaches opposite arm')
  if planned_path is None and phase in getattr(self,'side_key_branch_hints',{}):
   hint=np.asarray(self.side_key_branch_hints[phase]);planner=self.rm.planner[self.robots[s].robot_name];began=time.perf_counter();ik=planner.solve_ik_to_joint(hint,np.r_[goal,quat(rot)].tolist(),self.robots[s].entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
   if ik['status']!='Success' or np.max(np.abs(np.asarray(ik['joint_value'])-hint))>.35:raise RuntimeError('Measured side key free approach left qualified joint branch')
   began=time.perf_counter();planned_path=planner.plan_joint(self.rm.get_joint(self.robots[s])[0],ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
  local_withdraw=phase=='key_withdraw' and self.recipe.get('bounded_axial_withdrawal_by_source',{}).get(self.source_case,False)
  began=time.monotonic();seed_before=self.rm.get_joint(self.robots[s])[0].copy();hand_before=self.hand(s)[0].copy();self.planning_phase=phase;path=(self.contact_plan(s,goal,rot) if local_withdraw or phase.startswith(('key_insert','key_turn_clockwise')) else self.local_plan(s,goal,rot) if phase.startswith(('descend_','trial_lift_','place_','retreat_')) else self.plan(s,goal,rot)) if planned_path is None else planned_path
  if path['status']=='Success' and phase.startswith(('approach_key','descend_key','trial_lift_key','lift_key')) and self.recipe.get('forearm_self_clearance_by_source',{}).get(self.source_case,False):
   from interarm_geometry import forearm_self_sweep
   clearance=forearm_self_sweep(self,s,dict(status='Success',position=np.vstack([seed_before,np.asarray(path['position'])])))
   self.report.setdefault('forearm_self_executed_path_previews',[]).append(dict(phase=phase,**clearance))
   if not clearance['passed']:raise RuntimeError('Refusing key pickup route into diagnosed forearm self collision: '+str(clearance))
  if path['status']!='Success' and phase=='approach_slot_live' and getattr(self,'side_grasp_active',False):
   # The object may yaw during the free approach. Keep the attained branch
   # through fresh native IK rather than asking global Cartesian planning twice.
   policy=self.recipe['side_lock_grasp_policy'];planner=self.rm.planner[self.robots[s].robot_name];began_ik=time.perf_counter();ik=planner.solve_ik_to_joint(seed_before,np.r_[goal,quat(rot)].tolist(),self.robots[s].entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began_ik)
   recovery=dict(phase=phase,ik_status=ik['status'],original_status=path['status'])
   if ik['status']=='Success':
    jump=float(np.max(np.abs(np.asarray(ik['joint_value'])-seed_before)));recovery['joint_jump_rad']=jump
    if jump<=policy['grasp_native_joint_step_limit_rad']:
     began_joint=time.perf_counter();alternate=planner.plan_joint(seed_before,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began_joint);recovery['native_joint_status']=alternate['status']
     if alternate['status']=='Success' and np.max(np.abs(np.asarray(alternate['position'])-seed_before))<=policy['grasp_native_path_excursion_limit_rad']:
      from interarm_geometry import sweep
      recovery['interarm_clearance']=sweep(self,s,dict(status='Success',position=np.vstack([seed_before,np.asarray(alternate['position'])])))
      if recovery['interarm_clearance']['passed']:path=alternate
   self.report.setdefault('live_side_free_approach_recoveries',[]).append(recovery)
  if path['status']!='Success' and phase in ['park_lock_clearance','park_key_clearance']:
   # Free transport may need a redundant native IK branch even when the
   # Cartesian planner reports no path. Contact motions never enter this search.
   from interarm_geometry import sweep
   robot=self.robots[s];planner=self.rm.planner[robot.robot_name];art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:];recoveries=[]
   for seed_name,ik_seed in [('current',seed_before),('home',self.home[s]),('blend_half',.5*(seed_before+self.home[s]))]:
    tick=time.perf_counter();ik=planner.solve_ik_to_joint(ik_seed,np.r_[goal,quat(rot)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-tick);row=dict(seed=seed_name,ik_status=ik['status']);recoveries.append(row)
    if ik['status']!='Success':continue
    tick=time.perf_counter();candidate=planner.plan_joint(seed_before,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-tick);row['path_status']=candidate['status']
    if candidate['status']!='Success':continue
    points=np.vstack([seed_before,np.asarray(candidate['position'])]);row['joint_limit_margin_rad']=float(np.minimum(points-limits[:,0],limits[:,1]-points).min())
    if row['joint_limit_margin_rad']<.03:continue
    row['interarm_clearance']=sweep(self,s,dict(status='Success',position=points))
    if not row['interarm_clearance']['passed']:continue
    path=candidate;row['selected']=True;break
   self.report.setdefault('free_park_branch_recoveries',[]).append(dict(phase=phase,attempts=recoveries,passed=path['status']=='Success'))
  if self.bimanual.completed and phase.startswith('return_above_'):
   path=self.post_unlock_return_plan(s,goal,rot,phase,path)
  if path['status']=='Success' and phase in ['key_align_far','key_align']:
   from interarm_geometry import sweep,carried_key_sweep,forearm_self_sweep
   dense_path=dict(status='Success',position=np.vstack([seed_before,np.asarray(path['position'])]))
   clearance=sweep(self,s,dense_path);key_clearance=carried_key_sweep(self,s,dense_path,minimum_support_clearance_m=self.recipe.get('key_free_path_minimum_lift_by_source_m',{}).get(self.source_case))
   forearm=forearm_self_sweep(self,s,dense_path)
   if not clearance['passed'] or not key_clearance['passed'] or not forearm['passed']:
    rejected_clearance=dict(robot=clearance,carried_key=key_clearance,forearm=forearm)
    import side_presentation
    bp,br=self.pose('slot');preview=side_presentation.key_chain(self,bp,br)
    if not preview['passed']:raise RuntimeError('Actual key free approach blocked by holder arm: '+str(preview))
    self.side_key_branch_hints=preview['key_branch_hints'];hint=np.asarray(self.side_key_branch_hints[phase]);planner=self.rm.planner[self.robots[s].robot_name]
    began=time.perf_counter();ik=planner.solve_ik_to_joint(hint,np.r_[goal,quat(rot)].tolist(),self.robots[s].entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
    if ik['status']!='Success' or np.max(np.abs(np.asarray(ik['joint_value'])-hint))>.35:raise RuntimeError('Clear free-approach branch lost during actual goal refresh')
    began=time.perf_counter();path=planner.plan_joint(self.rm.get_joint(self.robots[s])[0],ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
    dense_path=dict(status='Success',position=np.vstack([seed_before,np.asarray(path['position'])]));clearance=sweep(self,s,dense_path);key_clearance=carried_key_sweep(self,s,dense_path,minimum_support_clearance_m=self.recipe.get('key_free_path_minimum_lift_by_source_m',{}).get(self.source_case))
    forearm=forearm_self_sweep(self,s,dense_path)
    if not clearance['passed'] or not key_clearance['passed'] or not forearm['passed']:raise RuntimeError('Refusing actual free-approach collision: '+str(dict(robot=clearance,key=key_clearance,forearm=forearm)))
    self.report.setdefault('interarm_free_approach_reselections',[]).append(dict(rejected=rejected_clearance,preview=preview,actual_clearance=clearance,actual_key_clearance=key_clearance))
   self.report.setdefault('interarm_executed_path_clearances',[]).append(dict(phase=phase,**clearance))
   self.report.setdefault('carried_key_executed_path_clearances',[]).append(dict(phase=phase,**key_clearance))
   self.report.setdefault('forearm_self_executed_path_previews',[]).append(dict(phase=phase,**forearm))
  if path['status']=='Success' and phase.startswith(('key_insert','key_turn_clockwise','key_withdraw')):
   from interarm_geometry import proximal_arm_sweep,forearm_self_sweep
   forearm=forearm_self_sweep(self,s,dict(status='Success',position=np.vstack([seed_before,np.asarray(path['position'])])))
   self.report.setdefault('forearm_self_executed_path_previews',[]).append(dict(phase=phase,**forearm))
   if not forearm['passed']:raise RuntimeError('Refusing contact motion into diagnosed forearm self collision: '+str(forearm))
   proximal=proximal_arm_sweep(self,s,dict(status='Success',position=np.vstack([seed_before,np.asarray(path['position'])])))
   if not proximal['passed']:raise RuntimeError('Refusing contact motion into opposite proximal arm: '+str(proximal))
   self.report.setdefault('proximal_contact_path_clearances',[]).append(dict(phase=phase,**proximal))
  if path['status']=='Success' and self.source_case=='clean/episode032' and phase=='key_align' and phase in getattr(self,'side_key_branch_hints',{}):
   from interarm_geometry import sweep
   clearance=sweep(self,s,path)
   if not clearance['passed']:raise RuntimeError('Refusing source032 key correction sweep into other arm: '+str(clearance))
   self.report.setdefault('interarm_executed_path_clearances',[]).append(dict(phase=phase,**clearance))
  if path['status']!='Success' and phase.startswith('trial_lift_'):
   previous=getattr(self,'last_descent',{}).get(s)
   if previous is not None and np.linalg.norm(previous['hand_before']-goal)<.015:
    self.report.setdefault('reversed_descent_trial_lifts',[]).append(dict(phase=phase,original_planner_diagnostics=path.get('diagnostics'),goal_difference_m=float(np.linalg.norm(previous['hand_before']-goal))))
    path=dict(status='Success',position=previous['positions'][::-1].copy())
  if path['status']=='Success' and phase.startswith('descend_'):
   if not hasattr(self,'last_descent'):self.last_descent={}
   self.last_descent[s]=dict(positions=np.vstack([seed_before,np.asarray(path['position'])]),hand_before=hand_before)
  if path['status']=='Success' and phase.startswith('place_') and self.bimanual.completed:
   from interarm_geometry import sweep,proximal_arm_sweep,carried_key_sweep
   points=np.vstack([seed_before,np.asarray(path['position'])]);dense_path=dict(status='Success',position=points);placement=dict(phase=phase,maximum_joint_excursion_rad=float(np.max(np.abs(points-seed_before))))
   placement['interarm_clearance']=sweep(self,s,dense_path);placement['proximal_clearance']=proximal_arm_sweep(self,s,dense_path)
   if s==self.assignment['key']:
    from interarm_geometry import forearm_self_sweep
    placement['forearm_self_clearance']=forearm_self_sweep(self,s,dense_path)
    placement['carried_key_clearance']=carried_key_sweep(self,s,dense_path)
    from interarm_geometry import opposite_held_lock_sweep
    placement['held_lock_clearance']=opposite_held_lock_sweep(self,s,dense_path)
   placement['passed']=placement['maximum_joint_excursion_rad']<=.35 and all(item['passed'] for name,item in placement.items() if name.endswith('_clearance'))
   self.report.setdefault('measured_placement_route_previews',[]).append(placement)
   if not placement['passed']:path=dict(status='Failure',diagnostics=dict(reason='Refused opposite-arm/key collision or global detour in short post-unlock placement',evidence=placement))
  if path['status']=='Success' and phase.startswith('place_'):
   if not hasattr(self,'placement_joint_starts'):self.placement_joint_starts={}
   self.placement_joint_starts.setdefault(s,[]).append(seed_before.copy())
  self.report.setdefault('plans',[]).append(dict(phase=phase,arm=s,status=path['status'],planning_s=time.monotonic()-began))
  if phase.startswith('position_lock_for_insertion'):
   speed=self.recipe.get('operation_presentation_speed_by_source',{}).get(self.source_case,self.recipe.get('free_motion_speed_rad_s',.8))
  else:
   speed=self.recipe.get('free_motion_speed_rad_s',.8) if phase.startswith(('return_above_','retreat_','park_key_clearance')) else self.recipe.get('clear_approach_lift_speed_rad_s',.8) if phase.startswith(('approach_','lift_')) else .8
  phase_speed=self.recipe.get('phase_speed_by_source',{}).get(self.source_case,{}).get(phase)
  if phase_speed is not None:
   speed=float(phase_speed)
   if not math.isfinite(speed) or speed<=0.:raise RuntimeError('Invalid source phase speed '+phase)
  self.run_path(s,path,phase,duration=duration,speed=speed,settle_error=.003 if phase.startswith(('key_insert','key_turn_clockwise','key_withdraw')) else .012)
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
  if phase=='key_withdraw' and self.bimanual.completed and self.state.opened:
   kp,kr=self.pose('key');bp,br=self.pose('slot');geometric=relative_key_measurement(kp,quat(kr),bp,quat(br),key_tip_z=float(self.key_bbox[:,2].min()))
   if geometric['depth_m']<=-.020:
    contact=False
    self.report.setdefault('withdrawn_free_space_tracking',[]).append(dict(position_error_m=error,angle_error_deg=angle,actual_key_tip_outside_hole_m=-geometric['depth_m'],basis='Measured unlock complete and actual key tip>=20mm outside hole; original free-space tracking gates apply; insertion/turn and withdrawal before exit retain contact gates'))
  if error>(.015 if contact else self.gates['free_space_cartesian_tracking_error_m']) or angle>(5 if contact else self.gates['free_space_rotation_tracking_error_deg']):raise RuntimeError(f'Cartesian tracking {phase}: {error}m/{angle}deg')
  if self.source_case=='clean/episode032' and phase in getattr(self,'side_key_branch_hints',{}):
   anchor=self.rm.get_joint(self.robots[s])[0].tolist();self.side_key_branch_hints[phase]=anchor
   self.report.setdefault('side_key_branch_reanchors',[]).append(dict(phase=phase,measured_joint_anchor=anchor,basis='After successful measured move; next feedback IK is seeded from actual current branch'))
 def bounded_axial_withdrawal(self):
  if not self.bimanual.completed or not self.state.opened:
   raise RuntimeError('Axial withdrawal requires measured completed unlock')
  side=self.assignment['key'];_,held_rotation=self.pose('key')
  history=self.report.setdefault('bounded_axial_withdrawal',[])
  def measured():
   kp,kr=self.pose('key');bp,br=self.pose('slot')
   m=relative_key_measurement(kp,quat(kr),bp,quat(br),key_tip_z=float(self.key_bbox[:,2].min()))
   if not np.isfinite([m['depth_m'],m['radial_error_m'],m['axis_error_deg']]).all():
    raise RuntimeError('Nonfinite axial withdrawal geometry')
   return kp,bp,br,m
  for index in range(32):
   kp,bp,br,before=measured();depth=before['depth_m']
   if depth<=-.039:return
   if (depth>-.020 and (before['radial_error_m']>.004 or before['axis_error_deg']>7.)):
    raise RuntimeError('Axial withdrawal left the measured keyhole corridor')
   target=max(-.040,depth-.004)
   at_depth,_=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=depth)
   at_target,_=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=target)
   key_pos=kp+(at_target-at_depth)
   relp,relr=self.relative(side,'key');handrot=held_rotation@relr.T;handpos=key_pos-handrot@relp
   self.active_object_goal=dict(label='key',phase='key_withdraw',position=key_pos,rotation=held_rotation)
   self.move(side,handpos,handrot,'key_withdraw',tcp=False,duration=.12)
   _,_,_,after=measured();actual=after['depth_m']
   history.append(dict(index=index,depth_before_m=depth,target_depth_m=target,depth_after_m=actual))
   if actual<=-.039:return
   if depth-actual<.00025:raise RuntimeError('Insufficient measured axial withdrawal progress')
  raise RuntimeError('Bounded axial withdrawal did not reach free space in 32 segments')
 def object_goal(self,label,p,rot,phase,duration=.4):
  s=self.assignment[label];feedback=phase in ['key_align_far','key_align','key_insert','key_turn_clockwise','key_withdraw'];position_bias=getattr(self,'contact_position_bias',{}).get(label,np.zeros(3)).copy() if feedback else np.zeros(3)
  for correction in range(3 if feedback else 1):
   relp,relr=self.relative(s,label) if feedback or (self.bimanual.completed and phase.startswith(('return_above_','place_'))) else self.refs[label];handrot=rot@relr.T;handpos=np.asarray(p)-handrot@relp
   self.active_object_goal=dict(label=label,phase=phase,position=np.asarray(p).copy(),rotation=np.asarray(rot).copy())
   self.move(s,handpos+position_bias,handrot,phase,tcp=False,duration=duration if correction==0 else .12)
   ap,ar=self.pose(label);pe=float(np.linalg.norm(ap-p));ae=float(np.degrees(Rotation.from_matrix(ar@rot.T).magnitude()))
   # Translation feedback must not integrate an angular-only residual.
   # The source still independently requires <=7deg axis error and real unlock.
   if pe<(.020 if phase=='key_align_far' else .0012) and ae<(5. if phase=='key_align_far' else 2.):break
   if feedback and pe>=.0012 and correction<2:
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
  for module_name in ['key_control','side_presentation','interarm_geometry','paired_pickup_parking','contact_acceptance']:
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
  from capture_depth_recovery import approved_priority
  if depth_priority:=approved_priority(self.TASK,self.source_case):
   preferred=depth_priority['camera']
   self.rec={preferred:self.rec[preferred],**self.rec}
   self.report['same_render_depth_priority_camera']=preferred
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
  close_failures=[]
  def close_output(name,close):
   try:close()
   except Exception as exc:close_failures.append(dict(writer=name,error=repr(exc)))
  for name,r in self.rec.items():close_output(name,r.close)
  close_output('modalities',lambda:self.modalities.close(expected_frames=self.frames,abort=bool(error)))
  if close_failures:
   self.report['writer_close_failures']=close_failures
   if not error:error='Recording writer close failed: '+str(close_failures)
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
  def key_readiness(trial_tool,approach,branch):
   planner=self.rm.planner[self.robots[s].robot_name];robot=self.robots[s];art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:];points=np.asarray(approach['position']);minimum=float(np.min(np.minimum(points-limits[:,0],limits[:,1]-points)));predicted=points[-1].copy();steps=[]
   required_margin=float(self.recipe.get('key_pickup_joint_margin_by_source_rad',{}).get(self.source_case,.02));assert .005<=required_margin<=.02
   if minimum<required_margin:return dict(passed=False,error='Approach key joint margin below auxiliary floor',minimum_margin_rad=minimum,required_margin_rad=required_margin,steps=steps)
   paired=self.key_pickup_path_clearance(s,dict(status='Success',position=np.vstack([start_joint,points])))
   if not paired['passed']:return dict(passed=False,error='Approach key paired-arm or self collision',paired_clearance=paired,steps=steps)
   virtual_relative=(trial_tool.T@(p-grasp)+np.array([0.,0.,self.r['tcp_offset_m']]),trial_tool.T@rot)
   check_forearm=self.recipe.get('forearm_self_clearance_by_source',{}).get(self.source_case,False)
   if check_forearm:
    from interarm_geometry import forearm_self_sweep
    clearance=forearm_self_sweep(self,s,dict(status='Success',position=np.vstack([start_joint,points])))
    if not clearance['passed']:return dict(passed=False,error='Approach key forearm self collision',forearm_clearance=clearance,steps=steps)
   for height in [.072,.054,.036,.018,0.,.025,.19]:
    goal=grasp+np.array([0.,0.,height])-trial_tool@np.array([0.,0.,self.r['tcp_offset_m']])
    stage_hint=self.source_key_stage_hint(height,branch)
    if height==.19:path=self.pickup_lift_plan(s,goal,trial_tool,predicted)
    elif stage_hint is not None:path=self.source_key_stage_plan(s,goal,trial_tool,predicted,stage_hint,'preview_'+str(height),check_carried=height==.025,relative_pose=virtual_relative)
    else:
     began=time.perf_counter();ik=planner.solve_ik_to_joint(predicted,np.r_[goal,quat(trial_tool)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began);path=dict(status='Failure')
     if ik['status']=='Success' and np.max(np.abs(np.asarray(ik['joint_value'])-predicted))<.30:
      began=time.perf_counter();path=planner.plan_joint(predicted,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
      if path['status']=='Success' and np.max(np.abs(np.asarray(path['position'])-predicted))>.35:path=dict(status='Failure')
    item=dict(height_m=height,status=path['status']);steps.append(item)
    if path['status']!='Success':return dict(passed=False,error='Incomplete native key descent/lift chain',minimum_margin_rad=minimum,steps=steps)
    points=np.asarray(path['position']);current=float(np.min(np.minimum(points-limits[:,0],limits[:,1]-points)));minimum=min(minimum,current);item['joint_margin_rad']=current
    item['paired_clearance']=self.key_pickup_path_clearance(s,dict(status='Success',position=np.vstack([predicted,points])),check_carried=height in [.025,.19],relative_pose=virtual_relative)
    if not item['paired_clearance']['passed']:return dict(passed=False,error='Key descent/lift paired-arm or self collision',minimum_margin_rad=minimum,steps=steps)
    if check_forearm:
     item['forearm_clearance']=forearm_self_sweep(self,s,dict(status='Success',position=np.vstack([predicted,points])))
     if not item['forearm_clearance']['passed']:return dict(passed=False,error='Key descent/lift forearm self collision',minimum_margin_rad=minimum,steps=steps)
    if current<required_margin:return dict(passed=False,error='Key descent/lift margin below auxiliary floor',minimum_margin_rad=minimum,required_margin_rad=required_margin,steps=steps)
    predicted=points[-1].copy()
   return dict(passed=True,minimum_margin_rad=minimum,steps=steps)
  for branch in [1.,-1.]:
   trial_tool=topdown(rot[:,1]*branch)
   yaw_delta=float(self.recipe.get('key_jaw_yaw_by_source_deg',{}).get(self.source_case,0.)) if label=='key' else 0.
   if yaw_delta:trial_tool=Rotation.from_euler('z',yaw_delta,degrees=True).as_matrix()@trial_tool
   if label=='slot':trial_tool=Rotation.from_rotvec(-up_sign*math.radians(grasp_policy.get('wrist_back_tilt_deg',self.recipe.get('upright_lock_wrist_back_tilt_deg',self.recipe.get('lock_wrist_back_tilt_deg',0.)) if rot[2,2]>.95 else self.recipe.get('lock_wrist_back_tilt_deg',0.)))*trial_tool[:,1]).as_matrix()@trial_tool
   goal=grasp+[0,0,.09]-trial_tool@np.array([0,0,self.r['tcp_offset_m']]);hint=self.recipe.get('grasp_joint_seed_by_source',{}).get(self.source_case,{}).get(label,{}).get(str(branch))
   if hint is None:trial_path=self.plan(s,goal,trial_tool)
   else:
    planner=self.rm.planner[self.robots[s].robot_name];began=time.perf_counter();ik=planner.solve_ik_to_joint(np.asarray(hint),np.r_[goal,quat(trial_tool)].tolist(),self.robots[s].entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began);trial_path=dict(status='Failure')
    if ik['status']=='Success' and np.max(np.abs(np.asarray(ik['joint_value'])-hint))<=.35:
     began=time.perf_counter();trial_path=planner.plan_joint(start_joint,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
   cost=None
   if trial_path['status']=='Success' and label=='key':
    readiness=key_readiness(trial_tool,trial_path,branch)
    self.report.setdefault('key_grasp_chain_previews',[]).append(dict(branch=branch,seed_kind='native_approach',**readiness))
    if not readiness['passed']:
     planner=self.rm.planner[self.robots[s].robot_name];began=time.perf_counter();ik=planner.solve_ik_to_joint(self.home[s],np.r_[goal,quat(trial_tool)].tolist(),self.robots[s].entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began);trial_path=dict(status='Failure')
     if ik['status']=='Success':
      began=time.perf_counter();alternate=planner.plan_joint(start_joint,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
      if alternate['status']=='Success':
       readiness=key_readiness(trial_tool,alternate,branch);self.report.setdefault('key_grasp_chain_previews',[]).append(dict(branch=branch,seed_kind='home_seeded_native_ik',**readiness))
       if readiness['passed']:trial_path=alternate
   if trial_path['status']=='Success':
    points=np.vstack([start_joint,np.asarray(trial_path['position'])]);cost=float(np.max(np.abs(np.diff(points,axis=0)),axis=1).sum());feasible.append((cost,trial_tool,trial_path,branch))
   candidates.append(dict(branch=branch,status=trial_path['status'],joint_path_length_rad=cost))
  required_branch=self.recipe.get('grasp_branch_by_source',{}).get(self.source_case,{}).get(label)
  if required_branch is not None:feasible=[item for item in feasible if item[3]==required_branch]
  if not feasible:raise RuntimeError('No feasible grasp approach '+label+': '+str(candidates))
  cost,tool,planned,selected_branch=min(feasible,key=lambda item:item[0]);self.report.setdefault('selected_grasp_branches',{})[label]=selected_branch
  self.report.setdefault('selected_grasp_approach_seeds',{})[label]=dict(branch=float(selected_branch),joint_seed=np.asarray(planned['position'])[-1].tolist(),hand_goal=(grasp+np.array([0.,0.,.09])-tool@np.array([0.,0.,self.r['tcp_offset_m']])).tolist(),hand_rotation=tool.tolist(),basis='Actual native approach selected for subsequent real grasp; seed is for fresh IK, never direct replay')
  self.report.setdefault('grasp_approach_branches',{})[label]=candidates
  relative_tool=rot.T@tool
  def attained_key_stage(height):
   stage_hint=self.source_key_stage_hint(height,selected_branch) if label=='key' else None
   if stage_hint is None:return None
   tcp_goal=grasp+[0,0,height];hand_goal=tcp_goal-tool@np.array([0,0,self.r['tcp_offset_m']]);live=self.rm.get_joint(self.robots[s])[0].copy()
   path=self.source_key_stage_plan(s,hand_goal,tool,live,stage_hint,'actual_'+str(height),check_carried=height==.025)
   split=self.recipe.get('key_pickup_split_stage_by_source',{}).get(self.source_case,{})
   if path['status']!='Success' and label=='key' and abs(float(height)-split.get('target_height_m',-1.))<1e-7:
    rejection=path['diagnostics'];jump=rejection.get('joint_jump_rad',0.)
    if (rejection.get('error')=='Fresh IK departed bounded pickup branch'
        and .30<=jump<=.325 and rejection.get('hint_delta_rad',1.)<=.01
        and split.get('prior_height_m')==.072 and split['target_height_m']==.054):
     mid_height=.063;mid_tcp=grasp+[0,0,mid_height];mid_hand=mid_tcp-tool@np.array([0,0,self.r['tcp_offset_m']])
     mid_hint=.5*(live+np.asarray(rejection['resolved_joint']))
     mid=self.source_key_stage_plan(s,mid_hand,tool,live,mid_hint,'split_0.063')
     step=dict(phase='descend_key',target_height_m=float(height),split_height_m=mid_height,
               unsplit_jump_rad=jump,midpoint_passed=mid['status']=='Success')
     self.report.setdefault('key_pickup_stage_splits',[]).append(step)
     if mid['status']=='Success':
      self.move(s,mid_tcp,tool,'descend_key_split',duration=.15,planned_path=mid)
      attained=self.rm.get_joint(self.robots[s])[0].copy()
      path=self.source_key_stage_plan(s,hand_goal,tool,attained,stage_hint,'actual_'+str(height))
      step['remaining_segment_passed']=path['status']=='Success'
   if path['status']!='Success':raise RuntimeError('Source key stage could not reproduce bounded native preview: '+str(path['diagnostics']))
   return path
  self.move(s,grasp+[0,0,.09],tool,'approach_'+label,planned_path=planned)
  for t in np.linspace(.09,0,6)[1:]:
   if label=='slot':
    live_position,live_rotation=self.pose(label);grasp=live_position+live_rotation@offset;tool=live_rotation@relative_tool;self.report.setdefault('live_upright_grasp_updates',[]).append(dict(height_m=float(t),object_position=live_position.tolist(),object_rotation=live_rotation.tolist()))
   self.move(s,grasp+[0,0,t],tool,'descend_'+label+('_final' if t==0 else ''),duration=.15,planned_path=attained_key_stage(t))
  for v in np.linspace(.04,0,12):self.grips[s]=float(v);self.tick('close_'+label)
  self.tick('grasp_dwell_'+label,12);before=self.pose(label)[0].copy();self.trial_lift_start_z=getattr(self,'trial_lift_start_z',{});self.trial_lift_start_z[label]=float(before[2])
  if label=='slot':
   closed_hand,closed_rotation=self.hand(s);self.report['attained_upright_lift_start']=dict(hand_position=closed_hand.tolist(),hand_rotation=closed_rotation.tolist(),basis='Native attained contact frame; lift from actual closed hand, no return to obsolete source target');self.move(s,closed_hand+[0,0,self.recipe.get('trial_lift_command_m',.025)],closed_rotation,'trial_lift_'+label,tcp=False,duration=.6)
  else:
   trial_height=self.recipe.get('trial_lift_command_m',.025);self.move(s,grasp+[0,0,trial_height],tool,'trial_lift_'+label,duration=.6,planned_path=attained_key_stage(trial_height))
  lift=float(self.pose(label)[0][2]-before[2]);self.report.setdefault('trial_lifts',{})[label]=lift
  if lift<self.gates.get('trial_lift_min_m',.005):raise RuntimeError('Measured trial lift failed '+label+': '+str(lift))
  self.refs[label]=self.relative(s,label)
  if label=='slot':self.move(s,closed_hand+[0,0,.19],closed_rotation,'lift_'+label,tcp=False,duration=1.)
  else:self.move(s,grasp+[0,0,.19],tool,'lift_'+label,duration=1.)
  self.tick('hold_'+label,8)
  self.report.setdefault('grasp_references',{})[label]=dict(side=s,position=self.refs[label][0].tolist(),rotation=self.refs[label][1].tolist(),step=self.step)
 def pickup_side_lock(self):
  # The native source side-resting core can rotate on the table before grasp.
  # Use fresh object-frame targets, as native X5 attained_grasp_targets does.
  policy=self.recipe['side_lock_grasp_policy'];s=self.assignment['slot'];robot=self.robots[s];planner=self.rm.planner[robot.robot_name]
  # Some side sources have an initial spring/gravity yaw transient. A finite
  # source-specific wait preserves the original scene and real physics; small
  # continued rocking is handled by measured live targets, not a stability gate.
  wait_frames=int(self.recipe.get('side_source_wait_frames_by_source',{}).get(self.source_case,0))
  if not 0<=wait_frames<=120:raise RuntimeError('Side-source wait exceeds four-second budget')
  if wait_frames:
   before_position,before_rotation=self.pose('slot');self.tick('side_source_initial_transient',wait_frames);after_position,after_rotation=self.pose('slot');self.report['side_source_transient_wait']=dict(frames=wait_frames,position_delta_m=float(np.linalg.norm(after_position-before_position)),angle_delta_deg=float(np.degrees(Rotation.from_matrix(after_rotation@before_rotation.T).magnitude())),source_pose_not_commanded=True)
  p,body_rotation=self.pose('slot');base_offset=np.asarray(self.recipe.get('slot_grasp_by_source',{}).get(self.source_case,{}).get('offset_local_m',policy['offset_local_m']),dtype=float);side_up_sign=1. if body_rotation[2,1]>=0 else -1.
  seed=self.rm.get_joint(robot)[0].copy();art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
  rows=[];feasible=[]
  for approach_sign in policy.get('approach_signs',[1.,-1.]):
   assert approach_sign in [1.,-1.]
   offset=base_offset.copy();offset[0]*=approach_sign;offset[1]*=side_up_sign;slope=math.radians(policy['slope_deg'])*approach_sign*side_up_sign;grasp=p+body_rotation@offset
   for branch in [1.,-1.]:
    approach_axis=-approach_sign*body_rotation[:,0];tool=np.column_stack([np.cross(body_rotation[:,2]*branch,approach_axis),body_rotation[:,2]*branch,approach_axis]);tool=Rotation.from_rotvec(slope*body_rotation[:,2]).as_matrix()@tool
    predicted=seed.copy();steps=[];cost=0.;margin=10.;approach_joint=None
    for distance in [.09,.072,.054,.036,.018,0.,.025,.19]:
     target=grasp+(np.array([0,0,distance]) if distance in [.025,.19] else -tool[:,2]*distance)-tool@np.array([0,0,self.r['tcp_offset_m']])
     if distance==.19 and self.recipe.get('continuous_side_lift_by_source',{}).get(self.source_case,False):path=self.continuous_side_lift_plan(s,target,tool,predicted)
     elif distance in [.09,.19]:
      hint=self.recipe.get('grasp_joint_seed_by_source',{}).get(self.source_case,{}).get('slot',{}).get('side:'+str(approach_sign)+':'+str(branch),self.recipe.get('grasp_joint_seed_by_source',{}).get(self.source_case,{}).get('slot',{}).get(str(branch)) if approach_sign==1. else None) if distance==.09 else None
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
    row=dict(branch=branch,approach_sign=approach_sign,offset_local_m=offset.tolist(),steps=steps,cost_rad=cost,minimum_joint_limit_margin_rad=margin,approach_joint_hint=None if approach_joint is None else approach_joint.tolist());rows.append(row)
    if len(steps)==8 and all(x['status']=='Success' for x in steps):feasible.append((margin,-cost,tool,approach_joint,branch,offset.copy(),approach_sign))
  self.report['side_grasp_readiness']=dict(source_position=p.tolist(),source_rotation=body_rotation.tolist(),candidates=rows)
  required_branch=self.recipe.get('grasp_branch_by_source',{}).get(self.source_case,{}).get('slot')
  if required_branch is not None:feasible=[item for item in feasible if item[4]==required_branch]
  if not feasible:raise RuntimeError('No complete bounded side-lock grasp chain at measured current source pose')
  _,_,tool,approach_joint,branch,offset,approach_sign=max(feasible,key=lambda item:(item[0],item[1]));relative_tool=body_rotation.T@tool;grasp=p+body_rotation@offset
  self.report['side_grasp_readiness'].update(selected_approach_sign=approach_sign,selected_pinch_sign=branch)
  self.report.setdefault('selected_grasp_approach_seeds',{})['slot']=dict(branch=float(branch),approach_sign=float(approach_sign),joint_seed=approach_joint.tolist(),basis='Selected native full side-grasp chain; fresh IK and full chain required')
  self.report.setdefault('selected_grasp_branches',{})['slot']=branch;self.report['source_pose_lock_grasp']=dict(source_up_axis_world=body_rotation[:,2].tolist(),offset_local_m=offset.tolist(),world_up_sign=1.,policy='Source side pose retained; approach/pinch axes are body-local; measured target refreshed before every stroke')
  self.grips[s]=.04;self.side_grasp_active=True
  try:
   began=time.perf_counter();approach_path=planner.plan_joint(self.rm.get_joint(robot)[0],approach_joint);self.add_time('planner_joint_s',time.perf_counter()-began)
   self.move(s,grasp-tool[:,2]*.09,tool,'approach_slot',planned_path=approach_path)
   for distance in np.linspace(.09,0,6)[1:]:
    live_position,live_rotation=self.pose('slot');grasp=live_position+live_rotation@offset;tool=live_rotation@relative_tool
    self.report.setdefault('live_side_grasp_updates',[]).append(dict(distance_m=float(distance),object_position=live_position.tolist(),object_rotation=live_rotation.tolist()))
    # The first two targets remain54..72mm outside the object approach.
    # Follow a naturally moving source with a fresh native free path there;
    # retain bounded local contact planning for36mm and closer.
    phase='approach_slot_live' if distance>=.054-1e-8 else 'descend_slot'+('_final' if distance==0 else '')
    self.move(s,grasp-tool[:,2]*distance,tool,phase,duration=.15)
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
   mechanism_forces={}
   if label=='slot':
    for body,view in self.contact_probe.tensor_views:
     if self.contact_probe.sides[body]==side and body.rsplit('/',1)[-1] in ['panda_leftfinger','panda_rightfinger']:
      values=view.get_contact_force_matrix(dt=.004).detach().cpu().numpy().reshape(-1,3);mechanism_forces[body.rsplit('/',1)[-1]]={name:float(np.linalg.norm(values[self.contact_probe.filters.index(str(self.rigid[name].prim_path))])) for name in ['lock_core','shackle']}
    if max((force for row in mechanism_forces.values() for force in row.values()),default=0.)>.5:raise RuntimeError('Holding fingers clamp moving core/shackle before operation: '+str(mechanism_forces))
   obs=self.bimanual.current[label]
   if not obs['gripper_closed'] or obs['clearance_m']<.005 or not obs.get('reserved_segment_clear',True):raise RuntimeError('Pre-insertion physical hold geometry invalid '+label)
   proof[label]=dict(transport_drift_m=drift,transport_angle_deg=angle,settled_position_variation_m=variation,settled_angle_variation_deg=angular_variation,finger_contact_forces_N=forces,moving_mechanism_contact_forces_N=mechanism_forces)
  self.report['transport_grasp_settling']=proof;self.report['pickup_grasp_references']=json.loads(json.dumps(self.report['grasp_references']))
  for label,side in self.assignment.items():
   self.refs[label]=settled[label]
   self.report['grasp_references'][label]=dict(side=side,position=settled[label][0].tolist(),rotation=settled[label][1].tolist(),step=self.step,reference_policy='measured stable double-finger hold immediately before operation; immutable throughout insertion and turn')
 def lower_side_lock_to_support(self,direct=False,label='slot'):
  # After unlock/withdrawal, exact wrist orientation is not task-semantic.
  # Translate by measured world Jacobian, check every native joint path, and
  # stop from actual body-bottom support clearance rather than command height.
  vertices=self.key_bbox if label=='key' else self.slot_vertices
  s=self.assignment[label];robot=self.robots[s];planner=self.rm.planner[robot.robot_name];art=self.rm.robot_key[self.rm.robot_list.index(robot)]
  limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
  table=json.load(open(self.RUNTIME/'source_table_readback.json'));top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2)
  def gap():
   position,rotation=self.pose(label);return float((vertices@rotation.T+position)[:,2].min()-top)
  table_center=np.asarray(table['actual_center_m']);table_size=np.asarray(table['actual_size_m']);actual_position,actual_rotation=self.pose(label);world=vertices@actual_rotation.T+actual_position
  if np.any(world[:,:2].min(axis=0)<table_center[:2]-table_size[:2]/2+.01) or np.any(world[:,:2].max(axis=0)>table_center[:2]+table_size[:2]/2-.01):raise RuntimeError('Measured release projection outside source table '+label)
  records=[];initial_gap=gap();initial_relative=self.relative(s,label)
  preserve_rotation=bool(direct and label=='slot' and self.recipe.get('side_descent_preserve_wrist_rotation_by_source',{}).get(self.source_case,False))
  descent_rotation=self.hand(s)[1].copy()
  guard_distal=bool(label=='key' and self.recipe.get('key_descent_distal_by_source',{}).get(self.source_case,False))
  def distal_ok(path,seed,iteration):
   if not guard_distal:return True
   from interarm_geometry import distal_arm_sweep
   proof=distal_arm_sweep(self,s,dict(status='Success',position=np.vstack([seed,np.asarray(path['position'])])))
   self.report.setdefault('key_descent_distal_candidates',[]).append(dict(iteration=iteration,**proof))
   return proof['passed']
  release_max=float(self.recipe.get('side_lock_release_max_gap_m',.035)) if direct else .035
  if not .020<=release_max<=.080:raise RuntimeError('Invalid bounded side release clearance')
  if direct:self.placement_joint_starts.setdefault(s,[]).append(self.rm.get_joint(robot)[0].copy())
  for iteration in range(120 if direct else 12):
   current_gap=gap()
   if current_gap<=(release_max if direct else .012):break
   seed=self.rm.get_joint(robot)[0].copy();before_hand,before_rotation=self.hand(s);jac=art.root_physx_view.get_jacobians().detach().cpu().numpy();index=art.body_names.index(self.r['tcp_parent_link'])-int(jac.shape[1]==len(art.body_names)-1);j=jac[0,index][:3,robot.arm_joint_indices]
   pinv=j.T@np.linalg.solve(j@j.T+np.eye(3)*.01**2,np.eye(3));error=np.array([0.,0.,-min(.012 if direct else .008,max(.001,current_gap-.008))]);gradient=1/np.maximum(seed-limits[:,0],.01)**2-1/np.maximum(limits[:,1]-seed,.01)**2;gradient/=max(float(np.max(np.abs(gradient))),1.)
   descent_j=j;descent_error=error;descent_pinv=pinv
   if preserve_rotation:
    # Translation-only descent leaves wrist rotation unconstrained and can
    # swivel a held lock through the fingers. Keep the attained wrist frame
    # with six-dimensional resolved-rate control; all native/physical guards
    # remain unchanged, including the immutable insertion/turn references.
    angular_error=Rotation.from_matrix(descent_rotation@before_rotation.T).as_rotvec()
    angular_error*=min(1.,.08/max(float(np.linalg.norm(angular_error)),1e-9))
    descent_j=np.vstack([j,.10*jac[0,index][3:,robot.arm_joint_indices]])
    descent_error=np.r_[error,.10*angular_error]
    descent_pinv=descent_j.T@np.linalg.solve(descent_j@descent_j.T+np.eye(6)*.005**2,np.eye(6))
   selected=None
   planning_seed=seed.copy();outside=np.maximum(limits[:,0]-seed,seed-limits[:,1])
   if np.any(outside>0):
    if np.max(outside)>1e-5:raise RuntimeError('Measured joint exceeds numerical-only start tolerance')
    planning_seed=np.clip(seed,limits[:,0]+.0001,limits[:,1]-.0001)
    self.report.setdefault('numerical_start_projections',[]).append(dict(phase='post_unlock_side_placement',measured_seed=seed.tolist(),native_seed=planning_seed.tolist(),max_projection_rad=float(np.max(np.abs(planning_seed-seed))),actual_limit_overshoot_rad=float(max(0.,outside.max())),maximum_allowed_overshoot_rad=1e-5))
   position,rotation=self.pose(label);corners=vertices@rotation.T+position;bottom=corners[np.argmin(corners[:,2])];lever=bottom-before_hand;vx,vy,vz=lever;bottom_skew=np.array([[0.,-vz,vy],[vz,0.,-vx],[-vy,vx,0.]]);bottom_j=jac[0,index][:3,robot.arm_joint_indices]-bottom_skew@jac[0,index][3:,robot.arm_joint_indices]
   for bias in [0.,.02,.04]:
    dq=descent_pinv@descent_error+(np.eye(7)-descent_pinv@descent_j)@(gradient*bias);dq*=min(1.,(.07 if direct else .05)/max(float(np.max(np.abs(dq))),1e-9))
    for scale in [1.,.5,.25]:
     goal=seed+dq*scale
     if np.any(goal<limits[:,0]+.001) or np.any(goal>limits[:,1]-.001):continue
     if (j@(dq*scale))[2]>-.0005:continue
     if direct and current_gap>.035 and (bottom_j@(dq*scale))[2]>-.001:continue
     began=time.perf_counter();path=planner.plan_joint(planning_seed,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
     if path['status']=='Success' and np.max(np.abs(np.asarray(path['position'])-seed))<=.12:
      if not distal_ok(path,seed,iteration):continue
      if label=='key' and self.recipe.get('paired_measured_descent_by_source',{}).get(self.source_case,False):
       dense=dict(status='Success',position=np.vstack([seed,np.asarray(path['position'])]));clearance=self.key_pickup_path_clearance(s,dense,check_carried=True)
       from interarm_geometry import opposite_held_lock_sweep
       held=opposite_held_lock_sweep(self,s,dense);clearance['checks']['held_lock']=held;clearance['passed']=clearance['passed'] and held['passed']
       self.report.setdefault('measured_descent_candidate_clearances',[]).append(dict(label=label,iteration=iteration,bias=bias,scale=scale,**clearance))
       if not clearance['passed']:continue
      selected=(path,float(np.max(np.abs(dq*scale))));break
    if selected:break
   if selected is None and direct and current_gap>.035 and not preserve_rotation:
    # Preserve the carried lock's actual lowest point while adjusting wrist
    # posture away from a collision; hand-origin-only nullspace is insufficient.
    position,rotation=self.pose(label);corners=vertices@rotation.T+position;bottom=corners[np.argmin(corners[:,2])];lever=bottom-before_hand;vx,vy,vz=lever;skew=np.array([[0.,-vz,vy],[vz,0.,-vx],[-vy,vx,0.]]);j6=jac[0,index][:,robot.arm_joint_indices];point_j=j6[:3]-skew@j6[3:];point_pinv=point_j.T@np.linalg.solve(point_j@point_j.T+np.eye(3)*.01**2,np.eye(3));point_error=np.array([0.,0.,-min(.008,max(.001,current_gap-.012))])
    for point_bias in [0.,.02,.04,.08,.16,.24]:
     point_dq=point_pinv@point_error+(np.eye(7)-point_pinv@point_j)@(gradient*point_bias);point_dq*=min(1.,.07/max(float(np.max(np.abs(point_dq))),1e-9))
     for point_scale in [1.,.5,.25]:
      goal=seed+point_dq*point_scale
      if np.any(goal<limits[:,0]+.001) or np.any(goal>limits[:,1]-.001):continue
      if (point_j@(point_dq*point_scale))[2]>-.003:continue
      began=time.perf_counter();path=planner.plan_joint(planning_seed,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
      if path['status']=='Success' and np.max(np.abs(np.asarray(path['position'])-seed))<=.12:
       if not distal_ok(path,seed,iteration):continue
       if label=='key' and self.recipe.get('paired_measured_descent_by_source',{}).get(self.source_case,False):
        dense=dict(status='Success',position=np.vstack([seed,np.asarray(path['position'])]));clearance=self.key_pickup_path_clearance(s,dense,check_carried=True)
        from interarm_geometry import opposite_held_lock_sweep
        held=opposite_held_lock_sweep(self,s,dense);clearance['checks']['held_lock']=held;clearance['passed']=clearance['passed'] and held['passed']
        self.report.setdefault('measured_descent_candidate_clearances',[]).append(dict(label=label,iteration=iteration,point_bias=point_bias,scale=point_scale,**clearance))
        if not clearance['passed']:continue
       selected=(path,float(np.max(np.abs(point_dq*point_scale))));self.report.setdefault('lock_corner_descent_recovery',[]).append(dict(before_gap_m=current_gap,corner_world_m=bottom.tolist(),nullspace_bias=point_bias,max_joint_step_rad=selected[1],native_collision_checked=True,whole_path_excursion_rad=float(np.max(np.abs(np.asarray(path['position'])-seed)))));break
     if selected:break
   if selected is None:
    if guard_distal and not direct:raise RuntimeError('No bounded key descent path with required distal clearance: '+str(current_gap))
    if current_gap<=release_max:break
    raise RuntimeError('No bounded measured side-table descent above release height: '+str(current_gap))
   if not direct or iteration%4==0:self.placement_joint_starts.setdefault(s,[]).append(seed.copy())
   self.run_path(s,selected[0],'place_'+label+'_measured_descent',duration=.10,speed=.5,settle_error=(.008 if selected[1]>=.02 else .003) if direct else .012)
   if direct:
    actual_relative=self.relative(s,label);drift=float(np.linalg.norm(actual_relative[0]-initial_relative[0]));angle=float(np.degrees(Rotation.from_matrix(actual_relative[1]@initial_relative[1].T).magnitude()))
    if drift>.020 or angle>20.:
     # At the attained release height, wrist-relative orientation is a proxy.
     # Permit a bounded rotation only while both real fingers still hold the
     # unlocked body; release/support/stability and contact checks still apply.
     attained_gap=gap();forces={}
     if drift<=.020 and angle<=30. and self.bimanual.completed and self.state.opened and 0.<=attained_gap<=release_max and self.grips[s]<.01:
      index=self.contact_probe.filters.index(str(self.rigid[label].prim_path))
      for body,view in self.contact_probe.tensor_views:
       if self.contact_probe.sides[body]==s and body.rsplit('/',1)[-1] in ['panda_leftfinger','panda_rightfinger']:
        values=view.get_contact_force_matrix(dt=.004).detach().cpu().numpy().reshape(-1,3);forces[body.rsplit('/',1)[-1]]=float(np.linalg.norm(values[index]))
     if len(forces)!=2 or min(forces.values())<.1:raise RuntimeError('Measured post-unlock side descent lost physical hold: '+str(dict(drift_m=drift,angle_deg=angle)))
     self.report.setdefault('release_ready_grasp_pose_proxy_exceptions',[]).append(dict(label=label,drift_m=drift,angle_deg=angle,actual_bottom_gap_m=attained_gap,release_max_gap_m=release_max,finger_contact_forces_N=forces,basis='At close-table release height after measured unlock; both fingers physically hold body; real release and independent support/stability remain mandatory'))
   after_hand,_=self.hand(s);new_gap=gap();records.append(dict(before_gap_m=current_gap,after_gap_m=new_gap,max_joint_step_rad=selected[1],actual_hand_delta_m=(after_hand-before_hand).tolist(),native_collision_checked=True))
   if new_gap>current_gap+.003:raise RuntimeError('Measured side placement raised object instead of lowering it')
  final_gap=gap();self.report.setdefault('measured_side_table_descent',[]).append(dict(label=label,initial_gap_m=initial_gap,final_gap_m=final_gap,release_max_gap_m=release_max,steps=records,native_collision_checked=True,preserve_wrist_rotation=preserve_rotation,attained_wrist_rotation_error_deg=float(np.degrees(Rotation.from_matrix(self.hand(s)[1]@descent_rotation.T).magnitude()))))
  if not -float(self.gates['final_support_height_tolerance_m'])<=final_gap<=release_max:raise RuntimeError('Measured side placement did not reach close-table release height: '+str(final_gap))
 def empty_return_clearance(self,s,path,allow_initial_exit=False):
  from interarm_geometry import sweep,proximal_arm_sweep,forearm_self_sweep,opposite_held_lock_sweep
  if path.get('status')!='Success':return dict(passed=False,native_status=path.get('status'))
  dense=dict(status='Success',position=np.vstack([self.rm.get_joint(self.robots[s])[0],np.asarray(path['position'])]))
  checks=dict(interarm=sweep(self,s,dense),proximal=proximal_arm_sweep(self,s,dense),forearm_self=forearm_self_sweep(self,s,dense))
  margin=float(self.recipe.get('empty_return_proximal_margin_by_source_m',{}).get(self.source_case,.003));assert .001<=margin<=.003
  if margin<.003:
   checks['proximal']=dict(checks['proximal'],passed=checks['proximal']['minimum_proximal_collider_box_axis_gap_m']>=margin,required_gap_m=margin,nominal_auxiliary_gap_m=.003)
  if allow_initial_exit and not checks['proximal']['passed'] and getattr(self,'released_labels',set())=={'key','slot'} and self.grips[s]>=.039 and self.recipe.get('empty_proximal_escape_by_source',{}).get(self.source_case,False):
   initial=proximal_arm_sweep(self,s,dict(status='Success',position=np.array([self.rm.get_joint(self.robots[s])[0]])))
   endpoint=proximal_arm_sweep(self,s,dict(status='Success',position=np.array([np.asarray(path['position'])[-1]])))
   gap=initial['minimum_proximal_collider_box_axis_gap_m'];minimum=checks['proximal']['minimum_proximal_collider_box_axis_gap_m']
   if -.001<=gap<.003 and minimum>=gap-.0001 and endpoint['passed']:
    checks['proximal']=dict(checks['proximal'],passed=True,initial_overlap_exit=dict(initial_gap_m=gap,endpoint_gap_m=endpoint['minimum_proximal_collider_box_axis_gap_m'],maximum_initial_overlap_m=.001,maximum_worsening_m=.0001,actual_per_physics_interarm_contact_guard=True))
  # A released key hand can exit a conservative proximal-box overlap while
  # the opposite hand keeps holding the lock. Require a clear native sphere
  # route and actual held-lock separation, and never deepen the initial box gap.
  if allow_initial_exit and not checks['proximal']['passed'] and s==self.assignment['key'] and getattr(self,'released_labels',set())=={'key'} and self.grips[s]>=.039 and self.recipe.get('released_key_lateral_exit_by_source',{}).get(self.source_case):
   initial=proximal_arm_sweep(self,s,dict(status='Success',position=np.array([self.rm.get_joint(self.robots[s])[0]])))
   endpoint=proximal_arm_sweep(self,s,dict(status='Success',position=np.array([np.asarray(path['position'])[-1]])))
   held=opposite_held_lock_sweep(self,s,dense);checks['held_lock']=held
   gap=initial['minimum_proximal_collider_box_axis_gap_m'];minimum=checks['proximal']['minimum_proximal_collider_box_axis_gap_m']
   if -.006<=gap<.003 and minimum>=gap-.0001 and endpoint['passed'] and held['passed'] and checks['interarm']['minimum_sphere_gap_m']>=.020:
    checks['proximal']=dict(checks['proximal'],passed=True,released_key_overlap_exit=dict(initial_gap_m=gap,endpoint_gap_m=endpoint['minimum_proximal_collider_box_axis_gap_m'],maximum_initial_overlap_m=.006,maximum_worsening_m=.0001,minimum_native_sphere_gap_m=.020,opposite_lock_held_clearance=held,actual_contact_guard=True))
  if allow_initial_exit and not checks['forearm_self']['passed'] and getattr(self,'released_labels',set())=={'key','slot'} and self.recipe.get('empty_forearm_escape_by_source',{}).get(self.source_case,False):
   initial=forearm_self_sweep(self,s,dict(status='Success',position=np.array([self.rm.get_joint(self.robots[s])[0]])))
   endpoint=forearm_self_sweep(self,s,dict(status='Success',position=np.array([np.asarray(path['position'])[-1]])))
   gap=initial['minimum_forearm_box_axis_gap_m'];minimum=checks['forearm_self']['minimum_forearm_box_axis_gap_m']
   if -.003<=gap<.003 and minimum>=gap-.0001 and endpoint['passed']:
    checks['forearm_self']=dict(checks['forearm_self'],passed=True,initial_overlap_exit=dict(initial_gap_m=gap,endpoint_gap_m=endpoint['minimum_forearm_box_axis_gap_m'],maximum_initial_overlap_m=.003,maximum_worsening_m=.0001,actual_per_physics_contact_guard=True))
  if s==self.assignment['key'] and 'slot' not in getattr(self,'released_labels',set()):checks['held_lock']=opposite_held_lock_sweep(self,s,dense)
  return dict(passed=all(v['passed'] for v in checks.values()),checks=checks,native_collision_checked=True)
 def unfold_released_arm(self,s,label):
  from interarm_geometry import forearm_self_sweep
  if not self.recipe.get('empty_forearm_escape_by_source',{}).get(self.source_case,False):return False
  assert getattr(self,'released_labels',set())=={'key','slot'} and self.grips[s]>=.039
  start=self.rm.get_joint(self.robots[s])[0].copy();initial=forearm_self_sweep(self,s,dict(status='Success',position=np.array([start])))
  if initial['passed']:return False
  attempts=[];planner=self.rm.planner[self.robots[s].robot_name]
  for delta in [.15,.30,.45,.60]:
   goal=start.copy();goal[3]+=delta;began=time.perf_counter();path=planner.plan_joint(start,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
   check=self.empty_return_clearance(s,path,allow_initial_exit=True);attempts.append(dict(elbow_delta_rad=delta,**check))
   if not check['passed']:continue
   self.report.setdefault('bounded_empty_forearm_exits',[]).append(dict(label=label,attempts=attempts,selected_elbow_delta_rad=delta))
   self.run_path(s,path,'retreat_'+label+'_unfold',duration=.25,speed=.5)
   self.home_after_release(s,label);return True
  self.report.setdefault('bounded_empty_forearm_exits',[]).append(dict(label=label,attempts=attempts,selected_elbow_delta_rad=None));raise RuntimeError('No bounded non-worsening empty forearm exit '+label)
 def released_key_home_plan(self):
  # Move the released key hand clear before the holder descends into its space.
  # The lock remains physically held; every full candidate checks that body.
  assert getattr(self,'released_labels',set())=={'key'} and self.grips[self.assignment['key']]>=.039 and self.bimanual.completed
  from interarm_geometry import hand_collider_sweep
  side=self.assignment['key'];holder=self.assignment['slot'];robot=self.robots[side];planner=self.rm.planner[robot.robot_name]
  start=self.rm.get_joint(robot)[0].copy();goal=self.home[side];attempts=[]
  def inspect(path,name):
   if path.get('status')!='Success':attempts.append(dict(candidate=name,passed=False,native_status=path.get('status')));return False
   dense=dict(status='Success',position=np.vstack([start,np.asarray(path['position'])]))
   clearance=self.empty_return_clearance(side,dense);palm=hand_collider_sweep(self,side,dense)
   passed=clearance['passed'] and palm['passed'];attempts.append(dict(candidate=name,passed=passed,clearance=clearance,palm=palm));return passed
  def finish(path,name):
   self.report.setdefault('released_key_early_home_searches',[]).append(dict(selected=name,attempts=attempts,lock_still_held=True));return path
  began=time.perf_counter();direct=planner.plan_joint(start,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
  if inspect(direct,'direct'):return finish(direct,'direct')
  hp,hr=self.hand(side);away=hp-self.hand(holder)[0];away[2]=0.;away/=max(float(np.linalg.norm(away)),1e-9)
  for name,delta in [('outward_12',.12*away),('up_12',np.array([0.,0.,.12])),('outward_20',.20*away),('up_outward',.12*away+[0.,0.,.10])]:
   first=self.plan(side,hp+delta,hr)
   if not inspect(first,name+'_exit'):continue
   began=time.perf_counter();second=planner.plan_joint(np.asarray(first['position'])[-1],goal);self.add_time('planner_joint_s',time.perf_counter()-began)
   if second.get('status')=='Success':
    combined=dict(status='Success',position=np.vstack([start,np.asarray(first['position']),np.asarray(second['position'])]))
    if inspect(combined,name+'_complete'):return finish(combined,name+'_complete')
   branch=np.asarray(first['position'])[-1]
   art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
   for joint,delta_joint in [(0,-.3),(0,-.6),(2,-.3),(2,-.6),(0,.3),(0,.6),(2,.3),(2,.6),(3,-.4),(3,.4)]:
    waypoint=.5*(branch+goal);waypoint[joint]+=delta_joint;detour_name=name+'_joint_'+str(joint)+'_'+str(delta_joint)
    if np.any(waypoint<limits[:,0]+.001) or np.any(waypoint>limits[:,1]-.001):continue
    began=time.perf_counter();middle=planner.plan_joint(branch,waypoint);self.add_time('planner_joint_s',time.perf_counter()-began)
    if middle.get('status')!='Success':continue
    began=time.perf_counter();last=planner.plan_joint(waypoint,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
    if last.get('status')!='Success':continue
    combined=dict(status='Success',position=np.vstack([start,np.asarray(first['position']),np.asarray(middle['position']),np.asarray(last['position'])]))
    if inspect(combined,detour_name):return finish(combined,detour_name)
  art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
  for fraction in [.5,.25,.75]:
   for joint,delta in [(0,.15),(0,-.15),(2,.15),(2,-.15),(3,.2),(3,-.2),(0,.3),(0,-.3),(2,.3),(2,-.3),(3,.4),(3,-.4)]:
    waypoint=start+(goal-start)*fraction;waypoint[joint]+=delta;name='joint_'+str(fraction)+'_'+str(joint)+'_'+str(delta)
    if np.any(waypoint<limits[:,0]+.001) or np.any(waypoint>limits[:,1]-.001):continue
    began=time.perf_counter();first=planner.plan_joint(start,waypoint);self.add_time('planner_joint_s',time.perf_counter()-began)
    if not inspect(first,name+'_exit'):continue
    began=time.perf_counter();second=planner.plan_joint(waypoint,goal);self.add_time('planner_joint_s',time.perf_counter()-began)
    if second.get('status')!='Success':continue
    combined=dict(status='Success',position=np.vstack([start,np.asarray(first['position']),np.asarray(second['position'])]))
    if inspect(combined,name+'_complete'):return finish(combined,name+'_complete')
  self.report.setdefault('released_key_early_home_searches',[]).append(dict(selected=None,attempts=attempts,lock_still_held=True))
  raise RuntimeError('No safe released-key home route while lock held')
 def home_after_release(self,s,label):
  if set(getattr(self,'released_labels',set()))!={'key','slot'}:raise RuntimeError('Empty home requires both objects already released')
  if np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-self.home[s]))<.001:return
  planner=self.rm.planner[self.robots[s].robot_name];start=self.rm.get_joint(self.robots[s])[0].copy();attempts=[]
  def inspect(path,name):
   check=self.empty_return_clearance(s,path);attempts.append(dict(candidate=name,**check));return check['passed']
  began=time.perf_counter();path=planner.plan_joint(start,self.home[s]);self.add_time('planner_joint_s',time.perf_counter()-began)
  if not inspect(path,'direct'):
   hp,hr=self.hand(s);other='right' if s=='left' else 'left';away=hp-self.hand(other)[0];away[2]=0.;away/=max(float(np.linalg.norm(away)),1e-9)
   for name,wp in [('up',hp+[0,0,.12]),('outward',hp+.12*away),('up_outward',hp+.12*away+[0,0,.10])]:
    first=self.plan(s,wp,hr)
    if not inspect(first,name+'_exit'):continue
    began=time.perf_counter();second=planner.plan_joint(np.asarray(first['position'])[-1],self.home[s]);self.add_time('planner_joint_s',time.perf_counter()-began)
    if second.get('status')!='Success':continue
    combined=dict(status='Success',position=np.vstack([start,np.asarray(first['position']),np.asarray(second['position'])]))
    if inspect(combined,name+'_complete'):path=combined;break
   else:
    self.report.setdefault('empty_home_route_searches',[]).append(dict(label=label,attempts=attempts,selected=None));raise RuntimeError('No safe native empty-home route '+label)
  self.report.setdefault('empty_home_route_searches',[]).append(dict(label=label,attempts=attempts,selected=attempts[-1]['candidate']))
  self.run_path(s,path,'home_'+label,speed=self.recipe.get('empty_home_speed_rad_s',1.))
 def empty_home_joint_detour(self,s,start,other_joints):
  # Finite native joint-waypoint search; both objects already released.
  # Unlike Cartesian waypoints, this remains useful near straight-arm IK limits.
  assert getattr(self,'released_labels',set())=={'key','slot'} and self.grips[s]>=.039
  from interarm_geometry import sweep,proximal_arm_sweep,forearm_self_sweep
  planner=self.rm.planner[self.robots[s].robot_name];goal=self.home[s];attempts=[]
  art=self.rm.robot_key[self.rm.robot_list.index(self.robots[s])];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,self.robots[s].arm_joint_indices,:]
  for fraction in [.5,.25,.75]:
   for joint,delta in [(0,.15),(0,-.15),(2,.15),(2,-.15),(3,.2),(3,-.2),(0,.3),(0,-.3),(2,.3),(2,-.3),(3,.4),(3,-.4)]:
    waypoint=start+(goal-start)*fraction;waypoint[joint]+=delta
    row=dict(fraction=fraction,joint=joint,delta_rad=delta);attempts.append(row)
    if np.any(waypoint<limits[:,0]+.001) or np.any(waypoint>limits[:,1]-.001):row['reason']='joint_limit';continue
    began=time.perf_counter();first=planner.plan_joint(start,waypoint);self.add_time('planner_joint_s',time.perf_counter()-began);row['first_native_status']=first['status']
    if first['status']!='Success':continue
    began=time.perf_counter();second=planner.plan_joint(waypoint,goal);self.add_time('planner_joint_s',time.perf_counter()-began);row['second_native_status']=second['status']
    if second['status']!='Success':continue
    path=dict(status='Success',position=np.vstack([start,np.asarray(first['position']),np.asarray(second['position'])]))
    checks=dict(interarm=sweep(self,s,path,other_joints=other_joints),proximal=proximal_arm_sweep(self,s,path,other_joints=other_joints),forearm_self=forearm_self_sweep(self,s,path));row['checks']=checks;row['passed']=all(v['passed'] for v in checks.values())
    if not row['passed']:continue
    self.report.setdefault('empty_home_joint_detour_searches',[]).append(dict(arm=s,attempts=attempts,selected=row,maximum_candidates=36,both_objects_released=True,native_collision_checked=True));return path
  self.report.setdefault('empty_home_joint_detour_searches',[]).append(dict(arm=s,attempts=attempts,selected=None,maximum_candidates=36,both_objects_released=True));return None
 def home_released_arms(self):
  assert set(getattr(self,'released_labels',set()))=={'key','slot'}
  step=int(self.env.sim.sim.current_time_step_index)
  try:self.home_after_release(self.assignment['slot'],'slot')
  except RuntimeError as exc:
   if str(exc)!='No safe native empty-home route slot' or int(self.env.sim.sim.current_time_step_index)!=step:raise
   # A stationary empty arm can obstruct every direct/one-waypoint return.
   # Check the complete serial parking -> other home -> parked home route
   # before moving either arm, then freshly check each attained actual path.
   from interarm_geometry import sweep,proximal_arm_sweep,forearm_self_sweep
   side=self.assignment['slot'];other=self.assignment['key'];robot=self.robots[side];planner=self.rm.planner[robot.robot_name]
   start=self.rm.get_joint(robot)[0].copy();other_start=self.rm.get_joint(self.robots[other])[0].copy();hp,hr=self.hand(side)
   away=hp-self.hand(other)[0];away[2]=0.;away/=max(float(np.linalg.norm(away)),1e-9)
   attempts=[];selected=None
   def inspect(arm,initial,path,fixed):
    if path.get('status')!='Success':return dict(passed=False,native_status=path.get('status'))
    dense=dict(status='Success',position=np.vstack([initial,np.asarray(path['position'])]))
    checks=dict(interarm=sweep(self,arm,dense,other_joints=fixed),proximal=proximal_arm_sweep(self,arm,dense,other_joints=fixed),forearm_self=forearm_self_sweep(self,arm,dense))
    return dict(passed=all(v['passed'] for v in checks.values()),checks=checks,native_collision_checked=True)
   # The actual attained branch can make the reverse order safe even when
   # every slot-first route fails. Preview both legs before any physical step.
   began=time.perf_counter();reverse_first=self.rm.planner[self.robots[other].robot_name].plan_joint(other_start,self.home[other]);self.add_time('planner_joint_s',time.perf_counter()-began)
   reverse=dict(order=['key','slot'],key_home=inspect(other,other_start,reverse_first,start))
   if reverse['key_home']['passed']:
    began=time.perf_counter();reverse_second=planner.plan_joint(start,self.home[side]);self.add_time('planner_joint_s',time.perf_counter()-began)
    reverse['slot_home']=inspect(side,start,reverse_second,self.home[other])
   if reverse['key_home']['passed'] and not reverse.get('slot_home',{}).get('passed',False):
    detour=self.empty_home_joint_detour(side,start,self.home[other])
    if detour is not None:reverse_second=detour;reverse['slot_home']=inspect(side,start,reverse_second,self.home[other]);reverse['slot_joint_detour_used']=True
   reverse['passed']=reverse['key_home']['passed'] and reverse.get('slot_home',{}).get('passed',False)
   self.report.setdefault('empty_home_reverse_order_searches',[]).append(reverse)
   if reverse['passed']:
    self.run_path(other,reverse_first,'home_key',speed=self.recipe.get('empty_home_speed_rad_s',1.))
    self.run_path(side,reverse_second,'home_slot',speed=self.recipe.get('empty_home_speed_rad_s',1.));return
   waypoints=[('outward_12',.12*away),('outward_18',.18*away),('outward_24',.24*away),('up_12',np.array([0.,0.,.12])),('up_outward',.12*away+[0,0,.08]),('up_20',np.array([0.,0.,.20]))]
   for name,delta in waypoints:
    path=self.plan(side,hp+delta,hr);row=dict(candidate=name,hand_delta_world_m=np.asarray(delta).tolist(),parking=inspect(side,start,path,other_start));attempts.append(row)
    if not row['parking']['passed']:continue
    waypoint=np.asarray(path['position'])[-1]
    began=time.perf_counter();middle=self.rm.planner[self.robots[other].robot_name].plan_joint(other_start,self.home[other]);self.add_time('planner_joint_s',time.perf_counter()-began)
    row['key_home']=inspect(other,other_start,middle,waypoint)
    if not row['key_home']['passed']:continue
    began=time.perf_counter();final=planner.plan_joint(waypoint,self.home[side]);self.add_time('planner_joint_s',time.perf_counter()-began)
    row['slot_home']=inspect(side,waypoint,final,self.home[other])
    if not row['slot_home']['passed']:
     detour=self.empty_home_joint_detour(side,waypoint,self.home[other])
     if detour is not None:final=detour;row['slot_home']=inspect(side,waypoint,final,self.home[other]);row['slot_joint_detour_used']=True
    if not row['slot_home']['passed']:continue
    selected=(path,name,middle,final);break
   self.report.setdefault('empty_home_parking_searches',[]).append(dict(attempts=attempts,selected_waypoint=None if selected is None else selected[1],maximum_candidates=len(waypoints),both_objects_released=True))
   if selected is None:raise RuntimeError('No safe bounded serial empty-home parking route') from exc
   self.run_path(side,selected[0],'retreat_slot_empty_parking',duration=.3,speed=.8)
   self.run_path(other,selected[2],'home_key',speed=self.recipe.get('empty_home_speed_rad_s',1.))
   self.run_path(side,selected[3],'home_slot',speed=self.recipe.get('empty_home_speed_rad_s',1.));return
  self.home_after_release(self.assignment['key'],'key')
 def released_hand_object_clearance(self,s):
  # A lateral retreat need not put fingers above the object's highest point.
  # Measure real collider separation from every released lock part and key.
  from interarm_geometry import obb_separating_gap,_distal_collision_boxes
  assert getattr(self,'released_labels',set())=={'key','slot'} and self.grips[s]>=.039
  cache=UsdGeom.XformCache();bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']);objects=[]
  for label in ['slot','lock_core','shackle','key']:
   root=self.stage.GetPrimAtPath(str(self.rigid[label].prim_path));vertices=[]
   for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    bound=bbox.ComputeUntransformedBound(prim).ComputeAlignedRange();lo=np.asarray(bound.GetMin());hi=np.asarray(bound.GetMax());local=np.array([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]]);tf,_=cache.ComputeRelativeTransform(prim,root);points=np.c_[local,np.ones(len(local))]@np.asarray(tf);vertices.extend(points[:,:3].tolist())
   if not vertices:raise RuntimeError('Missing released object collider bounds '+label)
   vertices=np.asarray(vertices);lo=vertices.min(axis=0);hi=vertices.max(axis=0);p,r=self.pose(label);objects.append(dict(label=label,center=p+r@((lo+hi)/2),rotation=r,half_sizes=(hi-lo)/2))
  rows=[]
  for box in _distal_collision_boxes(self,s,['panda_link6','panda_link7','panda_hand','panda_leftfinger','panda_rightfinger']):
   pose=np.asarray(self.rm.get_link_pose(self.robots[s],link_name=box['link'],is_relative=False)[0]);r=matrix(pose[3:]);center=pose[:3]+r@box['center']
   for obj in objects:
    gap=float(obb_separating_gap(np.array([center]),np.array([r]),box['half_sizes'],obj['center'],obj['rotation'],obj['half_sizes'])[0]);rows.append(dict(link=box['link'],object=obj['label'],gap_m=gap))
  minimum=min(row['gap_m'] for row in rows)
  return dict(passed=minimum>=.020,minimum_object_collider_gap_m=minimum,required_gap_m=.020,rows=rows,basis='Measured actual distal hand colliders versus all released body/core/shackle/key collider bounds')
 def retreat_after_release(self,s,label):
  # Return over the same measured joint branch used for the four placement strokes.
  # Every reverse stroke is freshly collision-checked; no new Cartesian IK branch.
  assert self.grips[s]>=.039
  start,rotation=self.hand(s);goals=self.placement_joint_starts.pop(s)
  assert 1<=len(goals)<=32
  key_exit=self.recipe.get('released_key_lateral_exit_by_source',{}).get(self.source_case) if label=='key' else None
  if key_exit:
   assert getattr(self,'released_labels',set())=={'key'} and self.bimanual.completed
   outward=float(key_exit['outward_m']);lift=float(key_exit['lift_m']);assert .04<=outward<=.08 and .04<=lift<=.06
   other=self.assignment['slot'];away=start-self.hand(other)[0];away[2]=0.;away/=max(float(np.linalg.norm(away)),1e-9);delta=outward*away+np.array([0.,0.,lift])
   self.move(s,start+delta,rotation,'retreat_key_empty_clearance',tcp=False,duration=.25)
   self.report.setdefault('released_key_lateral_retreats',[]).append(dict(arm=s,delta_world_m=delta.tolist(),unused_reverse_waypoints=len(goals),key_released=True,opposite_lock_still_held=True,native_collision_checked=True));goals=[]
  if label=='slot' and self.recipe.get('slot_empty_retreat_detour_by_source',{}).get(self.source_case):
   assert self.released_labels=={'key','slot'} and self.bimanual.completed and self.state.opened
   assert self.recipe['slot_return_offset_xy_by_source_m'][self.source_case]==[0.,-.13]
   attempts=[]
   for dy,dz in [(0.,.08),(-.035,.08),(-.06,.08),(-.08,.085),(-.04,.10),(-.075,.11)]:
    path=self.plan(s,start+np.array([0.,dy,dz]),rotation)
    proof=self.empty_return_clearance(s,path)
    attempts.append(dict(delta_world_m=[0.,dy,dz],**proof))
    if not proof['passed']:continue
    self.run_path(s,path,'retreat_slot_source_distractor_detour',duration=.3,speed=.8)
    goals=[]
    break
   self.report['source_distractor_retreat_detour']=dict(attempts=attempts,selected=attempts[-1] if attempts[-1]['passed'] else None)
   if goals:raise RuntimeError('No bounded empty slot retreat with source distractor clearance')
  if label=='slot' and self.unfold_released_arm(s,label):goals=[]
  lift=float(self.recipe.get('side_empty_retreat_lift_by_source_m',{}).get(self.source_case,0.)) if label=='slot' and 'side_grasp_readiness' in self.report else 0.
  outward=0.
  if lift:
   if not .04<=lift<=.06:raise RuntimeError('Empty released-side lift must remain4..6cm')
   outward=float(self.recipe.get('side_empty_retreat_outward_by_source_m',{}).get(self.source_case,0.))
   if not 0.<=outward<=.06:raise RuntimeError('Empty released-side outward exit exceeds6cm')
   delta=np.array([0.,0.,lift])
   if outward:
    assert getattr(self,'released_labels',set())=={'key','slot'}
    other='right' if s=='left' else 'left';away=start-self.hand(other)[0];away[2]=0.;away/=max(float(np.linalg.norm(away)),1e-9);delta+=outward*away
   self.move(s,start+delta,rotation,'retreat_slot_empty_clearance' if outward else 'retreat_slot_empty_vertical',tcp=False,duration=.25)
   self.report.setdefault('empty_side_vertical_retreats',[]).append(dict(arm=s,requested_rise_m=lift,requested_outward_m=outward,requested_delta_world_m=delta.tolist(),unused_reverse_waypoints=len(goals),native_collision_checked=True,objects_already_released=True));goals=[]
  for goal in reversed(goals):
   art=self.rm.robot_key[self.rm.robot_list.index(self.robots[s])];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,self.robots[s].arm_joint_indices,:];outside=np.maximum(limits[:,0]-goal,goal-limits[:,1])
   if np.any(outside>0):
    if np.max(outside)>1e-5:raise RuntimeError('Historical reverse goal exceeds numerical-only limit tolerance')
    actual_goal=goal.copy();goal=np.clip(goal,limits[:,0]+.0001,limits[:,1]-.0001);self.report.setdefault('numerical_reverse_projections',[]).append(dict(measured_history_goal=actual_goal.tolist(),native_goal=goal.tolist(),max_projection_rad=float(np.max(np.abs(goal-actual_goal)))))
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
  spatial_exit=False
  if rise<.065 and clearance<.020 and outward:
   spatial=self.released_hand_object_clearance(s);self.report.setdefault('released_hand_spatial_clearances',[]).append(dict(label=label,**spatial));spatial_exit=spatial['passed']
  if rise<.065 and clearance<.020 and not spatial_exit:
   self.move(s,end+[0,0,.03],hr,'retreat_clearance_'+label,tcp=False,duration=.18);end,_=self.hand(s);rise=float(end[2]-start[2]);clearance=measured_clearance()
  if rise<.065 and clearance<.020 and not spatial_exit:raise RuntimeError('Measured empty-hand retreat clearance insufficient '+label+': '+str(dict(rise_m=rise,finger_above_object_m=clearance)))
  self.report.setdefault('measured_retreat_clearance',{})[label]=dict(rise_m=rise,finger_above_object_m=clearance,actual_spatial_separation_passed=spatial_exit)
  self.report.setdefault('reverse_placement_retreats',[]).append(dict(label=label,arm=s,segments=len(goals),rise_m=rise,collision_checked=True))
 def operation_lock_rotation(self):
  upside=self.report.get('source_pose_lock_grasp',{}).get('world_up_sign',1.)<0
  yaw_offset=self.recipe.get('operation_lock_yaw_by_source_deg',{}).get(self.source_case,0.)
  if upside:return Rotation.from_euler('z',-self.workspace_sign*90+yaw_offset,degrees=True).as_matrix()@Rotation.from_euler('x',180,degrees=True).as_matrix()
  return Rotation.from_euler('z',self.workspace_sign*90+yaw_offset,degrees=True).as_matrix()
 def park_key_before_lock_pickup(self):
  _,rot=self.pose('key');phase='park_key_clearance'
  target=np.array([self.workspace_sign*.28,-.20,1.06])
  if not self.recipe.get('key_parking_contact_search_by_source',{}).get(self.source_case):
   self.object_goal('key',target,rot,phase,duration=1.);return
  from diagnosed_self_pair_screen import screen
  from interarm_geometry import sweep,proximal_arm_sweep,forearm_self_sweep,carried_key_sweep
  side=self.assignment['key'];robot=self.robots[side];seed=self.rm.get_joint(robot)[0].copy()
  art=self.rm.robot_key[self.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
  relative=self.relative(side,'key');handrot=rot@relative[1].T
  rows=self.report.setdefault('key_parking_contact_search',[])
  for x,y,z in [(.28,-.20,1.06),(.28,-.14,1.06),(.34,-.14,1.06),(.34,-.20,1.06),(.28,-.14,1.10),(.34,-.14,1.10),(.40,-.14,1.10),(.34,-.08,1.10)]:
   target=np.array([self.workspace_sign*x,y,z]);hand=target-handrot@relative[0]
   path=self.plan(side,hand,handrot,seed=seed);row=dict(position=target.tolist(),status=path['status']);rows.append(row)
   if path['status']!='Success':continue
   points=np.vstack([seed,np.asarray(path['position'])]);dense=dict(status='Success',position=points)
   row['joint_margin_rad']=float(np.minimum(points-limits[:,0],limits[:,1]-points).min())
   if row['joint_margin_rad']<.03:continue
   row['checks']=dict(self_contact=screen(self,side,dense,[['panda_link1','panda_hand']]),interarm=sweep(self,side,dense),proximal=proximal_arm_sweep(self,side,dense),forearm=forearm_self_sweep(self,side,dense),carried=carried_key_sweep(self,side,dense,relative_pose=relative))
   if not all(item['passed'] for item in row['checks'].values()):continue
   row['selected']=True
   self.active_object_goal=dict(label='key',phase=phase,position=target.copy(),rotation=rot.copy())
   self.move(side,hand,handrot,phase,tcp=False,duration=1.,planned_path=path);return
  if self.recipe.get('key_parking_native_detour_by_source',{}).get(self.source_case):
   planner=self.rm.planner[robot.robot_name];home=np.asarray(self.home[side]);hp,hr=self.hand(side)
   def checked(path,start,route):
    row=dict(route=route,status=path['status']);rows.append(row)
    if path['status']!='Success':return False
    points=np.vstack([start,np.asarray(path['position'])]);dense=dict(status='Success',position=points)
    row['joint_margin_rad']=float(np.minimum(points-limits[:,0],limits[:,1]-points).min())
    if row['joint_margin_rad']<.03:return False
    row['checks']=dict(self_contact=screen(self,side,dense,[['panda_link1','panda_hand']]),interarm=sweep(self,side,dense),proximal=proximal_arm_sweep(self,side,dense),forearm=forearm_self_sweep(self,side,dense),carried=carried_key_sweep(self,side,dense,relative_pose=relative,minimum_support_clearance_m=.005))
    return all(item['passed'] for item in row['checks'].values())
   def native(start,hint,goal):
    began=time.perf_counter();ik=planner.solve_ik_to_joint(hint,np.r_[goal,quat(handrot)].tolist(),robot.entity_origin_pose);self.add_time('planner_ik_s',time.perf_counter()-began)
    if ik['status']!='Success':return dict(status=ik['status'])
    began=time.perf_counter();path=planner.plan_joint(start,ik['joint_value']);self.add_time('planner_joint_s',time.perf_counter()-began)
    return path
   starts=[('direct',seed,None)]
   for name,delta in [('up',[0,0,.12]),('out_up',[self.workspace_sign*.10,0,.12]),('out_side_up',[self.workspace_sign*.10,.10,.10])]:
    first=self.plan(side,hp+delta,hr,seed=seed)
    if checked(first,seed,name):starts.append((name,np.asarray(first['position'])[-1],first))
   for name,start,first in starts:
    for x,y,z in [(.28,-.20,1.06),(.34,-.14,1.10),(.40,-.14,1.10),(.34,-.08,1.10)]:
     target=np.array([self.workspace_sign*x,y,z]);hand=target-handrot@relative[0]
     for seed_name,hint in [('current',start),('home',home),('blend',.5*(start+home))]:
      path=native(start,hint,hand);route=dict(waypoint=name,ik_seed=seed_name,position=target.tolist())
      if not checked(path,start,route):continue
      if first is not None:
       path=dict(status='Success',position=np.vstack([first['position'],path['position']]))
       if not checked(path,seed,dict(route,combined=True)):continue
      rows[-1]['selected']=True
      self.active_object_goal=dict(label='key',phase=phase,position=target.copy(),rotation=rot.copy())
      self.move(side,hand,handrot,phase,tcp=False,duration=1.,planned_path=path);return
  raise RuntimeError('No bounded self-contact-free key parking route')
 def run_task(self):
  self.tick('initial_stable',6)
  if abs(self.pose('slot')[1][2,2])<.95:
   self.report['pickup_order']='side_lock_first';self.pickup('slot')
   if self.recipe.get('adaptive_paired_parking_by_source',{}).get(self.source_case,False):
    import paired_pickup_parking
    paired_pickup_parking.park_holder_for_key_pickup(self)
   else:
    lp,lr=self.pose('slot');self.object_goal('slot',np.array(self.recipe.get('park_lock_position_by_source_m',{}).get(self.source_case,[-self.workspace_sign*.28,-.20,max(1.10,float(lp[2]))])),lr,'park_lock_clearance',duration=1.)
   self.pickup('key');kp,kr=self.pose('key');self.object_goal('key',np.array([self.workspace_sign*.28,-.20,1.06]),kr,'park_key_clearance',duration=1.)
  else:
   self.report['pickup_order']='key_first';self.pickup('key');self.park_key_before_lock_pickup();self.pickup('slot')
  if 'side_grasp_readiness' in self.report:
   self.prepare_operation_grasps()
   import side_presentation
   side_presentation.present(self)
  elif self.recipe.get('full_turn_presentation_by_source',{}).get(self.source_case,False):
   self.prepare_operation_grasps()
   import side_presentation
   side_presentation.present(self)
  else:self.object_goal('slot',np.array([-self.workspace_sign*.10,.05,1.02]),self.operation_lock_rotation(),'position_lock_for_insertion',duration=1.5)
  self.prepare_operation_grasps();self.tick('both_held',8)
  begin_after_alignment=self.recipe.get('operation_begin_after_alignment_by_source',{}).get(self.source_case,False)
  if not begin_after_alignment:self.bimanual.begin_operation(self.step*.004)
  bp,br=self.pose('slot');far_p,far_r=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=self.recipe['far_alignment_depth_m'])
  self.object_goal('key',far_p,far_r,'key_align_far',duration=1.2)
  bp,br=self.pose('slot');base_key_p,base_key_r=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=-.025)
  self.object_goal('key',base_key_p,base_key_r,'key_align',duration=1.)
  if begin_after_alignment:
   kp,kr=self.pose('key');bp,br=self.pose('slot');outside=relative_key_measurement(kp,quat(kr),bp,quat(br),key_tip_z=float(self.key_bbox[:,2].min()))
   if outside['depth_m']>-.020:raise RuntimeError('Alignment settle must precede entry: key tip is not20mm outside hole')
   self.prepare_operation_grasps();self.tick('both_held_aligned',8)
   self.report['preinsertion_aligned_hold_confirmation']=dict(actual_key_tip_outside_hole_m=-outside['depth_m'],physical_grasp_evidence=self.report['transport_grasp_settling'],basis='Free alignment completed outside hole; actual double-finger stable hold confirmed, then immutable source8mm/20deg/10deg operation references through insertion and turn')
   self.bimanual.begin_operation(self.step*.004)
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
  if self.recipe.get('bounded_axial_withdrawal_by_source',{}).get(self.source_case,False):
   self.bounded_axial_withdrawal()
  else:
   bp,br=self.pose('slot');p,rot=padlock_insertion_goal(bp,quat(br),self.key_bbox,target_depth_m=-.04);rot=rot@Rotation.from_euler('z',-math.degrees(self.state.turn_rad),degrees=True).as_matrix();self.object_goal('key',p,rot,'key_withdraw',duration=1.)
  import planner_tolerance
  self.report['planner_return_tolerance']=planner_tolerance.apply(self.rm,self.robots)
  # Reorient to stable source-supported placements and release under gravity.
  for label in ['key','slot']:
   original=self.effective['effective_layout'];o=original['Rigid']['key'][0] if label=='key' else original['Geometry']['key_slot'][0];p=np.asarray(o['default_pos'],float);rot=matrix(o['default_ori'])
   if label=='key':rot=rot@Rotation.from_euler('z',self.recipe.get('key_return_yaw_by_source_deg',{}).get(self.source_case,0.),degrees=True).as_matrix()
   if label=='key' and self.recipe.get('key_vertical_release_by_source',{}).get(self.source_case,False):
    # Actual full unlock is complete. Preserve the attained key orientation
    # and lower onto the original tabletop through native checked segments.
    actual_position,actual_rotation=self.pose('key')
    self.report.setdefault('release_targets',{})[label]=dict(position=actual_position.tolist(),quaternion_wxyz=quat(actual_rotation).tolist(),semantics='Measured vertical projection on unchanged source tabletop after full unlock')
    self.lower_side_lock_to_support(direct=True,label='key');s=self.assignment[label];self.grips[s]=.04
    if not hasattr(self,'released_labels'):self.released_labels=set()
    self.released_labels.add(label);self.tick('release_'+label,15);self.retreat_after_release(s,label)
    continue
   side_release=label=='slot' and ('side_grasp_readiness' in self.report or self.recipe.get('slot_vertical_release_by_source',{}).get(self.source_case,False))
   if label=='slot' and self.recipe.get('released_key_home_before_lock_by_source',{}).get(self.source_case,False):
    keyside=self.assignment['key'];early_path=self.released_key_home_plan();self.run_path(keyside,early_path,'home_key_before_lock',speed=self.recipe.get('empty_home_speed_rad_s',1.))
   if side_release:
    # Final orientation/XY are semantic-free: retain attained tilt and lower
    # vertically on the source table, avoiding a held-object sweep through it.
    actual_position,actual_rotation=self.pose('slot');table=json.load(open(self.RUNTIME/'source_table_readback.json'));center=np.array(table['actual_center_m']);size=np.array(table['actual_size_m']);world=self.slot_vertices@actual_rotation.T+actual_position
    if np.any(world[:,:2].min(axis=0)<center[:2]-size[:2]/2+.01) or np.any(world[:,:2].max(axis=0)>center[:2]+size[:2]/2-.01):raise RuntimeError('Attained side lock vertical projection outside source table')
    self.report['side_stable_release_policy']=dict(basis='Retain attained post-unlock orientation/XY; bounded measured vertical descent; actual gravity release, final support/stability required; source initial scene unchanged')
    self.report.setdefault('release_targets',{})[label]=dict(position=actual_position.tolist(),quaternion_wxyz=quat(actual_rotation).tolist(),semantics='Measured vertical projection on original source tabletop')
    self.lower_side_lock_to_support(direct=True);s=self.assignment[label];self.grips[s]=.04
    if not hasattr(self,'released_labels'):self.released_labels=set()
    self.released_labels.add(label);self.tick('release_'+label,15);self.retreat_after_release(s,label)
    continue
   if side_release:
    actual_position,actual_rotation=self.pose('slot');yaw=math.atan2(actual_rotation[1,0],actual_rotation[0,0]);rot=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('x',40.,degrees=True).as_matrix()
    table=json.load(open(self.RUNTIME/'source_table_readback.json'));top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2);p[2]=top-float((self.slot_vertices@rot.T)[:,2].min())
    self.report['side_stable_release_policy']=dict(tilt_from_broad_face_deg=40.,basis='Actual gravity placement toward broad stable face; source initial side pose/desktop unchanged; final support/stability independently required')
   if label=='slot' and self.recipe.get('slot_return_policy')=='operation_projection_on_source_table':p[:2]=[-self.workspace_sign*.10,.05]
   if label=='slot' and (return_delta:=self.recipe.get('slot_return_offset_xy_by_source_m',{}).get(self.source_case)) is not None:
    # After a real unlock, a bounded XY change preserves the original table
    # and avoids a source distractor on the empty wrist's release path.
    assert self.state.opened and self.bimanual.completed and self.grips[self.assignment[label]]<.039
    delta=np.asarray(return_delta,dtype=float)
    assert delta.shape==(2,) and np.all(np.isfinite(delta)) and 0.<np.linalg.norm(delta)<=.15
    p[:2]+=delta
    table=json.load(open(self.RUNTIME/'source_table_readback.json'))
    center=np.asarray(table['actual_center_m']);size=np.asarray(table['actual_size_m'])
    xy=(self.slot_vertices@rot.T+p)[:,:2]
    assert np.all(xy.min(0)>=center[:2]-size[:2]/2+.01) and np.all(xy.max(0)<=center[:2]+size[:2]/2-.01)
    self.report['slot_return_distractor_clearance_adjustment']=dict(offset_xy_m=delta.tolist(),target_xy_m=p[:2].tolist(),same_source_table=True,original_initial_scene=True)
   if label=='key' and self.recipe.get('key_return_policy')=='operation_projection_on_source_table':
    table=json.load(open(self.RUNTIME/'source_table_readback.json'));table_top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2)
    xy=np.asarray(self.recipe.get('key_return_xy_by_source_m',{}).get(self.source_case,[self.workspace_sign*.14,-.06]),float)
    if xy.shape!=(2,) or not np.isfinite(xy).all():raise RuntimeError('Invalid source-table key return point')
    p=np.array([*xy,table_top-float((self.key_bbox@rot.T)[:,2].min())])
    center=np.asarray(table['actual_center_m']);size=np.asarray(table['actual_size_m']);vertices=self.key_bbox@rot.T+p
    if np.any(vertices[:,:2].min(axis=0)<center[:2]-size[:2]/2+.01) or np.any(vertices[:,:2].max(axis=0)>center[:2]+size[:2]/2-.01):raise RuntimeError('Key return projection outside unchanged source table')
   self.report.setdefault('release_targets',{})[label]=dict(position=p.tolist(),quaternion_wxyz=quat(rot).tolist(),semantics='stable source-table placement; broad stable face release for side sources' if side_release else 'stable source-table placement; original source support orientation')
   heights=[.075,.05,.025,.005]
   try:self.object_goal(label,p+[0,0,.10],rot,'return_above_'+label,duration=1.)
   except RuntimeError as exc:
    if not self.bimanual.completed or not any(reason+label in str(exc) for reason in ['Planning failed return_above_','No interarm-safe native post-unlock return route return_above_']):raise
    self.lower_side_lock_to_support(direct=True,label=label);self.report.setdefault('measured_object_release_fallback',[]).append(dict(label=label,reason=str(exc),basis='Post-unlock return planning failed; actual source-table projection checked, bounded native descent, real release and final stability required'));heights=[]
   for height in heights:
    if label=='slot' and height<=.025 and self.placement_joint_starts.get(self.assignment[label]):
     actual,actual_rot=self.pose(label);table=json.load(open(self.RUNTIME/'source_table_readback.json'));top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2);gap=float((self.slot_vertices@actual_rot.T+actual)[:,2].min()-top)
     if -.002<=gap<=.012:
      self.report.setdefault('low_table_release_fallback',[]).append(dict(label=label,measured_bottom_gap_m=gap,reason='Already at measured table support; no further downward command required'))
      break
    try:self.object_goal(label,p+[0,0,height],rot,'place_'+label,duration=.18)
    except RuntimeError as exc:
     if ('Planning failed place_'+label) not in str(exc):raise
     if self.bimanual.completed:
      self.lower_side_lock_to_support(direct=True,label=label);self.report.setdefault('measured_object_release_fallback',[]).append(dict(label=label,reason=str(exc),basis='Actual object bottom lowered to source table release clearance after unlock; actual support/stability mandatory'));break
     if len(self.placement_joint_starts.get(self.assignment[label],[]))<1:raise
     actual,actual_rot=self.pose(label);vertices=self.key_bbox if label=='key' else self.slot_vertices
     table=json.load(open(self.RUNTIME/'source_table_readback.json'));top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2)
     gap=float((vertices@actual_rot.T+actual)[:,2].min()-top)
     if side_release and gap>.035:
      self.lower_side_lock_to_support();actual,actual_rot=self.pose(label);gap=float((vertices@actual_rot.T+actual)[:,2].min()-top)
     if not -.002<=gap<=.035:raise
     self.report.setdefault('low_table_release_fallback',[]).append(dict(label=label,measured_bottom_gap_m=gap,reason=str(exc),semantics='Actual gravity release close to source tabletop; independent support/stability and open grippers/home still required'))
     break
   s=self.assignment[label];self.grips[s]=.04
   if not hasattr(self,'released_labels'):self.released_labels=set()
   self.released_labels.add(label);self.tick('release_'+label,15);self.retreat_after_release(s,label)
  self.report['empty_home_order_policy']='Release and retreat key; release and retreat slot; then return empty arms home with native, interarm and forearm checks'
  self.home_released_arms()
  self.tick('final_stable',60)
  errors={s:float(np.max(np.abs(self.rm.get_joint(self.robots[s])[0]-self.home[s]))) for s in self.robots};self.report['home_errors_rad']=errors
  if max(errors.values())>self.gates['home_joint_error_rad']:raise RuntimeError('Final home mismatch')
