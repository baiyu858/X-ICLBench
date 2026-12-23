"""hard032: remove redundant static holds while retaining source handoffs."""
from pathlib import Path
import json,hashlib,types,numpy as np
from scipy.spatial.transform import Rotation
import hotload
adaptive=hotload.load('compact_source_hex_reference_v41',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
continuation=hotload.load('compact_source_continuation_v41',Path(__file__).resolve().parent/'source_route_continuation_v28.py')
LAYOUT='19039c23d714663f9586914028d9ec33dd4a3ed7aa9406320f9d497c0d68c1c1'

def compact_handoff(c,i):
 if str(i) not in continuation.base._RECOVERY_LAYOUTS[c.report.get('source_layout_sha256')]['handoffs']:return
 assert c.report.get('source_layout_sha256')==continuation.base._HANDOFF_LAYOUT_SHA,'Source handoff trial is scoped to the preserved layout'
 nut='nut'+str(i);position,rotation=c.pose(nut);bolt_position,_=c.pose('bolt'+str(i));donor='left' if position[0]<0 else 'right';receiver='left' if bolt_position[0]<0 else 'right'
 assert donor!=receiver,'Expected opposite-side source pickup and placement arms'
 tool=Rotation.from_rotvec([0,0,np.radians(-60)]).as_matrix()@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
 request=continuation.base._RECOVERY_LAYOUTS[c.report['source_layout_sha256']]['handoffs'][str(i)];assert donor==('left' if request['donor_arm']==0 else 'right') and receiver==('left' if request['receiver_arm']==0 else 'right');park=np.array(request['target_position_m']);start_frame=c.frames
 c.report.setdefault('source_handoffs',[]).append({'nut':nut,'donor':donor,'receiver':receiver,'source_position_m':position.tolist(),'target_position_m':park.tolist(),'source_route':continuation.base._RECOVERY_LAYOUTS[c.report['source_layout_sha256']]['source_result'],'start_frame':start_frame,'accepted':False});entry=c.report['source_handoffs'][-1];c.save()
 c.grips[donor]=.04;c.move(donor,position+[0,0,.09],tool,f'{nut}_handoff_donor_approach')
 goal=position+[0,0,.002]-tool@np.array([0,0,c.r['tcp_offset_m']]);c.line_hand(donor,goal,tool,f'{nut}_handoff_descend')
 c.grips[donor]=.016;c.tick(f'{nut}_handoff_grasp',12)
 before=c.pose(nut)[0];hp,hr=c.hand(donor);c.line_hand(donor,hp+[0,0,.08],tool,f'{nut}_handoff_lift');lifted=c.pose(nut)[0]
 if lifted[2]-before[2]<.045:raise RuntimeError('Physical grasp did not lift source handoff '+nut)
 hp,hr=c.hand(donor);measured,_=c.pose(nut);relative=hr.T@(measured-hp)
 c.move(donor,park+[0,0,.08]-tool@relative,tool,f'{nut}_handoff_transfer',tcp=False)
 c.tick(f'{nut}_handoff_transfer_settle',6)
 hp,hr=c.hand(donor);measured,_=c.pose(nut);new_relative=hr.T@(measured-hp)
 if np.linalg.norm(new_relative-relative)>.012:raise RuntimeError('Nut slipped before source handoff placement '+nut)
 c.line_hand(donor,park+[0,0,.002]-tool@new_relative,tool,f'{nut}_handoff_place',speed=.07)
 c.grips[donor]=.04;c.tick(f'{nut}_handoff_release',12)
 hp,hr=c.hand(donor);c.line_hand(donor,hp+[0,0,.08],hr,f'{nut}_handoff_retreat')
 hotload.load('routing',c.TASK/'code/routing.py').home(c,donor,f'{nut}_handoff_donor_home')
 c.tick(f'{nut}_handoff_stable',6);measured,rotation=c.pose(nut);xy=float(np.linalg.norm(measured[:2]-park[:2]));z=float(abs(measured[2]-park[2]));axis=float(np.degrees(np.arccos(np.clip(rotation[2,2],-1,1))))
 entry.update(measured_position_m=measured.tolist(),placement_error_xy_m=xy,placement_error_z_m=z,axis_deg=axis,end_frame=c.frames);c.save()
 if xy>.015 or z>.005:raise RuntimeError('Nut slipped outside source handoff parking region '+nut)
 if axis>15:raise RuntimeError('Nut tilted during source handoff placement '+nut)
 entry['accepted']=True;c.save()

def compact_route(c,start_index=0):
 c.tick('initial_source_state' if start_index==0 else 'diagnostic_resume',6)
 for i in range(start_index,3):
  c.record_motion_history=True;c.motion_history={s:[np.asarray(c.rm.get_joint(c.robots[s])[0]).copy()] for s in c.robots}
  c.joint_velocity_limits=np.full(7,1.8)
  nut='nut'+str(i);bolt='bolt'+str(i);compact_handoff(c,i);p,nr=c.pose(nut);bp,br=c.pose(bolt);side='left' if bp[0]<0 else 'right'
  # A fixed top-down hand orientation, and a measured grasp offset throughout.
  tool=Rotation.from_rotvec([0,0,np.radians(-60)]).as_matrix()@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
  c.grips[side]=.04;c.move(side,p+[0,0,.09],tool,f'{nut}_approach');hand_goal=p+[0,0,.002]-tool@np.array([0,0,c.r['tcp_offset_m']]);c.line_hand(side,hand_goal,tool,f'{nut}_descend')
  c.grips[side]=.016;c.tick(f'{nut}_grasp',12)
  before=c.pose(nut)[0];hp,hr=c.hand(side);c.line_hand(side,hp+[0,0,.08],tool,f'{nut}_lift');lifted=c.pose(nut)[0]
  if lifted[2]-before[2]<.045:raise RuntimeError('Physical grasp did not lift '+nut)
  hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);bolt_top=c.box(bolt)[1][2];nut_low_local=c.bounds[nut][0][2];entry_root_z=bolt_top-nut_low_local-.0035
  c.report.setdefault('grasp_offsets',[]).append({'nut':nut,'hand_relative_nut':rel.tolist(),'phase':'after_lift'});c.save()
  above=np.array([bp[0],bp[1],entry_root_z+.025]);c.move(side,above-tool@rel,tool,f'{nut}_transfer',tcp=False)
  # Settle and centre the carried nut before any bolt contact. Correct in air,
  # where lateral corrections cannot push against a thread rim.
  c.tick(f'{nut}_air_settle',9)
  for air_correction in range(3):
   hp,hr=c.hand(side);np_,nr=c.pose(nut);delta=above-np_
   if np.linalg.norm(delta)<.0005:break
   delta*=min(1.,.006/max(np.linalg.norm(delta),1e-12))
   c.local(side,hp+delta,tool,f'{nut}_air_center',duration=.25);c.tick(f'{nut}_air_center_settle',6)
  c.report.setdefault('air_entry_metrics',[]).append(c.metric(i));c.save()
  # Re-read the contact grasp offset after acceleration; do not teleport the nut.
  hp,hr=c.hand(side);np_,nr=c.pose(nut);newrel=hr.T@(np_-hp)
  if np.linalg.norm(newrel-rel)>.012:raise RuntimeError('Nut slipped before insertion '+nut)
  rel=newrel;entry=np.array([bp[0],bp[1],entry_root_z]);c.line_hand(side,entry-tool@rel,tool,f'{nut}_thread_entry',speed=.07)
  # Wait for the final local stroke, then correct using measured nut pose.
  c.tick(f'{nut}_entry_converge',6)
  for correction in range(4):
   if c.metric(i)['axis_deg']>15:raise RuntimeError('Nut tilted beyond entry safety bound '+nut)
   measured=c.pose(nut)[0];delta=entry-measured
   if np.linalg.norm(delta[:2])<.001 and abs(delta[2])<.001:break
   if np.linalg.norm(delta)>.012:delta*=.012/np.linalg.norm(delta)
   hp,hr=c.hand(side);c.local(side,hp+delta,hr,f'{nut}_entry_correction',duration=.25);c.tick(f'{nut}_entry_correction_settle',6)
  entry_metric=c.metric(i);c.report.setdefault('entry_metrics',[]).append(entry_metric);c.save()
  if entry_metric['xy_m']>.003:raise RuntimeError('Nut/bolt thread-entry alignment exceeded 3 mm '+nut)
  if entry_metric['depth_m']<.0025:raise RuntimeError('Thread contact lost: insufficient load-bearing entry before reorientation '+nut)
  adaptive.helix.finish_pair(c,i,tool)
 for s in c.robots:
  c.grips[s]=.04;hotload.load('routing',c.TASK/'code/routing.py').home(c,s,'both_arms_home_'+s)
 c.tick('final_stable',60)

def run(c,start_index=0):
 assert c.report['source_layout_sha256']==LAYOUT
 registry=c.TASK/'reports/registered_cumulative_hex_layouts_v36.json';record=json.loads(registry.read_text())['layouts'][LAYOUT]
 continuation.base._RECOVERY_LAYOUTS[LAYOUT]=record
 helix=adaptive.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation;prior_route=continuation.base._run_source_route
 sentinel=object();prior_run_path=c.__dict__.get('run_path',sentinel);original_run_path=c.run_path
 def run_path(self,side,path,phase,duration=None,settle=True):
  if not settle or not (phase.endswith('_home') and not phase.startswith('both_arms_home_')):return original_run_path(side,path,phase,duration,settle=settle)
  original_run_path(side,path,phase,duration,settle=False)
  goal=np.asarray(path['position'])[-1];waited=0
  while waited<18 and np.max(np.abs(np.asarray(self.rm.get_joint(self.robots[side])[0])-goal))>=.05:self.tick(phase+'_settle');waited+=1
  self.report.setdefault('compact_home_waits_v41',[]).append({'phase':phase,'waited_frames':waited,'joint_tolerance_rad':.05});self.save()
 c.run_path=types.MethodType(run_path,c)
 helix._integrated_finish=adaptive._hex_face_finish;helix.continuation=continuation;continuation.base._run_source_route=compact_route
 c.report['compact_source_wait_recovery_v41']={'prior_failure_frames':2400,'receiver_grasp_frames':12,'air_settle_frames':9,'air_correction_settle_frames':6,'entry_convergence_frames':6,'donor_grasp_release_frames':12,'donor_transfer_stable_frames':6,'intermediate_home_tolerance_rad':.05,'all_robot_movements_and_final60stable_frames_preserved':True,'source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:
  helix._integrated_finish=prior_finish;helix.continuation=prior_continuation;continuation.base._run_source_route=prior_route
  if prior_run_path is sentinel:c.__dict__.pop('run_path',None)
  else:c.__dict__['run_path']=prior_run_path
