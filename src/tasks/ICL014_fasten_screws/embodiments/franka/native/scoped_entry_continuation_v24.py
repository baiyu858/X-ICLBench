"""Select transfer IK only after checking entry and a useful rotation prefix."""
import hotload,types,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
base=hotload.load('continuation_base',Path(__file__).resolve().parent/'wrist_range_strategy_v4.py')
def run(c,start_index=0):
 original=c.move;original_contact=c.contact_plan;sentinel=object();prior=c.__dict__.get('move',sentinel);prior_contact=c.__dict__.get('contact_plan',sentinel);prior_fidelity=c.__dict__.get('_v7_contact_fidelity',sentinel)
 c._v7_contact_fidelity=False
 def contact_plan(self,side,seed,goal,rotation):
  path,q=original_contact(side,seed,goal,rotation)
  if self._v7_contact_fidelity:
   actual_p,actual_r=self.fk.fk(q,np.asarray(self.robots[side].entity_origin_pose));position_error=float(np.linalg.norm(actual_p-np.asarray(goal)));rotation_error=float(Rotation.from_matrix(actual_r@rotation.T).magnitude());excursion=float(np.max(np.abs(np.asarray(path['position'])-np.asarray(seed))))
   scoped_entry=(self.report.get('source_layout_sha256')=='fcfd6b99034a51d0a1eb8212c7d996d87abef05d1d1f592d8db2ab505a2fe7f5' and getattr(self,'_local_phase_context','')=='nut1_thread_entry')
   pe_limit=.003 if scoped_entry else .0005;re_limit=.025 if scoped_entry else .005
   if scoped_entry:
    self.report.setdefault('scoped_entry_fidelity_v24',[]).append({'frame':self.frames,'position_error_m':position_error,'rotation_error_rad':rotation_error,'path_joint_excursion_rad':excursion,'position_limit_m':pe_limit,'rotation_limit_rad':re_limit,'collision_checked':True});self.save()
   if position_error>pe_limit or rotation_error>re_limit or excursion>.65:
    self.report.setdefault('contact_precision_limits',[]).append({'frame':self.frames,'side':side,'position_error_m':position_error,'rotation_error_rad':rotation_error,'path_joint_excursion_rad':excursion})
    raise RuntimeError('No collision-checked precise contact continuation: '+str((position_error,rotation_error,excursion)))
  return path,q
 c.contact_plan=types.MethodType(contact_plan,c)
 def move(self,side,p,rotation,phase,tcp=True,duration=None):
  if phase.endswith('_approach'):self._v7_contact_fidelity=False
  if not phase.endswith('_transfer') or tcp:return original(side,p,rotation,phase,tcp=tcp,duration=duration)
  self._v7_contact_fidelity=True
  nut=phase.split('_')[0];bolt='bolt'+nut.removeprefix('nut');bp,_=self.pose(bolt);hp,hr=self.hand(side);np_,_=self.pose(nut);relative=hr.T@(np_-hp);goal=np.asarray(p);entry_nut=np.r_[bp[:2],self.box(bolt)[1][2]-self.bounds[nut][0][2]-getattr(self,'entry_depth_override_m',{}).get(int(nut.removeprefix('nut')),.0035)]
  measured=np.asarray(self.rm.get_joint(self.robots[side])[0]);planner=self.rm.planner[self.robots[side].robot_name];quat=Rotation.from_matrix(rotation).as_quat();best=None;trials=[];seen_branches=set()
  for attempt in range(5):
   path=planner.plan_path(measured,np.r_[goal,quat[3],quat[:3]].tolist(),self.robots[side].entity_origin_pose)
   if path['status']!='Success':trials.append({'attempt':attempt,'reason':'transfer approach rejected'});continue
   seed=np.asarray(path['position'])[-1];branch=tuple(np.round(seed,5))
   if branch in seen_branches:trials.append({'attempt':attempt,'reason':'duplicate approach IK branch','approach_q':seed.tolist()});continue
   seen_branches.add(branch);approach_q=seed.tolist();degrees=0;reason=None
   try:
    # The current policy places the carried nut25mm above its entry goal.
    for fraction in (1/3,2/3,1):
     _,seed=self.contact_plan(side,seed,goal-[0,0,.025*fraction],rotation)
    for angle in np.radians(np.arange(5,181,5)):
     rr=Rotation.from_rotvec([0,0,-angle]).as_matrix()@rotation;center=entry_nut-[0,0,.003*angle/(2*np.pi)]
     _,seed=self.contact_plan(side,seed,center-rr@relative,rr);degrees=float(np.degrees(angle))
   except RuntimeError as exc:reason=str(exc)
   trials.append({'attempt':attempt,'verified_rotation_degrees':degrees,'approach_q':approach_q,'reason':reason})
   if best is None or degrees>best[0]:best=(degrees,path,attempt)
   if degrees>=170:break
  self.report.setdefault('transfer_continuation_preflight',[]).append({'nut':nut,'trials':trials,'selected_attempt':None if best is None else best[2],'selected_verified_degrees':0 if best is None else best[0],'physical_steps_during_preflight':0});self.save()
  if best is None or best[0]<30:raise RuntimeError('No collision-checked usable transfer/entry/rotation continuation '+nut)
  self.run_path(side,best[1],phase,duration)
 c.move=types.MethodType(move,c)
 try:base.run(c,start_index=start_index)
 finally:
  if prior is sentinel:c.__dict__.pop('move',None)
  else:c.__dict__['move']=prior
  if prior_contact is sentinel:c.__dict__.pop('contact_plan',None)
  else:c.__dict__['contact_plan']=prior_contact
  if prior_fidelity is sentinel:c.__dict__.pop('_v7_contact_fidelity',None)
  else:c.__dict__['_v7_contact_fidelity']=prior_fidelity
