"""Scoped continuation of the measured helix trial: collision-checked open pregrasp branch."""
from pathlib import Path
import types,numpy as np
from scipy.spatial.transform import Rotation
import hotload
base=hotload.load('integrated_helix_base_v14',Path(__file__).resolve().parent/'integrated_helix_strategy_v11.py')
envelope=hotload.load('open_pregrasp_envelope_v14',Path(__file__).resolve().parent/'source_handoff_strategy_v13.py')
_LAYOUT_SHA='11e2ee5022f20f9ec189cbde74ffe64c67852317a3dd4742a33df843f80d8291'
def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==_LAYOUT_SHA,'Measured-helix pregrasp trial layout mismatch'
 sentinel=object();previous=c.__dict__.get('contact_plan',sentinel);original=c.contact_plan
 def scoped_contact(self,side,seed,goal,rotation):
  try:return original(side,seed,goal,rotation)
  except RuntimeError:
   phase=getattr(self,'_local_phase_context','')
   if phase!='nut1_descend' or self.grips[side]<.035 or self.report.get('source_layout_sha256')!=_LAYOUT_SHA:raise
   planner=self.rm.planner[self.robots[side].robot_name];quat=Rotation.from_matrix(rotation).as_quat();path=planner.plan_path(seed,np.r_[goal,quat[3],quat[:3]].tolist(),self.robots[side].entity_origin_pose)
   if path['status']!='Success':raise
   points=np.asarray(path['position']);origin_pose=np.asarray(self.robots[side].entity_origin_pose);poses=[self.fk.fk(q,origin_pose) for q in points];positions=np.asarray([p for p,r in poses]);origin=self.fk.fk(seed,origin_pose)[0];rotation_errors=[float(Rotation.from_matrix(r@rotation.T).magnitude()) for p,r in poses]
   passed,stats=envelope.assess_open_pregrasp(seed,goal,points,positions,origin,rotation_errors[-1],max(rotation_errors));self.report.setdefault('helix_pregrasp_envelope_checks',[]).append(dict(frame=self.frames,phase=phase,side=side,passed=passed,**stats));self.save()
   if not passed:raise
   self.report.setdefault('helix_pregrasp_branch_recovery',[]).append({'frame':self.frames,'phase':phase,'position':points.tolist(),'hand_positions_m':positions.tolist(),'collision_checked':True,'gripper_open':True,'envelope':stats});self.save()
   return path,points[-1]
 c.contact_plan=types.MethodType(scoped_contact,c)
 try:return base.run(c,start_index=start_index)
 finally:
  if previous is sentinel:c.__dict__.pop('contact_plan',None)
  else:c.contact_plan=previous
