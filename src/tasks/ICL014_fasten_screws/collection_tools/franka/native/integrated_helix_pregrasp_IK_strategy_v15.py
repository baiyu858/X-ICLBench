"""Measured helix; align nut1 open pregrasp local IK with the existing5mm pickup tolerance."""
from pathlib import Path
import types,numpy as np
from scipy.spatial.transform import Rotation
import hotload
base=hotload.load('integrated_helix_base_v15',Path(__file__).resolve().parent/'integrated_helix_strategy_v11.py')
contact=hotload.load('pregrasp_kinematics_v15',Path(__file__).resolve().parent/'contact_kinematics.py')
_LAYOUT_SHA='11e2ee5022f20f9ec189cbde74ffe64c67852317a3dd4742a33df843f80d8291'
def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==_LAYOUT_SHA,'Measured helix pregrasp IK trial layout mismatch'
 sentinel=object();previous=c.__dict__.get('contact_plan',sentinel);original=c.contact_plan
 def scoped_contact(self,side,seed,goal,rotation):
  phase=getattr(self,'_local_phase_context','')
  if phase!='nut1_descend' or self.grips[side]<.035 or self.report.get('source_layout_sha256')!=_LAYOUT_SHA:return original(side,seed,goal,rotation)
  fk=self.fk;old_class=fk.__class__;old_solve=fk.__dict__.get('solve',sentinel);fk.__class__=contact.ContactKinematics
  def pregrasp_solve(instance,seed,position,rotation,origin_pose):return contact.ContactKinematics.solve(instance,seed,position,rotation,origin_pose,position_tolerance=.005)
  fk.solve=types.MethodType(pregrasp_solve,fk)
  try:
   path,q=original(side,seed,goal,rotation);position,actual_rotation=fk.fk(q,np.asarray(self.robots[side].entity_origin_pose));error=position-np.asarray(goal);pe=float(np.linalg.norm(error));re=float(Rotation.from_matrix(actual_rotation@rotation.T).magnitude());excursion=float(np.max(np.abs(np.asarray(path['position'])-np.asarray(seed))))
   if pe>.005 or re>.025 or excursion>.65001:raise RuntimeError('No collision-checked bounded5mm open pregrasp branch: '+str((pe,re,excursion)))
   self.report.setdefault('pregrasp_local_IK_tolerance_checks',[]).append({'frame':self.frames,'phase':phase,'side':side,'gripper_open':True,'position_tolerance_m':.005,'position_error_m':pe,'xy_error_m':float(np.linalg.norm(error[:2])),'z_error_m':float(error[2]),'rotation_error_rad':re,'path_joint_excursion_rad':excursion,'exceeds_default3mm':bool(pe>.003),'collision_checked':True});self.save()
   return path,q
  finally:
   if old_solve is sentinel:fk.__dict__.pop('solve',None)
   else:fk.solve=old_solve
   fk.__class__=old_class
 c.contact_plan=types.MethodType(scoped_contact,c)
 try:return base.run(c,start_index=start_index)
 finally:
  if previous is sentinel:c.__dict__.pop('contact_plan',None)
  else:c.contact_plan=previous
