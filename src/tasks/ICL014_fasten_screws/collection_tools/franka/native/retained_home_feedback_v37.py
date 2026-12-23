"""clean049: finish inter-pair home holds at the accepted measured tolerance."""
from pathlib import Path
import types,numpy as np
import hotload

base=hotload.load('retained_home_source_strategy_v37',Path(__file__).resolve().parent/'source_route_segment_feedback_v32.py')
LAYOUT='e1df91f26931e199f05d15f48c7b1fff181bbf21b10d2f8dd46eeac85fe7c683'

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==LAYOUT
 sentinel=object();prior=c.__dict__.get('run_path',sentinel);original=c.run_path
 def run_path(self,side,path,phase,duration=None,settle=True):
  if not settle or phase not in ('nut0_home','nut1_home','nut2_home'):
   return original(side,path,phase,duration,settle=settle)
  original(side,path,phase,duration,settle=False)
  goal=np.asarray(path['position'])[-1];waited=0
  error=float(np.max(np.abs(np.asarray(self.rm.get_joint(self.robots[side])[0])-goal)))
  while error>=.05 and waited<18:
   self.tick(phase+'_settle');waited+=1
   error=float(np.max(np.abs(np.asarray(self.rm.get_joint(self.robots[side])[0])-goal)))
  self.report.setdefault('measured_home_hold_v37',[]).append({'phase':phase,'side':side,'waited_frames':waited,'max_joint_error_rad':error,'completion_tolerance_rad':.05,'final_two_second_stability_and_home_validation_unchanged':True});self.save()
 c.run_path=types.MethodType(run_path,c)
 c.report['home_feedback_recovery_v37']={'prior_failure':'All three pairs released at8.64/8.84/11.07mm, but80s ended after48of60 final stable frames','prior_intermediate_home_tolerance_rad':.025,'new_intermediate_home_tolerance_rad':.05,'same_as_final_measured_home_acceptance':True,'source_layout_and_physics_unchanged':True,'maximum_causal_attempts':1}
 try:return base.run(c,start_index=start_index)
 finally:
  if prior is sentinel:c.__dict__.pop('run_path',None)
  else:c.__dict__['run_path']=prior
