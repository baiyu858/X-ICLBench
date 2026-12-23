"""Qualify the opposite wrist branch with complete pre-pick descent preflight."""
import hotload,types,numpy as np
from pathlib import Path
base=hotload.load('opposite_preflight_base',Path(__file__).resolve().parent/'opposite_wrist_strategy_v5.py')
def run(c,start_index=0):
 original=c.line_hand;sentinel=object();prior=c.__dict__.get('line_hand',sentinel)
 def line_hand(self,side,goal,rotation,phase,speed=.15):
  if not phase.endswith('_descend'):return original(side,goal,rotation,phase,speed=speed)
  from contact_kinematics import prepare_push
  start=self.hand(side)[0];goal=np.asarray(goal);distance=float(np.linalg.norm(goal-start));count=max(1,int(np.ceil(distance/.012)));goals=[start+(goal-start)*i/count for i in range(1,count+1)]
  try:prepared=prepare_push(self,side,goals,rotation,np.asarray(self.rm.get_joint(self.robots[side])[0]))
  except RuntimeError as exc:raise RuntimeError('No collision-checked complete grasp descent: '+str(exc)) from exc
  self.report.setdefault('grasp_descent_preflight',[]).append({'phase':phase,'waypoints':len(prepared),'all_checked_before_execution':True});self.save()
  for path,_ in prepared:self.run_path(side,path,phase,duration=max(1/30,distance/count/speed),settle=False)
  self.tick(phase+'_settle',3)
 c.line_hand=types.MethodType(line_hand,c)
 try:base.run(c,start_index=start_index)
 finally:
  if prior is sentinel:c.__dict__.pop('line_hand',None)
  else:c.__dict__['line_hand']=prior
