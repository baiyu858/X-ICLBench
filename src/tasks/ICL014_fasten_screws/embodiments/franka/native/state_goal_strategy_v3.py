"""Native physical insertion toward the source final-state contract; rotate if blocked."""
import numpy as np,hotload
from pathlib import Path
base=hotload.load('gentle_goal_base',Path(__file__).resolve().parent/'gentle_base_strategy.py')
feedback=hotload.load('quarter_goal_feedback',Path(__file__).resolve().parent/'quarter_turn_strategy.py')
base_finalize=base.finish_pair

def finish_pair(c,i,tool):
 nut,bolt='nut'+str(i),'bolt'+str(i);side='left' if c.pose(bolt)[0][0]<0 else 'right';bp,br=c.pose(bolt)
 contract=c.effective['success_contract']
 if contract.get('requires_rotation') is False and contract.get('requires_torque') is False:
  target_z=c.box(bolt)[1][2]-c.bounds[nut][0][2]-.0097;stalled=0
  for attempt in range(12):
   m=c.metric(i)
   if m['depth_m']>=.00925 and m['xy_m']<.003 and m['axis_deg']<15:return base_finalize(c,i,tool)
   if m['xy_m']>.003 or m['axis_deg']>12:raise RuntimeError('Thread contact lost alignment during native insertion '+nut)
   hp,hr=c.hand(side);np_,nr=c.pose(nut);dz=min(.001,max(0.,np_[2]-target_z))
   if dz<.00005:break
   goal=hp+np.r_[np.clip(bp[:2]-np_[:2],-.0005,.0005),-dz]
   try:c.local(side,goal,hr,f'{nut}_native_insert',duration=.15)
   except RuntimeError as exc:
    c.report.setdefault('native_insert_limits',[]).append({'nut':nut,'reason':str(exc)});break
   c.tick(f'{nut}_native_insert_settle',6);now=c.metric(i);advance=now['depth_m']-m['depth_m'];stalled=stalled+1 if advance<.00025 else 0
   c.report.setdefault('native_insertion_metrics',[]).append(dict(attempt=attempt,axial_advance_m=advance,**now));c.save()
   if stalled>=2:break
 # Rotation remains available when the real, unchanged threaded mesh blocks
 # direct insertion. This mode never changes collision or actuator parameters.
 return feedback.finish_pair(c,i,tool)

def run(c,start_index=0):
 original=base.finish_pair;base.finish_pair=finish_pair
 try:base.run(c,start_index=start_index)
 finally:base.finish_pair=original
