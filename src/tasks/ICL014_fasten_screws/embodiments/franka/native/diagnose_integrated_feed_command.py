"""Bounded retained-grasp incremental helix: no opening or pose writes."""
assert not c.capture
out=TASK/'runtime/diagnosis_integrated_feed';out.mkdir(exist_ok=False);c.out=out;c.report={'diagnosis':True,'source':effective['delivery_relative'],'samples':[]};c.diagnostic_mode=True;c.diagnostic_trace=(out/'trajectory.jsonl').open('x')
s='left' if c.pose('bolt0')[0][0]<0 else 'right';bp,br=c.pose('bolt0');first=c.pose('nut0')[1];last_yaw=np.arctan2(first[1,0],first[0,0]);turn=0.;z_ref=c.pose('nut0')[0][2]-.00025
try:
 for j in range(24):
  hp,hr=c.hand(s);np_,nr=c.pose('nut0');rel=hr.T@(np_-hp);nrel=hr.T@nr;rot=Rotation.from_rotvec([0,0,-np.radians(5)]).as_matrix()@nr@nrel.T;z_ref-=.003*5/360;goal_nut=np.array([bp[0],bp[1],max(z_ref,np_[2]-.00075)]);c.local(s,goal_nut-rot@rel,rot,'retained_5deg',duration=.15);c.tick('retained_settle',12)
  m=c.metric(0);np_,nr=c.pose('nut0');yaw=np.arctan2(nr[1,0],nr[0,0]);turn+=float(np.arctan2(np.sin(yaw-last_yaw),np.cos(yaw-last_yaw)));last_yaw=yaw;c.report['samples'].append({'step':j,'z_ref':z_ref,'actual_hand':c.hand(s)[0].tolist(),'commanded_hand':(goal_nut-rot@rel).tolist(),'measured_degrees':float(np.degrees(turn)),'metric':m,'relative_nut':(c.hand(s)[1].T@(np_-c.hand(s)[0])).tolist()});c.save()
  if m['xy_m']>.002 or m['axis_deg']>10:c.report['stopped_alignment']=True;break
 c.report['completed_probe']=True
except BaseException as exc:c.report['error']=repr(exc);raise
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
