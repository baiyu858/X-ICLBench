"""Air-centering insertion pilot, stop before releasing or tightening."""
assert not c.capture
import hotload
out=TASK/'runtime/diagnosis_air_entry';out.mkdir(exist_ok=False)
c.out=out;c.report={'diagnosis':True,'source':effective['delivery_relative'],'samples':[]};c.diagnostic_mode=True;c.diagnostic_trace=(out/'trajectory.jsonl').open('x')
s='left' if c.pose('bolt0')[0][0]<0 else 'right';tool=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
def snap(tag):
 hp,hr=c.hand(s);np_,nr=c.pose('nut0');q=np.asarray(rm.get_joint(robots[s])[0]);tp,tr=c.fk.fk(c.targets[s],np.asarray(robots[s].entity_origin_pose));c.report['samples'].append({'tag':tag,'frame':c.frames,'metric':c.metric(0),'tracking_hand_m':float(np.linalg.norm(tp-hp)),'relative_nut':(hr.T@(np_-hp)).tolist()});c.save()
def settle(tag,n=24):c.tick(tag,n);snap(tag)
try:
 c.tick('initial',6);p,nr=c.pose('nut0');bp,br=c.pose('bolt0');c.grips[s]=.04;c.move(s,p+[0,0,.09],tool,'probe_approach');hp,hr=c.hand(s);c.line_hand(s,p+[0,0,.002]-tool@np.array([0,0,c.r['tcp_offset_m']]),tool,'probe_descend');c.grips[s]=0.;c.tick('probe_grasp',18);hp,hr=c.hand(s);c.line_hand(s,hp+[0,0,.08],tool,'probe_lift');settle('lift_settle')
 hp,hr=c.hand(s);np_,nr=c.pose('nut0');rel=hr.T@(np_-hp);entry_z=c.box('bolt0')[1][2]-c.bounds['nut0'][0][2]-.002;above=np.array([bp[0],bp[1],entry_z+.015]);c.move(s,above-tool@rel,tool,'probe_transfer',tcp=False);settle('air_settle')
 for j in range(5):
  hp,hr=c.hand(s);np_,nr=c.pose('nut0');delta=above-np_
  if np.linalg.norm(delta)<.0003:break
  delta*=min(1,.004/max(np.linalg.norm(delta),1e-12));c.local(s,hp+delta,tool,'air_center',duration=.3);settle('air_center_settle')
 snap('before_insertion')
 for j in range(5):
  hp,hr=c.hand(s);np_,nr=c.pose('nut0');goal=np.array([bp[0],bp[1],entry_z+.012-j*.003]);delta=goal-np_;delta*=min(1,.004/max(np.linalg.norm(delta),1e-12));c.local(s,hp+delta,tool,'entry_small_step',duration=.3);settle('entry_small_step_settle',12)
 snap('final_entry');c.report['completed_probe']=True
except BaseException as exc:c.report['error']=repr(exc);raise
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
