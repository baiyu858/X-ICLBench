import numpy as np,json
from scipy.spatial.transform import Rotation
i=2;hole=0;s='left';label='tube2'
assert not c.capture
actual,oR=c.pose(label);a=oR[:,1];a/=np.linalg.norm(a);cross=np.cross(a,[0,0,1]);angle=np.arccos(np.clip(a[2],-1,1));rot=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-9)*angle).as_matrix();upright=rot@oR
# The cylindrical tube allows axial spin: choose a reachable wrist posture
# for both upright lift and the final insertion before executing either.
hp,hR=c.hand(s);relp=hR.T@(actual-hp);relR=hR.T@oR;choices=[]
for spin in ([60,90,120,-90,180] if i==2 else [0,90,-90,180]):
 candidate=Rotation.from_euler('z',spin,degrees=True).as_matrix()@upright
 handR=candidate@relR.T;handp=actual-handR@relp
 path=c.plan(s,handp,handR)
 finalp=c.holes[hole]-np.array([0,0,.055])-handR@relp
 if path['status']=='Success':
  seed=np.asarray(path['position'][-1]);startp=handp.copy();valid=True;extra=0.
  for target_tip in [np.array([*c.holes[hole][:2],actual[2]]),c.holes[hole]+np.array([0,0,.025]),c.holes[hole]-np.array([0,0,.055])]:
   endp=target_tip-handR@relp;segment=c.straight_plan(s,startp,handR,endp,handR,seed)
   if segment is None:valid=False;break
   pts=np.vstack([seed,segment['position']]);extra+=float(np.max(np.abs(np.diff(pts,axis=0)),axis=1).sum());seed=pts[-1];startp=endp
  if valid:
   qpath=np.vstack([c.rm.get_joint(c.robots[s])[0],path['position']]);cost=float(np.max(np.abs(np.diff(qpath,axis=0)),axis=1).sum())+extra;choices.append((candidate,path,spin,cost))
if not choices:raise RuntimeError('No upright and insertion wrist posture '+label)
upright,path,spin,_=min(choices,key=lambda x:x[3]);c.report.setdefault('upright_spin_deg',{})[label]=spin
c.path(s,path,label+'_upright',duration=.6,speed=1.25)
high=np.array([*c.holes[hole][:2],max(c.pose(label)[0][2],c.holes[hole][2]+.055)])
c.object_move(s,label,high,upright,label+'_transfer',duration=.5)
align=c.holes[hole]+np.array([0,0,.025])
for correction in range(4):
 c.object_move(s,label,align,upright,label+'_align'+str(correction),duration=.22)
 measured,mR=c.pose(label)
 if np.linalg.norm(measured-align)<.0015 and np.linalg.norm(mR[:,1]-[0,0,1])<.02:break
else:raise RuntimeError('Precise hole alignment failed '+label)

c.object_move(s,label,c.holes[hole]-np.array([0,0,.055]),upright,label+'_insert',duration=.6)
c.grips[s]=.04;c.tick(label+'_release',12)
hp,hR=c.hand(s);c.move(s,hp-np.asarray(hR[:,2])*.055,hR,label+'_retreat',tcp=False,duration=.3)
planner=c.rm.planner[c.robots[s].robot_name];path=planner.plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s])
c.path(s,path,label+'_home',duration=.3,speed=2.0)
c.tick('third_diagnostic_stability',61)
print('THIRD_PHYSICAL_DIAGNOSTIC',json.dumps({k:c.state(k) for k in c.rigid}),flush=True)
