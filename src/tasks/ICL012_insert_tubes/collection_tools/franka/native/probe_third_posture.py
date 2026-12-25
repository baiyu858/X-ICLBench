from scipy.spatial.transform import Rotation
import numpy as np,json
s='left';label='tube2';actual,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(actual-hp);relR=hR.T@oR
a=oR[:,1];cross=np.cross(a,[0,0,1]);angle=np.arccos(np.clip(a[2],-1,1));base=Rotation.from_rotvec(cross/np.linalg.norm(cross)*angle).as_matrix()@oR
rows=[]
for hole in [0,7]:
 for spin in range(0,360,30):
  candidate=Rotation.from_euler('z',spin,degrees=True).as_matrix()@base;handR=candidate@relR.T;handp=actual-handR@relp;path=c.plan(s,handp,handR);row={'hole':hole,'spin':spin,'upright':path['status']}
  if path['status']=='Success':
   seed=np.asarray(path['position'][-1]);start=handp.copy();row['segments']=[]
   for target in [np.array([*c.holes[hole][:2],actual[2]]),c.holes[hole]+np.array([0,0,.025]),c.holes[hole]-np.array([0,0,.055])]:
    end=target-handR@relp;segment=c.straight_plan(s,start,handR,end,handR,seed);row['segments'].append(segment is not None)
    if segment is None:break
    seed=segment['position'][-1];start=end
  rows.append(row)
(TASK/'reports/third_posture_search.json').write_text(json.dumps(rows,indent=2));print('THIRD_POSTURES',json.dumps(rows),flush=True)
