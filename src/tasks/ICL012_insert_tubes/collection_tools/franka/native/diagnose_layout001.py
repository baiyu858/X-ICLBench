from scipy.spatial.transform import Rotation
import numpy as np,json
assert not c.capture
s='left';label='tube2';actual,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(actual-hp);relR=hR.T@oR
a=oR[:,1];cross=np.cross(a,[0,0,1]);angle=np.arccos(np.clip(a[2],-1,1));base=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-9)*angle).as_matrix()@oR
rows=[]
for spin in range(0,360,15):
 candidate=Rotation.from_euler('z',spin,degrees=True).as_matrix()@base;handR=candidate@relR.T;handp=actual-handR@relp;path=c.plan(s,handp,handR);row={'spin':spin,'upright':path['status']}
 if path['status']=='Success':
  end=np.array([*c.holes[0][:2],max(actual[2],.98)])-handR@relp
  segment=c.straight_plan(s,handp,handR,end,handR,path['position'][-1]);row['transfer']=segment is not None
 rows.append(row)
(TASK/'reports/layout001_third_spin_diagnosis.json').write_text(json.dumps(rows,indent=2));print('SPIN_DIAG',json.dumps(rows),flush=True)
