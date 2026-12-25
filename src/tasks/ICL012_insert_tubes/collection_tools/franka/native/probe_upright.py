from scipy.spatial.transform import Rotation
import numpy as np,json
s='left';label='tube0';op,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(op-hp);relR=hR.T@oR
a=oR[:,1];cross=np.cross(a,[0,0,1]);angle=np.arccos(np.clip(a[2],-1,1));rot=Rotation.from_rotvec(cross/np.linalg.norm(cross)*angle).as_matrix();baseR=rot@oR
rows=[]
for y in [op[1],.02,.12]:
 for spin in [0,90,-90,180]:
  R=Rotation.from_euler('z',spin,degrees=True).as_matrix()@baseR;desiredR=R@relR.T;tip=np.array([op[0],y,op[2]]);desiredp=tip-desiredR@relp
  path=c.plan(s,desiredp,desiredR);rows.append(dict(tip=tip.tolist(),spin=spin,status=path['status'],diagnostics=path.get('diagnostics'),hand=desiredp.tolist()))
(TASK/'reports/upright_reachability.json').write_text(json.dumps(rows,indent=2));print('UPRIGHT_PROBE',json.dumps(rows),flush=True)
