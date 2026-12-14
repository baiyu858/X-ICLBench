import json,yaml,itertools,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from contact_kinematics import ContactKinematics
from planner_boundary import LOWER,UPPER
B=Path(__file__).resolve().parents[1];fk=ContactKinematics('/autodl-fs/data/kangning/icl061_test/robodojo_repo/Assets/Robots/franka/panda.urdf');common=yaml.safe_load((B/'configs/franka.yml').read_text());layout=json.loads((B/'source/pilot_reference/source_layout.json').read_text());out=[];rng=np.random.default_rng(30)
for group in layout['Rigid'].values():
 for inst in group:
  label=inst['label'];p=np.array(inst['default_pos']);side='left' if p[0]<0 else 'right';base=common['robot']['arms'][side]['base_pos']+common['robot']['arms'][side]['base_quat_wxyz'];home=common['robot']['arms'][side]['initial_joint_pos'];yaw=Rotation.from_quat(np.array(inst['default_ori'])[[1,2,3,0]]).as_euler('xyz')[2];found=[]
  for tilt,delta in itertools.product([0.,.4,-.4,.7,-.7],[0.,np.pi,np.pi/2,-np.pi/2]):
   tool=Rotation.from_euler('z',yaw+delta).as_matrix()@Rotation.from_euler('y',tilt).as_matrix()@np.diag([1.,-1.,-1.]);goal=p+[0,0,.002]-tool@np.array([0,0,.1034])
   def f(q):
    x,r=fk.fk(q,base);return np.r_[x-goal,.2*Rotation.from_matrix(tool.T@r).as_rotvec()]
   for seed in [np.array(home),rng.uniform(LOWER+.01,UPPER-.01),rng.uniform(LOWER+.01,UPPER-.01)]:
    r=least_squares(f,seed,bounds=(LOWER+.0001,UPPER-.0001),max_nfev=90)
    if np.linalg.norm(f(r.x)[:3])<.003 and np.linalg.norm(f(r.x)[3:])<.005:
     found.append({'tilt_rad':tilt,'yaw_delta_rad':delta,'joints':r.x.tolist()});break
   if found and tilt==0:break
  out.append({'label':label,'arm':side,'reachable':bool(found),'solutions':found});print(label,'reachable',bool(found),'first',found[0] if found else None,flush=True)
(B/'reports/source_reachability_cpu.json').write_text(json.dumps({'scope':'geometric FK/IK only, no collision or physics success','objects':out},indent=2))
