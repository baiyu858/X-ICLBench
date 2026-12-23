import json,yaml,numpy as np,pyarrow.parquet as pq
from pathlib import Path
from scipy.spatial.transform import Rotation
from contact_kinematics import ContactKinematics
B=Path(__file__).resolve().parents[1];p=B/'attempts/clean_episode000_20261118T220722';index=305
j=pq.read_table(p/'joint.parquet').to_pylist()[index];seed=np.array([j[f'right_arm_joint_states_{i}'] for i in range(7)]);base=np.asarray(json.loads((p/'actual_scene.json').read_text())['robot_bases']['right']);fk=ContactKinematics(yaml.safe_load((B/'runtime/franka_curobo.yml').read_text())['robot_cfg']['kinematics']['urdf_path']);hp,hr=fk.fk(seed,base);np_=np.array(json.loads((p/'task_trace.jsonl').read_text().splitlines()[index])['pairs'][0]['position']);rel=hr.T@(np_-hp);rows=[]
original=seed.copy();results=[]
for initial in [120,150,170]:
 seed=original.copy();error=None
 for deg in range(5,initial+1,5):
  rot=Rotation.from_rotvec([0,0,np.radians(deg)]).as_matrix()@hr
  try:seed=fk.solve(seed,hp,rot,base)
  except Exception as e:error=str(e);break
 if error:results.append({'initial_ccw':initial,'approach_error':error});continue
 start_rot=rot;start_hp=hp.copy();start_rel=start_rot.T@(np_-start_hp)
 for deg in range(5,361,5):
  rot=Rotation.from_rotvec([0,0,-np.radians(deg)]).as_matrix()@start_rot;goal=np_-[0,0,.003*deg/360]-rot@start_rel
  try:seed=fk.solve(seed,goal,rot,base)
  except Exception as e:results.append({'initial_ccw':initial,'max_cw':deg-5,'error':str(e)});break
print(results)
(B/'reports/offline_reoriented_rotation_range.json').write_text(json.dumps(results,indent=2))
