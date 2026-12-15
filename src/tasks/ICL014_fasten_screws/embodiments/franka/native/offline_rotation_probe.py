import json,yaml,numpy as np,pyarrow.parquet as pq
from pathlib import Path
from scipy.spatial.transform import Rotation
from contact_kinematics import ContactKinematics
B=Path(__file__).resolve().parents[1];p=B/'attempts/clean_episode000_20261118T220722';index=305
j=pq.read_table(p/'joint.parquet').to_pylist()[index];seed=np.array([j[f'right_arm_joint_states_{i}'] for i in range(7)]);base=np.asarray(json.loads((p/'actual_scene.json').read_text())['robot_bases']['right']);fk=ContactKinematics(yaml.safe_load((B/'runtime/franka_curobo.yml').read_text())['robot_cfg']['kinematics']['urdf_path']);hp,hr=fk.fk(seed,base);np_=np.array(json.loads((p/'task_trace.jsonl').read_text().splitlines()[index])['pairs'][0]['position']);rel=hr.T@(np_-hp);rows=[]
for deg in range(5,271,5):
 rot=Rotation.from_rotvec([0,0,-np.radians(deg)]).as_matrix()@hr;goal=np_-[0,0,.003*deg/360]-rot@rel
 try:q=fk.solve(seed,goal,rot,base);rows.append({'degrees':deg,'max_joint_step':float(np.max(abs(q-seed)))});seed=q
 except Exception as e:rows.append({'degrees':deg,'error':str(e)});break
(B/'reports/offline_rotation_range.json').write_text(json.dumps(rows,indent=2));print(rows[-5:])
