import json,numpy as np
from scipy.spatial.transform import Rotation
planner=c.rm.planner[c.robots['right'].robot_name];config=planner.ik_solver.kinematics.config.kinematics_config
mapping=config.link_sphere_idx_map.detach().cpu().numpy();index=config.link_name_to_idx_map['panda_link6'];mask=mapping==index
base=np.asarray(c.robots['right'].entity_origin_pose);baseR=Rotation.from_quat(base[[4,5,6,3]]).as_matrix()
original=[json.loads(x) for x in (TASK/'attempts/clean_episode_017_20261119T061033Z/task_trace.jsonl').read_text().splitlines()]
probes=json.loads((TASK/'reports/layout017_insertion_diagnosis.json').read_text());success=probes[-1]
for kind,rows in [('original',original),('success',success['history'])]:
 for row in rows:
  frame=row.get('frame_idx',row.get('frame'))
  if row['phase'].startswith('tube1_insert') and frame%10==0:
   q=row['joint_targets_rad']['right'] if kind=='original' else row['targets']['right']
   fk=planner.ik_solver.compute_kinematics(planner._build_joint_state(np.asarray(q)));spheres=fk.robot_spheres.detach().cpu().numpy().reshape(-1,4);world=spheres[:,:3]@baseR.T+base[:3]
   print('TABLE_CLEARANCE',kind,frame,float(np.min(world[mask,2]-spheres[mask,3]))-.765,flush=True)
