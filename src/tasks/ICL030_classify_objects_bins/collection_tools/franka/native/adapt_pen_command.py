import copy,json,numpy as np
from scipy.spatial.transform import Rotation
assert not c.capture
original=json.loads((c.TASK/'source/x5/clean/episode_000/source_layout.json').read_text())
original_pen=next(i for group in original['Rigid'].values() for i in group if i['label']=='cat1_1')
q=original_pen['default_ori'];adjusted=Rotation.from_euler('z',-np.pi/3)*Rotation.from_quat(np.asarray(q)[[1,2,3,0]]);quat=adjusted.as_quat()[[3,0,1,2]].tolist()
for group in c.layout['Rigid'].values():
 for inst in group:
  if inst['label']=='cat1_1':inst['default_ori']=quat;inst['qpos']=quat
c.effective['effective_layout']=copy.deepcopy(c.layout)
c.effective['action_overrides']={'arms':{'cat1_1':'left'}}
c.effective['semantic_preserving_adjustments']=[{'object':'cat1_1','position_changed':False,'world_yaw_offset_rad':-np.pi/3,'original_quaternion_wxyz':q,'effective_quaternion_wxyz':quat,'reason':'Repeated original-pose route failures and perpendicular jaw branch failed physical grip; preserve category/count/bin/source position','authority':'workflow clause2 and latest user semantic acceptance clarification'}]
(c.TASK/'inputs/franka/clean/episode000/effective_scene.json').write_text(json.dumps(c.effective,indent=2))
(c.TASK/'reports/pilot_pen_pose_adaptation.json').write_text(json.dumps(c.effective['semantic_preserving_adjustments'],indent=2))
exec(compile((c.TASK/'code/reset_pilot_command.py').read_text(),'reset_pilot','exec'),globals())
