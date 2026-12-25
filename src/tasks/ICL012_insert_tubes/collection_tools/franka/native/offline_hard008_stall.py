"""Native USD mesh regression against recorded poses; no SimulationApp."""
import json,types,sys
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation
from pxr import Usd
from pickup_clearance import PickupRackClearance
TASK=Path(__file__).resolve().parent.parent
case='hard/episode008'
failure=json.loads((TASK/'reports/failures'/case.replace('/','__')).read_text());attempt=Path(failure['attempt'])
rows=[json.loads(line) for line in (attempt/'task_trace.jsonl').open()]
config=yaml.safe_load((TASK/'configs/franka.yml').read_text())
effective=json.loads((attempt/'effective_scene.json').read_text())
stage=Usd.Stage.CreateInMemory();rigid={}
asset=TASK/'assets/shared/native/Object/RoboDojo/Rigid/test_tube/00002/object.usdz'
for label in ('tube0','tube1','tube2'):
 prim=stage.DefinePrim('/'+label,'Xform');prim.GetReferences().AddReference(str(asset));rigid[label]=types.SimpleNamespace(prim_path='/'+label)
slot=effective['runtime_layout']['Geometry']['test_tube_slot'][0]
c=types.SimpleNamespace(TASK=TASK,stage=stage,rigid=rigid,grips={'left':.04,'right':.04},rack_repair=json.loads((attempt/'rack_repair.json').read_text()),slotp=np.asarray(slot['default_pos']),slotR=Rotation.from_quat(np.asarray(slot['default_ori'])[[1,2,3,0]]).as_matrix(),robots={side:types.SimpleNamespace(entity_origin_pose=config['robot']['arms'][side]['base_pos']+config['robot']['arms'][side]['base_quat_wxyz']) for side in ('left','right')})
checker=PickupRackClearance(c);checks=[]

for frame in [len(rows)-30,len(rows)-15,len(rows)-1]:
 row=rows[frame];c.pose=lambda label:(np.asarray(row['tubes'][label]['tip']),Rotation.from_quat(np.asarray(row['tubes'][label]['quaternion_wxyz'])[[1,2,3,0]]).as_matrix())
 for kind in ('joint_targets_rad','measured_arm_joints_rad'):
  q=row[kind]['left']
  for opening in (.012,.016,.02,.024):
   checks.append({'frame':frame,'phase':row['phase'],'kind':kind,'opening_each_m':opening,'rack':checker.collision('left',[q],finger_opening=opening),'neighbor':checker.collision_other_tubes('left',[q],'tube2',finger_opening=opening)})
report={'source':case,'attempt':str(attempt),'method':'Native mesh SAT at recorded measured/commanded joints; fingers bounded12-24mm each because trace does not contain measured finger coordinates','checks':checks};(TASK/'reports/hard008_third_stall_geometry.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
