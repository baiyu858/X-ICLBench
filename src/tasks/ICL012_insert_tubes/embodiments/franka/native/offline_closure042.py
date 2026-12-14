"""Native USD mesh regression against recorded poses; no SimulationApp."""
import json,types,sys
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation
from pxr import Usd
from pickup_clearance import PickupRackClearance
TASK=Path(__file__).resolve().parent.parent
case_number=sys.argv[1] if len(sys.argv)>1 else '042'
assert case_number.isdigit() and len(case_number)==3
attempt=next((TASK/'attempts').glob('clean_episode_'+case_number+'_*'))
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
index=next((i for i,x in enumerate(rows) if x['phase']=='tube0_grasp'),None)
frames=(0,index-1,index,min(index+8,len(rows)-1)) if index is not None else (0,66,67,len(rows)-1)
for frame in frames:
 row=rows[frame]
 c.pose=lambda label:(np.asarray(row['tubes'][label]['tip']),Rotation.from_quat(np.asarray(row['tubes'][label]['quaternion_wxyz'])[[1,2,3,0]]).as_matrix())
 for kind in ('joint_targets_rad','measured_arm_joints_rad'):
  q=row[kind]['left'];default=checker.collision_other_tubes('left',[q],'tube0');explicit=checker.collision_other_tubes('left',[q],'tube0',finger_opening=.04)
  assert default==explicit,'Default opening behavior changed'
  sweep=[{'opening_m':float(gap),'collision':checker.collision_other_tubes('left',[q],'tube0',finger_opening=gap)} for gap in np.linspace(.04,0,17)]
  checks.append({'frame':frame,'phase':row['phase'],'joint_kind':kind,'sweep':sweep})
report={'source':'clean/episode_'+case_number,'method':'native gripper/tube convex SAT at recorded physical tube poses; no motor replay','checks':checks,'default_opening_regression_passed':True}
(TASK/'reports'/('layout'+case_number+'_closure_mesh_regression.json')).write_text(json.dumps(report,indent=2))
print(json.dumps({'source':report['source'],'default_opening_regression_passed':True,'hits':[{'frame':x['frame'],'kind':x['joint_kind'],'sweep':[y for y in x['sweep'] if y['collision']]} for x in checks]}))
