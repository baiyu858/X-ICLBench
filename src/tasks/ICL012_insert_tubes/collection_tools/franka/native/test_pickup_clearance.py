import json,numpy as np
from pathlib import Path
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from pickup_clearance import PickupRackClearance
p=Path(__file__).resolve().parent.parent
for case,attempt in [('024','clean_episode_024_20261119T072413Z'),('017','clean_episode_017_20261119T061033Z')]:
 a=p/'attempts'/attempt;cfg=json.loads((a/'effective_scene.json').read_text());obj=cfg['runtime_layout']['Geometry']['test_tube_slot'][0]
 c=SimpleNamespace(TASK=p,robots={'right':SimpleNamespace(entity_origin_pose=[.35,-.45,.765,.70710678,0,0,.70710678])},grips={'right':.04},rack_repair=json.loads((a/'rack_repair.json').read_text()),slotp=np.asarray(obj['default_pos']),slotR=Rotation.from_quat(np.asarray(obj['default_ori'])[[1,2,3,0]]).as_matrix())
 guard=PickupRackClearance(c);rows=[json.loads(l) for l in (a/'task_trace.jsonl').read_text().splitlines()];selected=[r for r in rows if r['phase'].startswith('tube1_descend')]
 result=guard.collision('right',[r['joint_targets_rad']['right'] for r in selected]);print('PICKUP_RACK_CHECK',case,result,flush=True)

# A successfully completed, motor-only probe supplies a non-colliding held insertion.
probes=json.loads((p/'reports/layout017_insertion_diagnosis.json').read_text());c.grips['right']=0.
qs=[x['targets']['right'] for x in probes[-1]['history'] if x['phase'].startswith('tube1_insert')]
print('HELD_INSERTION_SUCCESS_REGRESSION',guard.collision('right',qs),flush=True)
