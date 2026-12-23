import json,numpy as np
assert c.source_case=='clean/episode_037' and not c.capture
assert np.max(np.abs(np.asarray(path['position'][-1])-np.asarray(joints)))<.01
seed={'source':'clean/episode_037','turn_deg':turn,'high_joints_rad':np.asarray(joints).tolist(),'high_path_last_joints_rad':np.asarray(path['position'][-1]).tolist(),'high_object_tip_m':high.tolist(),'final_tubes':{k:c.state(k) for k in c.rigid},'frames':c.frames,'motions':c.report['motions'][-6:]}
(TASK/'reports/layout037_successful_high_seed.json').write_text(json.dumps(seed,indent=2));print('QUALIFIED_HIGH_SEED',json.dumps(seed),flush=True)
