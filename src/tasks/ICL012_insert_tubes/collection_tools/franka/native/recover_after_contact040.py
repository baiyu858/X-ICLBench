import json
(TASK/'reports/layout040_rigid_labels.json').write_text(json.dumps({label:obj.prim_path for label,obj in c.rigid.items()},indent=2))
import importlib.util,json,numpy as np
spec=importlib.util.spec_from_file_location('icl012_control',TASK/'code/control.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
expected=json.loads((TASK/'attempts/clean_episode_040_20261119T110840Z/task_trace.jsonl').open().readline())['tubes']
for attempt in range(3):
 c=module.Control(globals());c.reset('clean/episode_040');c.env.sim.sim.forward();c.env.render();c.tick('diagnosis_recovery_readback',1)
 errors={label:float(np.linalg.norm(c.pose(label)[0]-np.asarray(expected[label]['tip']))) for label in c.rigid}
 print('RECOVERY_SOURCE_READBACK',attempt,errors,flush=True)
 if max(errors.values())<.003:break
assert max(errors.values())<.003,errors
c.health()
(TASK/'reports/contact_diagnosis_recovery.json').write_text(json.dumps({'source':'clean/episode_040','errors_m':errors,'healthy':True},indent=2))
