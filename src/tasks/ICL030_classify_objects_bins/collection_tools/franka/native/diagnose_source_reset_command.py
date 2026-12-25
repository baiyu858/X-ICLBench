def diagnose_source_reset(c):
 import json,numpy as np,time
 from pathlib import Path
 d={'at':time.time(),'objects':{},'hands':{s:c.hand(s)[0].tolist() for s in c.robots}}
 for label,obj in c.rigid.items():
  p,q=obj.get_world_pose();d['objects'][label]={'native_position':np.asarray(p).tolist(),'observed_position':c.pose(label)[0].tolist(),'velocity':np.asarray(obj.get_linear_velocity()).tolist()}
 d['layout']=[x for g in c.layout['Rigid'].values() for x in g]
 (c.TASK/'reports/source_reset_diagnosis.json').write_text(json.dumps(d,indent=2))
 print('RESET_DIAG',json.dumps(d),flush=True)
diagnose_source_reset(c)
