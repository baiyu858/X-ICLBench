import importlib.util,json,time,numpy as np
from scipy.spatial.transform import Rotation
assert c.source_case=='clean/episode_028' and not c.capture and c.pose('tube1')[0][2]>.9
spec=importlib.util.spec_from_file_location('icl012_postgrasp_candidate_v2',TASK/'code/postgrasp_corridor_candidate.py');candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
started=time.monotonic();error=None
try:
 from pickup_clearance import PickupRackClearance
 c.pickup_rack_clearance=PickupRackClearance(c)
 c.report['assignments']=[dict(tube='tube0')]
 upright=c.pose('tube1')[1]
 from scipy.spatial.transform import Rotation
 axis=upright[:,1];cross=np.cross(axis,[0,0,1]);angle=np.arccos(np.clip(axis[2],-1,1));upright=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-9)*angle).as_matrix()@upright
 upright=candidate.ensure_corridor(c,'right','tube1',c.holes[5],upright)
 align=c.holes[5]+np.array([0,0,.025])
 for correction in range(4):
  c.object_move('right','tube1',align,upright,'diagnostic_align'+str(correction),duration=.22)
  measured,mR=c.pose('tube1')
  if np.linalg.norm(measured-align)<.0015 and np.linalg.norm(mR[:,1]-[0,0,1])<.02:break
 else:raise RuntimeError('Diagnostic precise alignment failed')
 c.insert('right','tube1',c.holes[5],upright)
 c.grips['right']=.04;c.tick('diagnostic_release',9)
except Exception as exc:
 error=repr(exc)
 if getattr(c,'poisoned',None):raise
report={'source':'clean/episode_028','probe':'all IK branches after measured postgrasp slip','error':error,'report':c.report,'tube1':c.state('tube1'),'wall_s':time.monotonic()-started,'frames':c.frames}
(TASK/'reports/layout028_postgrasp_branches_probe.json').write_text(json.dumps(report,indent=2));print('POSTGRASP_PROBE_DONE',json.dumps(report),flush=True)
