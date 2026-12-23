import importlib.util,json,time,numpy as np
from pathlib import Path
def load_local(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
controller=load_local('control');candidate=load_local('postgrasp_corridor_candidate');c=controller.Control(globals());c.reset('clean/episode_028')
rows=[json.loads(line) for line in (TASK/'attempts/clean_episode_028_20261119T081303Z/task_trace.jsonl').read_text().splitlines()]
c.env.sim.sim.forward();c.env.render();c.tick('diagnostic_pose_readback',1)
errors={label:float(np.linalg.norm(c.pose(label)[0]-np.asarray(rows[0]['tubes'][label]['tip']))) for label in c.rigid};assert max(errors.values())<.003,errors
c.frames=0;c.step=0;started=time.monotonic();error=None
try:
 for row in rows[:562]:
  c.targets={side:np.asarray(q) for side,q in row['joint_targets_rad'].items()};c.grips=dict(row['gripper_target_m']);c.tick(row['phase'])
  if c.frames%5==0:c.env.sim.sim.forward();c.env.render()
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
report={'source':'clean/episode_028','initial_errors_m':errors,'error':error,'report':c.report,'tube1':c.state('tube1'),'wall_s':time.monotonic()-started,'frames':c.frames}
(TASK/'reports/layout028_postgrasp_probe.json').write_text(json.dumps(report,indent=2));print('POSTGRASP_PROBE_DONE',json.dumps(report),flush=True)
