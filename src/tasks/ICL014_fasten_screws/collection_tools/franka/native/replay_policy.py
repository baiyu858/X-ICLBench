"""Source-specific physical replay of the independently validated Franka path."""
import json,hashlib,time
from pathlib import Path
import numpy as np
import hotload
plan_matches=hotload.load('layout_identity',Path(__file__).resolve().parent/'layout_identity.py').plan_matches

def check_lift(c,nut,origin):
 delta=float(c.pose(nut)[0][2]-origin[2])
 c.report.setdefault('replay_lift_checkpoints',[]).append({'nut':nut,'frame':c.frames,'measured_lift_m':delta})
 if delta<.045:raise RuntimeError('Physical grasp did not lift during replay '+nut+': '+str(delta))

def check_released(c,i):
 metric=c.metric(i);c.report.setdefault('replay_release_checkpoints',[]).append(dict(frame=c.frames,**metric))
 if metric['xy_m']>=.003 or metric['axis_deg']>=15 or metric['depth_m']<.008:raise RuntimeError('Released pair failed source physical contract during replay '+str(metric))

def run(c):
 began=time.perf_counter();path=c.TASK/'inputs/franka'/c.effective['delivery_relative']/'replay_plan.json';raw=path.read_bytes();plan=json.loads(raw);baseline=Path(plan['baseline'])
 assert plan['source_layout_sha256']==c.report['source_layout_sha256']
 assert plan_matches(plan,c.effective),'Replay plan effective layout mismatch'
 if plan.get('reference_kind')=='accepted_capture':
  proof=hotload.load('accepted_capture_reference',c.TASK/'code/accepted_capture_reference.py').validate(plan,c.effective)
  c.report['accepted_capture_reference_validation']=proof
 elif plan.get('reference_kind')=='diagnostic':
  trace_path=baseline/'trajectory.jsonl';trace_raw=trace_path.read_bytes() if trace_path.exists() else __import__('gzip').decompress(trace_path.with_suffix('.jsonl.gz').read_bytes())
  assert hashlib.sha256(trace_raw).hexdigest()==plan['source_trace_sha256']
  assert json.loads((baseline/'result.json').read_text())['accepted']
  if json.loads((baseline/'result.json').read_text())['frames']>2400:
   proof=hotload.load('retimed_qualification_validation',c.TASK/'code/retimed_qualification_validation.py').validate(plan,c.effective)
   c.report['retimed_qualification_validation']=proof
 else:
  assert hashlib.sha256((baseline/'action.parquet').read_bytes()).hexdigest()==plan['source_action_sha256']
  assert hashlib.sha256((baseline/'task_trace.jsonl').read_bytes()).hexdigest()==plan['source_trace_sha256']
  assert json.loads((baseline/'validation.json').read_text())['passed']
 assert plan['frames']==len(plan['frames_data'])<=2400
 c.report.update(motion_policy=('Exact physical replay of qualified Franka joint/gripper targets at original timing; no retiming, object pose edits or video speed changes' if c.report.get('exact_qualified_replay_requested') else 'Physical replay of verified Franka joint/gripper targets, shortened waits and bounded phase retiming; no object pose edits or video speed changes'),physical_clock_limit_s=80,duration_limit_s=80,slow_transition_per_source_workflow=False,replay_baseline_duration_s=plan['baseline_duration_s'],replay_plan_sha256=hashlib.sha256(raw).hexdigest(),planning_profile={'frozen_trajectory_prepare':{'calls':1,'wall_s':time.perf_counter()-began}},new_motion_planner_calls=0)
 reference={k:v for k,v in plan.items() if k!='frames_data'};(c.out/'replay_reference.json').write_text(json.dumps(reference,indent=2));c.save()
 lift_origins={};lift_checked=set();released_checked=set()
 for frame in plan['frames_data']:
  phase=frame['phase']
  for i in range(3):
   nut='nut'+str(i)
   if phase==nut+'_lift' and nut not in lift_origins:lift_origins[nut]=c.pose(nut)[0].copy()
   if phase==nut+'_transfer' and nut in lift_origins and nut not in lift_checked:
    check_lift(c,nut,lift_origins[nut]);lift_checked.add(nut)
   if ((i<2 and phase in ('nut'+str(i+1)+'_approach','nut'+str(i+1)+'_handoff_donor_approach')) or phase=='final_stable') and i not in released_checked:
    check_released(c,i);released_checked.add(i)
  targets=np.asarray(frame['target'])
  for start,side in [(0,'left'),(9,'right')]:
   c.targets[side]=targets[start:start+7].copy();assert abs(targets[start+7]-targets[start+8])<1e-6;c.grips[side]=float(targets[start+7])
  c.tick(frame['phase'])
 c.report['replay_final_pairs']=[c.metric(i) for i in range(3)];c.save()
