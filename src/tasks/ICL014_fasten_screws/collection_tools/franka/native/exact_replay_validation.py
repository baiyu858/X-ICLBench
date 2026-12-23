"""Validate exact raw qualified target schedules before formal media opens."""
from pathlib import Path
import json,hashlib,gzip,numpy as np
import hotload
plan_matches=hotload.load('layout_identity',Path(__file__).resolve().parent/'layout_identity.py').plan_matches

def validate(plan,effective,baseline_override=None):
 if plan.get('reference_kind')=='accepted_capture':
  import hotload
  reference=hotload.load('accepted_capture_reference',Path(__file__).resolve().parent/'accepted_capture_reference.py')
  return reference.validate(plan,effective,baseline_override)
 assert plan.get('reference_kind')=='diagnostic','Exact mode requires measured qualification trace'
 assert plan_matches(plan,effective),'Exact replay effective layout mismatch'
 baseline=Path(baseline_override) if baseline_override is not None else Path(plan['baseline'])
 result=json.loads((baseline/'result.json').read_text());assert result.get('accepted')
 path=baseline/'trajectory.jsonl';raw=path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes())
 assert hashlib.sha256(raw).hexdigest()==plan['source_trace_sha256']
 trace=[json.loads(line) for line in raw.decode().splitlines() if line.strip()];frames=plan['frames_data'];n=len(trace)
 assert 60<=n<=2400 and result['frames']==n and plan['frames']==n and len(frames)==n,'Exact mode cannot retime, trim or extend the qualification'
 for index,(source,planned) in enumerate(zip(trace,frames)):
  assert source['frame_idx']==index and planned['source_frame']==index and source['phase']==planned['phase'],'Exact replay frame/phase mismatch'
  assert np.array_equal(np.asarray(source['target']),np.asarray(planned['target'])),'Exact replay joint/gripper target mismatch'
 assert all(frame['phase']=='final_stable' for frame in trace[-60:])
 for frame in trace[-60:]:
  assert all(pair['xy_m']<.003 and pair['axis_deg']<15 and pair['depth_m']>=.008 for pair in frame['pairs'])
 for side,joints in result['home_measured'].items():assert np.max(np.abs(np.asarray(joints)-np.asarray(result['home_targets'][side])))<.05
 return {'passed':True,'frames':n,'duration_s':n/30,'source_trace_sha256':plan['source_trace_sha256'],'qualification_policy':result.get('qualification_policy'),'original_timing_preserved':True,'all_joint_gripper_targets_identical':True,'source_frame_sequence_identical':True,'effective_layout_matched':True,'final60_qualified_frames_verified':True}
