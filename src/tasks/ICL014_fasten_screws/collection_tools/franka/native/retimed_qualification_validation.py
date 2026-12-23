"""Prove a shortened physical schedule follows an accepted qualified path."""
from pathlib import Path
import json,hashlib,gzip,math,numpy as np
import hotload
plan_matches=hotload.load('layout_identity',Path(__file__).resolve().parent/'layout_identity.py').plan_matches

def validate(plan,effective):
 assert plan.get('reference_kind')=='diagnostic' and plan_matches(plan,effective)
 baseline=Path(plan['baseline']);result=json.loads((baseline/'result.json').read_text());assert result.get('accepted')
 path=baseline/'trajectory.jsonl';raw=path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes())
 assert hashlib.sha256(raw).hexdigest()==plan['source_trace_sha256']
 trace=[json.loads(line) for line in raw.decode().splitlines() if line.strip()];frames=plan['frames_data'];n=len(trace)
 assert result['frames']==n and n<=3600 and 60<=len(frames)==plan['frames']<=2400
 assert all(frame['phase']=='final_stable' for frame in trace[-60:]) and all(frame['phase']=='final_stable' for frame in frames[-60:])
 for frame in trace[-60:]:assert all(pair['xy_m']<.003 and pair['axis_deg']<15 and pair['depth_m']>=.008 for pair in frame['pairs'])
 for side,joints in result['home_measured'].items():assert np.max(np.abs(np.asarray(joints)-np.asarray(result['home_targets'][side])))<.05
 previous=-1.;source_targets=np.asarray([row['target'] for row in trace])
 for planned in frames:
  at=planned['source_frame'];assert math.isfinite(at) and previous<at<=n-1;previous=at
  first=int(math.floor(at));last=int(math.ceil(at));expected=source_targets[first]+(source_targets[last]-source_targets[first])*(at-first)
  assert np.allclose(expected,np.asarray(planned['target']),atol=1e-10,rtol=0)
  assert planned['phase']==trace[last]['phase']
 assert frames[-1]['source_frame']==n-1 and np.array_equal(np.asarray(frames[-1]['target']),source_targets[-1])
 cols=np.r_[np.arange(7),np.arange(9,16)];limits=np.tile([2.175]*4+[2.61]*3,2)
 baseline_speed=np.max(np.abs(np.diff(source_targets[:,cols],axis=0)),axis=0)*30
 speed=np.max(np.abs(np.diff(np.asarray([row['target'] for row in frames])[:,cols],axis=0)),axis=0)*30
 assert np.all(speed<=np.maximum(limits,baseline_speed)+.003)
 return {'passed':True,'qualification_frames':n,'formal_frames':len(frames),'formal_duration_s':len(frames)/30,'source_trace_sha256':plan['source_trace_sha256'],'all_targets_on_qualified_path':True,'joint_slew_envelope_passed':True,'final60stable_frames_preserved':True,'video_speed_change_used':False,'physical_capture_and_independent_acceptance_required':True}
