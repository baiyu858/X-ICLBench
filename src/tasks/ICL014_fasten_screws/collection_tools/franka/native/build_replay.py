from pathlib import Path
import json,hashlib,numpy as np,pyarrow.parquet as pq,math
B=Path(__file__).resolve().parents[1];A=B/'attempts/clean_episode000_20261118T235133'
validation=json.loads((A/'validation.json').read_text());assert validation['passed']
rows=pq.read_table(A/'action.parquet').to_pylist();trace=[json.loads(s) for s in (A/'task_trace.jsonl').read_text().splitlines()];assert len(rows)==len(trace)==2979
q=np.array([[r[f'{side}_joint_target_{j}'] for side in ['left','right'] for j in range(9)] for r in rows]);cols=np.array([*range(7),*range(9,16)]);limits=np.tile([2.175]*4+[2.61]*3,2)
segments=[];output=[];i=0;prev=q[0]
while i<len(rows):
 j=i+1;phase=trace[i]['phase']
 while j<len(rows) and trace[j]['phase']==phase:j+=1
 n=j-i;cap=n;factor=1.
 if phase.endswith('_settle'):
  if '_entry_correction' in phase:cap=9
  elif '_thread' in phase:cap=6
  elif '_tighten_' in phase:cap=6
  elif any(k in phase for k in ['_ratchet_reset','_preorient_settle']):cap=3
  elif any(k in phase for k in ['_approach','_transfer','_home']):cap=6
  elif '_recenter' in phase:cap=2
  else:cap=2
 elif phase.endswith('_entry_converge'):cap=8
 elif phase.endswith('_preorient_regrasp'):cap=8
 elif phase.endswith('_ratchet_regrasp'):cap=6
 elif phase.endswith('_grasp'):cap=11
 elif phase.endswith(('_preorient_open','_ratchet_open')):cap=6
 elif phase.endswith('_release'):cap=7
 elif phase.endswith(('_descend','_lift','_retreat')):factor=1.5
 elif phase.endswith('_approach'):factor=1.15
 elif phase.endswith('_home'):factor=1.03
 pts=np.vstack([prev,q[i:j]]);velocity=np.max(np.abs(np.diff(pts[:,cols],axis=0)),axis=0)*30
 allowed=float(np.min(np.divide(limits,velocity,out=np.full_like(velocity,np.inf),where=velocity>1e-8)))
 target=max(1,min(cap,int(math.ceil(n/factor))));m=max(target,int(math.ceil(n/max(allowed,1e-6)))) if np.any(velocity>1e-8) else target
 # Never add frames solely to correct tiny float32 baseline velocity rounding.
 m=min(n,m)
 for t in np.linspace(0,n,m+1)[1:]:
  state=np.array([np.interp(t,np.arange(n+1),pts[:,k]) for k in range(18)])
  output.append({'phase':phase,'source_frame':float(i-1+t),'target':state.tolist()})
 segments.append({'phase':phase,'source_first_frame':i,'source_frames':n,'output_frames':m,'factor':n/m});prev=q[j-1];i=j
arr=np.array([r['target'] for r in output]);vel=np.max(np.abs(np.diff(arr[:,cols],axis=0)),axis=0)*30;baseline_velocity=np.max(np.abs(np.diff(q[:,cols],axis=0)),axis=0)*30;assert np.all(vel<=np.maximum(limits,baseline_velocity)+.003),(vel,baseline_velocity)
meta={'baseline':str(A),'source_episode':'clean/seed_000312','source_action_sha256':hashlib.sha256((A/'action.parquet').read_bytes()).hexdigest(),'source_trace_sha256':hashlib.sha256((A/'task_trace.jsonl').read_bytes()).hexdigest(),'source_layout_sha256':json.loads((A/'result.json').read_text())['source_layout_sha256'],'baseline_duration_s':99.3,'frames':len(output),'duration_s':len(output)/30,'joint_velocity_limits_rad_s':limits.tolist(),'max_command_joint_velocity_rad_s':vel.tolist(),'baseline_max_command_joint_velocity_rad_s':baseline_velocity.tolist(),'velocity_policy':'No new command slew peak beyond baseline; motion segments are not sped beyond Panda nominal speed. Original target changes from measured-seed restarts retained, actuator parameters unchanged.','segments':segments,'frames_data':output,'posthoc_speedup':False,'physics_dt_s':.004,'camera_fps':30}
(B/'inputs/franka/clean/episode000/replay_plan.json').write_text(json.dumps(meta,separators=(',',':')))
print(json.dumps({k:meta[k] for k in ['frames','duration_s','max_command_joint_velocity_rad_s']}));print('savings',99.3-meta['duration_s'])
