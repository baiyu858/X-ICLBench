from pathlib import Path
import json,hashlib,numpy as np,pyarrow.parquet as pq,math
import sys
from layout_identity import layout_sha256,adjustments_valid
B=Path(__file__).resolve().parents[1];rel=sys.argv[1];A=B/'runtime/qualification'/rel
validation=json.loads((A/'result.json').read_text());assert validation['accepted']
trace_path=A/'trajectory.jsonl';trace_raw=trace_path.read_bytes() if trace_path.exists() else __import__('gzip').decompress(trace_path.with_suffix('.jsonl.gz').read_bytes())
trace=[json.loads(s) for s in trace_raw.decode().splitlines()];rows=trace
assert len(trace)==validation['frames'] and len(trace)>=60
for f in trace[-60:]:
 assert f['phase']=='final_stable'
 for pair in f['pairs']:assert pair['xy_m']<.003 and pair['axis_deg']<15 and pair['depth_m']>=.008
for side,values in validation['home_measured'].items():assert np.max(np.abs(np.array(values)-validation['home_targets'][side]))<.05
q=np.array([r['target'] for r in rows]);cols=np.array([*range(7),*range(9,16)]);limits=np.tile([2.175]*4+[2.61]*3,2)
# Prefer the smallest necessary change. A trajectory four frames over80s
# must not lose hundreds of contact/grasp frames through global retiming.
remaining=max(0,len(rows)-2400);static_reductions={};groups=[];at=0
while at<len(rows):
 end=at+1
 while end<len(rows) and trace[end]['phase']==trace[at]['phase']:end+=1
 groups.append((at,end,trace[at]['phase']));at=end
for rank in (0,1,2):
 for first,end,phase in groups:
  eligible=(rank==0 and phase=='initial_source_state') or (rank==1 and phase.startswith('both_arms_home_') and phase.endswith('_settle')) or (rank==2 and phase.endswith('_home_settle'))
  minimum=2 if rank==0 else 6
  if not eligible or not remaining or not np.all(np.abs(q[first:end]-q[first])<1e-10):continue
  if first and not np.all(np.abs(q[first-1]-q[first])<1e-10):continue
  reduction=min(remaining,max(0,end-first-minimum));static_reductions[first]=reduction;remaining-=reduction
minimal_static_retime=len(rows)>2400 and remaining==0
segments=[];output=[];i=0;prev=q[0]
while i<len(rows):
 j=i+1;phase=trace[i]['phase']
 while j<len(rows) and trace[j]['phase']==phase:j+=1
 n=j-i;cap=n;factor=1.
 if phase.endswith('_settle'):
  if '_air_' in phase:cap=n
  elif '_entry_correction' in phase:cap=9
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
 m=n-static_reductions.get(i,0) if minimal_static_retime else (n if len(rows)<=2400 else min(n,m))
 for t in np.linspace(0,n,m+1)[1:]:
  state=np.array([np.interp(t,np.arange(n+1),pts[:,k]) for k in range(18)])
  output.append({'phase':phase,'source_frame':float(i-1+t),'target':state.tolist()})
 segments.append({'phase':phase,'source_first_frame':i,'source_frames':n,'output_frames':m,'factor':n/m});prev=q[j-1];i=j
arr=np.array([r['target'] for r in output]);vel=np.max(np.abs(np.diff(arr[:,cols],axis=0)),axis=0)*30;baseline_velocity=np.max(np.abs(np.diff(q[:,cols],axis=0)),axis=0)*30;assert np.all(vel<=np.maximum(limits,baseline_velocity)+.003),(vel,baseline_velocity)
meta={'baseline':str(A),'source_episode':validation['source_episode'],'reference_kind':'diagnostic','source_action_sha256':hashlib.sha256(trace_raw).hexdigest(),'source_trace_sha256':hashlib.sha256(trace_raw).hexdigest(),'source_layout_sha256':json.loads((A/'result.json').read_text())['source_layout_sha256'],'baseline_duration_s':len(rows)/30,'frames':len(output),'duration_s':len(output)/30,'joint_velocity_limits_rad_s':limits.tolist(),'max_command_joint_velocity_rad_s':vel.tolist(),'baseline_max_command_joint_velocity_rad_s':baseline_velocity.tolist(),'velocity_policy':'No new command slew peak beyond baseline; motion segments are not sped beyond Panda nominal speed. Original target changes from measured-seed restarts retained, actuator parameters unchanged.','segments':segments,'frames_data':output,'posthoc_speedup':False,'physics_dt_s':.004,'camera_fps':30}
qualified_effective=json.loads((A/'effective_scene.json').read_text());current_effective=json.loads((B/'inputs/franka'/rel/'effective_scene.json').read_text())
assert adjustments_valid(qualified_effective) and layout_sha256(qualified_effective)==layout_sha256(current_effective)
meta['effective_layout_sha256']=layout_sha256(qualified_effective)
meta['minimal_static_hold_retime']=minimal_static_retime
if minimal_static_retime:meta['removed_static_hold_frames']=sum(static_reductions.values())
(B/'inputs/franka'/rel/'replay_plan.json').write_text(json.dumps(meta,separators=(',',':')))
print(json.dumps({k:meta[k] for k in ['frames','duration_s','max_command_joint_velocity_rad_s']}));print('savings',len(rows)/30-meta['duration_s'])
