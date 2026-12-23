"""Independent source-bound physical, clock, data and decoded-video acceptance."""
import sys,json,hashlib,subprocess,zipfile,os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
T=Path(__file__).resolve().parents[1];sys.path[:0]=[str(T/'code'),'/autodl-fs/data/kangning']
def dump(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def validate(p):
 from icl061_finalize import finalize
 from franka_config.t32_json import align_episode,validate_json
 from validate_storage_v2 import validate_storage
 from icl061_modalities import VIDEO_FILES
 p=Path(p);r=json.loads((p/'result.json').read_text());assert r['status']=='completed' and r['writers_closed']
 row=json.loads((p/'source_correspondence.json').read_text());n=r['frames'];limit=row['duration_limit_s']
 assert hashlib.sha256(Path(row['source_evidence'],'result.json').read_bytes()).hexdigest()==row['source_result_sha256']
 assert (p/'franka_config_input.yml').read_bytes()==(T/'configs/franka.yml').read_bytes()
 assert json.loads((p/'layout.json').read_text())['Table']==row['selected_layout']['Table']
 assert json.loads((p/'stage_validation.json').read_text())['passed']
 assert json.loads((p/'initial_pose_validation.json').read_text())['passed']
 if not (p/'video_alignment.json').exists():finalize(p,n)
 if not (p/'franka_metadata.json').exists():align_episode(p)
 r=json.loads((p/'result.json').read_text());m=json.loads((p/'modalities.json').read_text())
 if 'video_frames' not in r:
  r.update(video_frames=m['frames'],camera_videos=m['camera_metadata'],parquet_validation=dict(passed=True,frames=m['frames'],parquet_rows=m['parquet_rows'],metadata='modalities.json'),modalities=m);dump(p/'result.json',r)
 dump(p/'public_json_validation.json',validate_json(p));storage=validate_storage(p)
 timeline=[json.loads(v) for v in (p/'video_frames.jsonl').read_text().splitlines()]
 labels=row['sequence_labels'];completed=[];pending=None;events=[];last_step=-1
 for line in (p/'button_physics.jsonl').open():
  state=json.loads(line);step=state['step'];assert step==last_step+1,(step,last_step);last_step=step
  for label,j in state['buttons'].items():
   ratio=(j['position']-j['lower'])/(j['upper']-j['lower'])
   if ratio<.5:
    if pending is None:
     assert len(completed)<4 and label==labels[len(completed)],('out_of_order',step,label,completed)
     pending=label;events.append(dict(step=step,label=label,event='pressed',ratio=ratio))
    else:assert label==pending,('simultaneous_press',step)
   elif label==pending and ratio>.9:
    completed.append(label);events.append(dict(step=step,label=label,event='released',ratio=ratio));pending=None
 assert completed==labels and pending is None
 assert last_step==timeline[-1]['step']
 videos={}
 for filename in VIDEO_FILES.values():
  probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=duration,width,height,r_frame_rate,nb_read_frames','-of','json',str(p/filename)],text=True))['streams'][0]
  assert int(probe['nb_read_frames'])==n and (probe['width'],probe['height'])==(640,480) and probe['r_frame_rate']=='30/1'
  assert float(probe['duration'])<=limit+1e-6,(filename,probe['duration'],limit)
  subprocess.run(['ffmpeg','-v','error','-xerror','-threads','2','-i',str(p/filename),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=180)
  videos[filename]=probe
 from validate_render_motion import validate_render_motion
 render_motion=validate_render_motion(p,n)
 common=__import__('yaml').safe_load((p/'franka_config_input.yml').read_text());joints=pq.read_table(p/'joint.parquet');home={}
 for side in ['left','right']:
  q=np.column_stack([joints[f'{side}_arm_joint_states_{i}'].to_numpy() for i in range(7)])
  expected=common['robot']['arms'][side]['initial_joint_pos'];err=float(np.max(np.abs(q[-61:]-expected)))
  assert err<.06,(side,'home_error',err)
  home[side]=err
 assert len(timeline)>=61 and timeline[-1]['timestamp']-timeline[-61]['timestamp']>=1.996
 result=dict(passed=True,source_episode=row['source_episode'],source_identifier=row['source_episode'].rsplit('/',1)[1],source_video_duration_s=row['source_video_duration_s'],duration_limit_s=limit,measured_franka_videos=videos,physical_button_events=events,button_trace_complete=True,render_motion=render_motion,raw_physics_ticks=last_step+1,home_error_rad=home,final_settle_s=timeline[-1]['timestamp']-timeline[-61]['timestamp'],storage=storage,visual_review='pending_first_sample' if row['case_id']==0 else 'machine_evidence',clock_policy='250 Hz physics; 30 fps nearest tick, no retime or truncation')
 dump(p/'validation.json',result)
 r.update(accepted=True,status='completed',storage_validation_passed=True,acceptance='source_bound_raw_physics_and_five_video_v1');dump(p/'result.json',r)
 validate_json(p)
 dump(p/'publication_ready.json',dict(accepted=True,source_episode=row['source_episode'],duration_limit_s=limit,frames=n))
 print(json.dumps(dict(passed=True,episode=row['source_episode'],frames=n,duration_s=n/30,limit_s=limit)))
 return result
if __name__=='__main__':validate(Path(sys.argv[1]))
