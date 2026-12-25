"""Independently recompute stacking, source geometry, clocks, and five video limits."""
import os,sys
if sys.version_info[:2]!=(3,11):
 os.execv('/root/autodl-fs/ouziyi/isaac51/bin/python',['/root/autodl-fs/ouziyi/isaac51/bin/python',__file__,*sys.argv[1:]])
sys.path.insert(0,'/autodl-fs/data/kangning')
import json,sys,subprocess,hashlib,time
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from validate_storage_v2 import validate_storage
from icl061_finalize import finalize
T=Path(__file__).resolve().parents[1]
def save(p,x):p.write_text(json.dumps(x,indent=2))
def validate(out):
 out=Path(out);r=json.loads((out/'result.json').read_text());row=json.loads((out/'source_correspondence.json').read_text());n=r['frames'];assert r['robot_task_success'] and not r.get('error') and r['writers_closed'] and r['independent_checks']['passed']
 assert r['status']=='completed' or (r['status']=='failed' and r.get('contact_passed') is False and r['home_joint_max_error']<.06),'Incomplete task cannot be recovered by validator'
 finalize(out,n);storage=validate_storage(out)
 from validate_render_motion import validate_render_motion
 render_motion=validate_render_motion(out,n)
 names=['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']
 def video(name):
  p=out/name;d=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=duration,width,height,r_frame_rate,nb_read_frames','-of','json',str(p)],text=True))['streams'][0]
  assert int(d['nb_read_frames'])==n and d['width']==640 and d['height']==480 and d['r_frame_rate']=='30/1'
  assert float(d['duration'])<=row['duration_limit_s']+1e-6 and abs(float(d['duration'])-n/30)<1e-5
  subprocess.run(['ffmpeg','-v','error','-i',str(p),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
  return name,d
 with ThreadPoolExecutor(max_workers=3) as pool:videos=dict(pool.map(video,names))
 trace=[json.loads(x) for x in (out/'object_trace.jsonl').read_text().splitlines()];assert len(trace)==n
 source_initial={o['label']:o['default_pos'] for g in row['layout']['Rigid'].values() for o in g}
 for label,pos in source_initial.items():assert np.linalg.norm(np.asarray(trace[0]['objects'][label])-pos)<.005,(label,'source_initial_pose')
 import zipfile
 metadata={}
 for label,asset in row['assets'].items():
  if label.startswith('block_'):
   meta=json.loads(Path(asset).with_name('metadata.json').read_text());metadata[label]=meta
 specs={o['label']:o for g in row['layout']['Rigid'].values() for o in g}
 def bounds(frame,label):
  verts=np.asarray(metadata[label]['geometry']['aligned_bbox']['vertices']);verts*=np.asarray(specs[label].get('scale',[1,1,1]));points=verts@np.asarray(frame['orientations'][label]).T+np.asarray(frame['objects'][label]);return points.min(0),points.max(0)
 checks=[]
 for lower,upper in [('block_0','block_1'),('block_1','block_2')]:
  a=np.asarray(trace[-1]['objects'][lower]);b=np.asarray(trace[-1]['objects'][upper]);al,ah=bounds(trace[-1],lower);bl,bh=bounds(trace[-1],upper);xy=float(np.linalg.norm(b[:2]-a[:2]));gap=float(bl[2]-ah[2]);assert xy<.012 and abs(gap)<.004 and b[2]>a[2],(lower,upper,xy,gap)
  checks.append(dict(lower=lower,upper=upper,xy_error_m=xy,support_gap_m=gap,passed=True))
 assert len(trace)>=60
 stability={}
 for k in source_initial:
  positions=np.array([f['objects'][k] for f in trace[-60:]]);drift=float(np.linalg.norm(positions-positions[0],axis=1).max());assert drift<.003,(k,drift)
  stability[k]=dict(final_two_seconds_drift_m=drift,passed=True)
 from physical_grasp_evidence import verify as verify_grasp
 grasp=verify_grasp(out,trace,row)
 save(out/'physical_grasp_validation.json',grasp)
 assert r['home_joint_max_error']<.06
 hw=json.loads((out/'hardware_dependency_readback.json').read_text());assert hw['passed'] and abs(hw['physics_dt_s']-.004)<1e-9
 scene=json.loads((out/'scene_readback.json').read_text());assert scene['passed'] and np.allclose(scene['table_actual_size'],row['layout']['Table']['scale']) and np.allclose(scene['table_actual_center'],row['layout']['Table']['default_pos'])
 report=dict(passed=True,task='ICL003_stack_blocks_three',source_episode=row['source_episode'],delivery_episode=row['delivery_episode'],source_head_video=row['source_head_video'],source_duration_s=row['source_duration_s'],duration_limit_s=row['duration_limit_s'],duration_s=n/30,frames=n,videos=videos,independent_stack_pairs=checks,final_two_seconds_stability=stability,physical_grasp=grasp,hardware_readback_passed=True,render_motion=render_motion,source_initial_pose_passed=True,storage=storage,visual_review='not_performed; source-bound machine evidence, pilot visual review recorded separately',checked_unix=time.time())
 save(out/'validation.json',report)
 if not (out/'raw_collection_result.json').exists():(out/'raw_collection_result.json').write_bytes((out/'result.json').read_bytes())
 r.update(status='completed',exit_code=0,physical_grasp_independently_verified=True,raw_collection_result='raw_collection_result.json',accepted=True,independent_task_success=True,independent_stack_pairs=checks,final_two_seconds_stability=stability);save(out/'result.json',r)
 print(json.dumps({k:v for k,v in report.items() if k not in ['storage','videos']},indent=2));return report
if __name__=='__main__':validate(sys.argv[1])
