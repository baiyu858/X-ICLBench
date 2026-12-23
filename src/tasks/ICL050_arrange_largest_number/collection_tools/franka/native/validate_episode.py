"""Independent source-semantic and synchronized-modality validation for ICL050."""
import json,sys,hashlib,subprocess,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from icl061_finalize import finalize
from validate_storage_v2 import validate_storage
from validate_render_motion import validate_render_motion
T=Path(__file__).resolve().parents[1]
def validate(out):
 out=Path(out);raw=json.loads((out/'result.json').read_text());row=json.loads((out/'source_correspondence.json').read_text());n=raw['frames']
 assert raw['status']=='completed' and raw['writers_closed'] and not raw.get('error'),raw.get('error')
 alignment=finalize(out,n);storage=validate_storage(out);render=validate_render_motion(out,n)
 videos={}
 for name in ['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']:
  d=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=duration,width,height,r_frame_rate,nb_read_frames,codec_name,pix_fmt','-of','json',str(out/name)],text=True))['streams'][0]
  assert int(d['nb_read_frames'])==n and (d['width'],d['height'])==(640,480) and d['r_frame_rate']=='30/1' and d['codec_name']=='h264'
  assert float(d['duration'])<=row['duration_limit_s']+1e-6 and abs(float(d['duration'])-n/30)<1e-5
  subprocess.run(['ffmpeg','-v','error','-i',str(out/name),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE);videos[name]=d
 trace=[json.loads(x) for x in (out/'physical_trace.jsonl').read_text().splitlines()];assert len(trace)==n
 specs={o['label']:o for g in row['layout']['Rigid'].values() for o in g};ordered=sorted(specs,key=lambda k:int(specs[k]['category_idx'])%10,reverse=True);final=trace[-60:];assert len(final)==60
 checks=[]
 for i,label in enumerate(ordered):
  digit=int(specs[label]['category_idx'])%10;mat='mat_'+str(i);positions=np.asarray([f['objects'][label]['position'] for f in trace]);initial=positions[0]
  assert np.linalg.norm(initial-specs[label]['default_pos'])<.008
  lift=float(positions[:,2].max()-initial[2]);assert lift>.025 and trace[-1]['contacts'][label]>0,(label,'missing physical lift/contact')
  errors=[];angles=[]
  for f in final:
   a=f['objects'][label];b=f['objects'][mat];q=a['quaternion_wxyz'];r=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix();y=abs(r[1,1]) if digit==0 else r[1,1];x=1 if digit in [0,8] else r[0,0]
   errors.append(float(np.linalg.norm(np.asarray(a['position'])[:2]-np.asarray(b['position'])[:2])));angles.append(min(y,x))
  stable=float(np.linalg.norm(positions[-60:]-positions[-1],axis=1).max())
  assert max(errors)<.0205 and min(angles)>np.cos(np.deg2rad(45))-.001 and stable<.01,(label,max(errors),min(angles),stable)
  checks.append(dict(label=label,digit=digit,mat=mat,max_xy_error_m=max(errors),minimum_axis_cos=min(angles),final_two_seconds_displacement_m=stable,lift_m=lift,physical_contacts=trace[-1]['contacts'][label]))
 assert all(f['home_error_rad']<.065 for f in final[-15:])
 assert all(min(v)>.03 for f in final[-15:] for v in f['fingers'].values())
 assert hashlib.sha256((out/'franka_config_input.yml').read_bytes()).hexdigest()==hashlib.sha256((T/'configs/franka.yml').read_bytes()).hexdigest()
 scene=json.loads((out/'scene_readback.json').read_text());appearance=json.loads((out/'source_scene_readback.json').read_text());assert scene['passed'] and appearance['passed']
 report=dict(passed=True,source=row['source_episode'],source_duration_s=row['source_duration_s'],duration_limit_s=row['duration_limit_s'],duration_s=n/30,frames=n,largest_number=''.join(str(x['digit']) for x in checks),digits=checks,storage=storage,render=render,videos=videos,scene_readback=scene,source_appearance=appearance,visual_review='not_performed_yet; first pilot requires manual frame inspection',checked_unix=time.time())
 (out/'validation.json').write_text(json.dumps(report,indent=2));raw['accepted']=True;(out/'result.json').write_text(json.dumps(raw,indent=2));print(json.dumps(dict(passed=True,frames=n,duration_s=n/30,source=row['source_episode'])),flush=True)
 return report
if __name__=='__main__':validate(sys.argv[1])
