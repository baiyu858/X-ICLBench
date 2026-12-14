"""Independent five-block geometry, physical motion, hardware, video and schema checks."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation
import pyarrow.parquet as pq
from icl061_finalize import finalize
from validate_storage_v2 import validate_storage
from validate_render_motion import validate_render_motion
from packing_acceptance import evaluate
from task_strategy import ORDER
T=Path(__file__).resolve().parents[1]
def save(p,x):p.write_text(json.dumps(x,indent=2))
def validate(out):
 out=Path(out);raw=json.loads((out/'result.json').read_text());row=json.loads((out/'source_correspondence.json').read_text());n=raw['frames']
 assert raw['status']=='completed' and raw['writers_closed'] and raw['independent_task_success'] and not raw.get('error'),raw.get('error')
 assert raw['physics_attachments_used'] is False and raw['object_teleport_used'] is False
 assert [r['object'] for r in raw['packing_steps']]==list(ORDER)
 finalize(out,n);storage=validate_storage(out);render=validate_render_motion(out,n)
 names=['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']
 def video(name):
  p=out/name;d=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=duration,width,height,r_frame_rate,nb_read_frames,codec_name,profile,pix_fmt','-of','json',str(p)],text=True))['streams'][0]
  assert int(d['nb_read_frames'])==n and d['width']==640 and d['height']==480 and d['r_frame_rate']=='30/1'
  assert d['codec_name']=='h264' and d['profile'] in ['Main','High','Constrained Baseline','Baseline'] and d['pix_fmt']=='yuv420p'
  assert float(d['duration'])<=row['duration_limit_s']+1e-6 and abs(float(d['duration'])-n/30)<1e-5
  subprocess.run(['ffmpeg','-v','error','-i',str(p),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
  return name,d
 with ThreadPoolExecutor(max_workers=3) as ex:videos=dict(ex.map(video,names))
 trace=[json.loads(x) for x in (out/'physical_trace.jsonl').read_text().splitlines()];assert len(trace)==n
 samples=[dict(timestamp=x['timestamp'],objects=x['physics_state'],**{k:x[k] for k in ['grippers_open','robot_back_to_origin','grippers_retreated']}) for x in trace]
 manifest=json.loads(Path(row['manifest_path']).read_text());geometry=evaluate(samples,manifest);assert geometry['success'],geometry
 source_specs={x['label']:x for group in row['layout']['Rigid'].values() for x in group}
 for label,spec in source_specs.items():
  st=trace[0]['physics_state'][label];assert np.linalg.norm(np.asarray(st['position_m'])-spec['default_pos'])<.005
  assert abs(np.dot(st['quaternion_wxyz'],spec['default_ori']))>1-.005
 ee=pq.read_table(out/'ee_pose.parquet').to_pydict();joint=pq.read_table(out/'joint.parquet').to_pydict();grasp={}
 for label in ORDER:
  step=next(x for x in raw['packing_steps'] if x['object']==label);s=step['arm'];initial=np.asarray(trace[0]['objects'][label]);ids=[i for i,f in enumerate(trace) if f['phase'].startswith(('lift_'+label,'carry_'+label)) and f['objects'][label][2]>initial[2]+.025]
  assert len(ids)>=3,(label,'no sustained lift')
  tcp=np.asarray([[ee[f'{s}_arm_joint_state_ee_pose_absolute_{k}'][i] for k in range(7)] for i in ids]);obj=np.asarray([trace[i]['objects'][label] for i in ids]);local=Rotation.from_quat(tcp[:,[4,5,6,3]]).inv().apply(obj-tcp[:,:3]);drift=float(np.linalg.norm(local-np.median(local,axis=0),axis=1).max());aperture=np.asarray([joint[f'{s}_ee_joint_states_0'][i]+joint[f'{s}_ee_joint_states_1'][i] for i in ids])
  assert drift<.015 and aperture.min()>.002 and aperture.max()<.075,(label,drift,aperture.min(),aperture.max())
  grasp[label]=dict(arm=s,sustained_lift_samples=len(ids),observed_rise_m=float(obj[:,2].max()-initial[2]),object_to_tcp_local_drift_m=drift,physical_finger_aperture_range_m=[float(aperture.min()),float(aperture.max())])
 hw=json.loads((out/'hardware_dependency_readback.json').read_text());scene=json.loads((out/'scene_readback.json').read_text());assert hw['passed'] and scene['passed'] and abs(hw['physics_dt_s']-.004)<1e-12
 meta=json.loads((out/'modalities.json').read_text());timeline=[json.loads(x) for x in (out/'video_frames.jsonl').read_text().splitlines()]
 assert meta['dataset_schema_version']=='franka_shared_synchronized_v2' and meta['physics_dt_s']==.004 and meta['fps']==30 and len(timeline)==n
 for cam in ['cam_left_wrist','cam_right_wrist']:assert meta['camera_metadata'][cam]['mount_link']=='panda_hand'
 report=dict(passed=True,task='ICL028_pack_objects_into_box',source_episode=row['source_episode'],delivery_episode=row['delivery_episode'],source_duration_s=row['source_duration_s'],duration_limit_s=row['duration_limit_s'],frames=n,duration_s=n/30,full_geometry=geometry,physical_grasps=grasp,manipulation_order=list(ORDER),five_videos=videos,storage=storage,render_motion=render,hardware_readback_passed=True,native_schema=meta['dataset_schema_version'],visual_review='not_performed; manual pilot inspection remains separate',checked_unix=time.time())
 import tarfile
 validation_files=list((T/'code').glob('*.py'))
 save(out/'validation_code_hashes.json',{str(p.relative_to(T)):hashlib.sha256(p.read_bytes()).hexdigest() for p in validation_files})
 with tarfile.open(out/'validation_code_snapshot.tar.gz','w:gz') as tar:
  for p in validation_files:tar.add(p,arcname=str(p.relative_to(T)))
 save(out/'validation.json',report);save(out/'raw_collection_result.json',raw)
 raw.update(accepted=True,independent_task_success=True,parquet_validation=storage,video_frames=n);save(out/'result.json',raw)
 import yaml
 (out/'scene_config_used.yml').write_text(yaml.safe_dump(yaml.safe_load((out/'native_config_used.yml').read_text())['scene']))
 (out/('ICL028_episode_'+row['delivery_episode'][-3:]+'.json')).write_bytes((out/'result.json').read_bytes())
 print(json.dumps(dict(passed=True,frames=n,duration_s=n/30,limit_s=row['duration_limit_s'],source=row['source_episode'])),flush=True)
 return report
if __name__=='__main__':validate(sys.argv[1])
