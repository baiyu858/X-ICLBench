"""Independently verify the hard sample's physical traces and synchronized media."""
from pathlib import Path
import json,subprocess,hashlib,sys,shutil
import numpy as np
import pyarrow.parquet as pq
import yaml
T=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(T/'code'),'/autodl-fs/data/kangning']
from icl061_finalize import finalize
from franka_config.t32_json import align_episode,validate_json,read_metadata
from validate_storage_v2 import validate_storage
from icl061_modalities import VIDEO_FILES

def validate(out):
 p=Path(out);r=json.loads((p/'result.json').read_text());assert r['status']=='completed' and r['robot_task_success'] and r['independent_task_success'],r.get('error',r)
 n=r['frames'];assert 1<n<720
 original_frames=finalize(p,n);align_episode(p);public=validate_json(p);storage=validate_storage(p)
 videos={}
 for f in VIDEO_FILES.values():
  data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_frames,duration','-of','json',str(p/f)],text=True))['streams'][0]
  assert data['codec_name']=='h264' and (data['width'],data['height'])==(640,480) and data['r_frame_rate']==data['avg_frame_rate']=='30/1' and int(data['nb_read_frames'])==n and float(data['duration'])<24,data
  subprocess.run(['ffmpeg','-v','error','-i',str(p/f),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
  videos[f]=data
 trace=[json.loads(l) for l in (p/'object_trace.jsonl').read_text().splitlines()];assert len(trace)==n and [a['frame_idx'] for a in trace]==list(range(n))
 labels=['cube0','cube1','cube2'];pos=np.asarray([[a['objects'][k] for k in labels] for a in trace]);end=pos[-1];delta=end[:,:2]-end[:,:2].mean(0);_,_,vh=np.linalg.svd(delta);line=vh[0];normal=np.array([-line[1],line[0]]);err=float(np.abs(delta@normal).max());moved=np.linalg.norm(end[:,:2]-pos[0,:,:2],axis=1);lift=np.max(pos[:,:,2]-pos[0,:,2]);final=pos[-60:];drift=float(np.linalg.norm(final-final[-1],axis=2).max());axis=[]
 for k in labels:
  rot=np.asarray(trace[-1]['orientations'][k]);alignment=max(abs(rot[:2,j]@line) for j in [0,1]);axis.append(float(np.degrees(np.arccos(np.clip(alignment,-1,1)))))
 checks={'line_error_m':err,'displacement_m':moved.tolist(),'maximum_cube_lift_m':float(lift),'axis_errors_deg':axis,'last_2s_max_drift_m':drift}
 assert err<.008 and min(moved)>.025 and lift<.007 and max(axis)<8 and drift<.005,checks
 source=json.loads((p/'source_correspondence.json').read_text());assert source['split']=='hard'
 expected=json.loads((T/'source/x5/hard'/source['source_name']/'layout.json').read_text());effective=json.loads((p/'layout.json').read_text());assert effective['Table']==expected['Table']
 for section in ['Rigid','Room','Ground','Background']:assert effective[section]==expected[section],section
 hardware=yaml.safe_load((p/'franka_config_input.yml').read_text());authority=yaml.safe_load((T/'configs/franka.yml').read_text());assert hardware==authority
 scene=json.loads((p/'scene_readback.json').read_text());assert scene['passed']
 contact=r['contacts'];assert contact['tool_robot']>0 and min(contact['tool_cubes'].values())>0 and not contact['direct_robot_cube']
 hard=json.loads((p/'hard_scene.json').read_text());src_hard=json.loads((T/'source/x5/hard'/source['source_name']/'hard_scene.json').read_text());assert hard['table']==src_hard['table'] and len(hard['distractors'])==len(src_hard['distractors'])==12
 if src_hard['applied_table'].get('texture_sha256'):assert hard['applied_table']['texture_sha256']==src_hard['applied_table']['texture_sha256']
 for a,b in zip(hard['distractors'],src_hard['distractors']):
  for k in ['position_xyz_m','yaw_deg','scale']:assert a[k]==b[k],k
  assert a['asset']['id']==b['asset']['id'] and a['asset']['sha256']==b['asset']['sha256']
 assert hard['franka_lighting_applied']['source_preserved']
 joint=pq.read_table(p/'joint.parquet');poses=[]
 for side in ['left','right']:
  values=np.column_stack([joint[f'{side}_arm_joint_states_{i}'].to_numpy() for i in range(7)]);home=np.asarray(hardware['robot']['arms'][side]['initial_joint_pos']);assert np.max(np.abs(values[-30:]-home))<.012
  fingers=np.column_stack([joint[f'{side}_ee_joint_states_{i}'].to_numpy() for i in range(2)]);assert np.min(fingers[-60:])>.039
 result={'passed':True,'source_episode':source['source_episode'],'frames':n,'duration_s':n/30,'strict_lt24':True,'videos':videos,'physical_checks':checks,'contacts':contact,'source_table_preserved':True,'source_layout_preserved':True,'source_hard_appearance_preserved':True,'hardware_config_sha256':hashlib.sha256((p/'franka_config_input.yml').read_bytes()).hexdigest(),'storage':storage,'public_json':public,'visual_review':'pending','full_task_no_speedup_or_truncation':True}
 (p/'validation.json').write_text(json.dumps(result,indent=2));r=json.loads((p/'result.json').read_text());r.update(accepted=True,storage_validation_passed=True);(p/'result.json').write_text(json.dumps(r,indent=2));print(json.dumps(result,indent=2))
 return result
if __name__=='__main__':validate(sys.argv[1])
