"""Independent task + five-view artifact checks using measured trace and frozen input."""
import json,subprocess,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def validate(out):
 out=Path(out);x=json.loads((out/'effective_scene.json').read_text());cab=x['cabinet'];frames=[json.loads(l) for l in (out/'task_trace.jsonl').read_text().splitlines()];r=json.loads((out/'result.json').read_text());n=r['frames']
 yaw=Rotation.from_euler('z',cab['rotate_z_deg'],degrees=True).as_matrix();origin=np.r_[cab['pos_xy'],.767+.8032590483865325*cab['scale_z']]
 last=frames[-15:];block=x['runtime_source_scene_config']['objects']['block'];h=block['raw_half_extent_m']*block['scale'];locals=[yaw.T@(np.array(f['cube_world'])-origin)+[f['drawer_joints_m'][1],0,0] for f in last]
 checks={'trace_complete':len(frames)==n,'second_drawer_opened':max(f['drawer_joints_m'][1] for f in frames)>.095,'other_drawers_closed':max(abs(f['drawer_joints_m'][i]) for f in frames for i in (0,2))<.008,'target_lifted':max(f['cube_world'][2] for f in frames)>.765+2*h+.04,'drawer_final_closed':all(abs(f['drawer_joints_m'][1])<.008 for f in last),'object_contained':all(-.367573*.22+h<v[0]<.362173*.22-h and -.363721*.22+h<v[1]<.366025*.22-h and abs(v[2]-(-.197683*.16+h))<.015 for v in locals),'final_stable':max(np.linalg.norm(np.array(f['cube_world'])-last[-1]['cube_world']) for f in last)<.010,'franka_config_frozen':hashlib.sha256((out/'franka_config_input.yml').read_bytes()).hexdigest()==x['hardware_authority']['config_sha256']}
 cube_corners=np.array([[a,b,d] for a in (-h,h) for b in (-h,h) for d in (-h,h)])
 inside=[]
 for f in last:
  corners=cube_corners@np.array(f['cube_rotation']).T+f['cube_world'];local=(corners-origin)@yaw+np.array([f['drawer_joints_m'][1],0,0]);low=local.min(0);high=local.max(0)
  inside.append(bool(low[0]>-.367573*.22-.002 and high[0]<.362173*.22+.002 and low[1]>-.363721*.22-.002 and high[1]<.366025*.22+.002 and abs(low[2]-(-.197683*.16))<.015 and high[2]<.176089*.16+.005))
 checks['all_cube_corners_inside_second_drawer']=all(inside)
 initial=json.loads((out/'actual_scene.json').read_text());start=np.asarray(initial['target_position_m']);checks['effective_target_initial_xy' if x.get('layout_adjustment',{}).get('object')=='target' else 'source_target_initial_xy']=np.linalg.norm(start[:2]-block['pos_xy'])<.002
 switch=out/'scene_switch.json'
 if switch.exists():
  sw=json.loads(switch.read_text());checks['effective_cabinet_pose' if x.get('layout_adjustment') else 'source_cabinet_pose']=sw['errors']['cabinet_position_m']<.002 and sw['errors']['cabinet_rotation_rad']<.002;checks['source_case_identity']=sw['case']==r['source_episode']
 if x.get('layout_adjustment'):
  original=json.loads((out/'original_effective_scene.json').read_text());adjustment=json.loads((out/'layout_adjustment.json').read_text())
  original_block=original['runtime_source_scene_config']['objects']['block']
  expected_cab=dict(original['cabinet']);expected_block=dict(original_block);traceable=adjustment==x['layout_adjustment']
  if adjustment['object']=='cabinet':
   expected_cab['rotate_z_deg']+=float(adjustment['rotate_z_delta_deg'])
   traceable=traceable and x['original_cabinet']==original['cabinet'] and abs(float(adjustment['rotate_z_delta_deg']))<=5
  elif adjustment['object']=='target':
   expected_block['pos_xy']=(np.asarray(original_block['pos_xy'])+adjustment['pos_xy_delta_m']).tolist()
   traceable=traceable and x['original_block']==original_block and np.linalg.norm(adjustment['pos_xy_delta_m'])<=.020001
  else:traceable=False
  checks['minor_layout_adjustment_traceable']=traceable and cab==expected_cab and block==expected_block
  checks['task_semantics_preserved']=cab['drawer_level']==original['cabinet']['drawer_level']==2 and cab==expected_cab and block==expected_block and x['source_layout_sha256']==original['source_layout_sha256']
 checks['duration_le_50s']=n/30<=50
 if 'home_joint_positions' in r:
  import pyarrow.parquet as pq
  pf=pq.ParquetFile(out/'joint.parquet');tail=pf.read_row_group(pf.num_row_groups-1).to_pylist()[-1]
  checks['both_arms_home_measured']=all(abs(tail[f'{side}_arm_joint_states_{i}']-r['home_joint_positions'][side][i])<.025 for side in ('left','right') for i in range(7))
  checks['both_grippers_open_measured']=all(abs(tail[f'{side}_ee_joint_states_{i}']-.04)<.005 for side in ('left','right') for i in range(2))
 checks['source_layout_hash']=hashlib.sha256(Path(x['source_layout']).read_bytes()).hexdigest()==x['source_layout_sha256']
 videos={}
 for name in ('video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4'):
  stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,r_frame_rate,codec_name','-of','json',str(out/name)]))['streams'][0]
  videos[name]=stream;checks[name]=stream['width']==640 and stream['height']==480 and int(stream['nb_read_frames'])==n and stream['r_frame_rate']=='30/1' and stream['codec_name']=='h264'
 checks['storage_validation']=json.loads((out/'storage_validation.json').read_text())['passed']
 checks={key:bool(value) for key,value in checks.items()}
 report={'passed':all(checks.values()),'checks':checks,'source_episode':r['source_episode'],'frames':n,'duration_s':n/30,'final_cube_metric':locals[-1].tolist(),'videos':videos,'validator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n');return report
if __name__=='__main__':
 import sys
 print(json.dumps(validate(sys.argv[1]),indent=2))
