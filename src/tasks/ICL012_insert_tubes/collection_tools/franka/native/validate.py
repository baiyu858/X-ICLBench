"""Independent source, physical-state, synchronized media and schema validation."""
import json,hashlib,subprocess,sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parent.parent
sys.path[:0]=['/autodl-fs/data/kangning','/autodl-fs/data/kangning/icl050_franka_x5_20261117/code','/autodl-fs/data/kangning/icl061_solve_equation_x5_20261113/code']
def validate(out):
 out=Path(out);res=json.loads((out/'result.json').read_text());x=json.loads((out/'effective_scene.json').read_text());trace=[json.loads(l) for l in (out/'task_trace.jsonl').read_text().splitlines()];n=res['frames'];checks={}
 checks['complete_trace']=len(trace)==n and [a['frame_idx'] for a in trace]==list(range(n))
 checks['strict_duration']=0<n<1200
 checks['no_time_warp']=not res['posthoc_speedup_used']
 checks['source_layout_sha256']=hashlib.sha256(Path(x['source_path']).read_bytes()).hexdigest()==x['source_layout_sha256']==res['source_layout_sha256']
 checks['source_result_sha256']=hashlib.sha256(Path(x['source_result_path']).read_bytes()).hexdigest()==x['source_result_sha256']
 checks['canonical_input_config']=hashlib.sha256((out/'franka_config_input.yml').read_bytes()).hexdigest()==x['hardware_authority']['config_sha256']
 import yaml
 table_config=yaml.safe_load((out/'franka_config_input.yml').read_text())['table']
 checks['common_table_in_effective_input']=np.allclose(x['runtime_layout']['Table']['scale'],table_config['size_m']) and np.allclose(x['runtime_layout']['Table']['default_pos'],table_config['center_m'])
 actual=json.loads((out/'actual_scene.json').read_text());table=x['runtime_layout']['Table'];w=np.asarray(actual['table']['world_matrix']);expected=np.eye(4);expected[:3,:3]=Rotation.from_quat(np.asarray(table['default_ori'])[[1,2,3,0]]).as_matrix()@np.diag(table['scale']);expected[:3,3]=table['default_pos'];checks['actual_source_table_transform']=np.allclose(w,expected,atol=2e-6)
 import yaml
 common=yaml.safe_load((out/'franka_config_used.yml').read_text())
 checks['actual_canonical_robot_bases']=all(np.allclose(actual['robots'][s][:3],common['robot']['arms'][s]['base_pos'],atol=2e-6) and np.allclose(actual['robots'][s][3:],common['robot']['arms'][s]['base_quat_wxyz'],atol=2e-6) for s in ['left','right'])
 # Source clean used a fixed table visual color, which overrides the original MDL.
 checks['source_table_color']=any('inputs:diffuseColor' in row and np.allclose(np.fromstring(row['inputs:diffuseColor'].strip('()'),sep=','),x['source_table_color_rgb'],atol=2e-6) for row in actual['table']['shaders'].values()) if x['case'].startswith('clean/') else True
 from scene_validate import validate_source_visuals
 checks.update(validate_source_visuals(actual,x,R))
 checks['five_actual_cameras']=set(actual['cameras'])=={'cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front'}
 for name,ac in actual['cameras'].items():
  spec=common['cameras']['head'] if name=='cam_head' else common['cameras']['wrist'] if 'wrist' in name else common['cameras']['front'][name]
  checks[name+'_optics']=all(np.allclose(ac[k],spec[k],atol=2e-5) for k in ['focal_length_mm','horizontal_aperture_mm','vertical_aperture_mm','clipping_range_m'])
  if 'wrist' not in name:
   mat=np.eye(4);mat[:3,:3]=Rotation.from_quat(np.asarray(spec['quat_wxyz'])[[1,2,3,0]]).as_matrix();mat[:3,3]=spec['pos'];checks[name+'_fixed_pose']=np.allclose(ac['world_matrix'],mat,atol=2e-5)
 checks['motor_only_physics']=res['tube_pose_commands_after_recording_start']==0 and res['grasp_attachment_constraints']==0
 assignments=res.get('assignments',[]);checks['all_three_inserted_sequentially']=len(assignments)==3 and len(set(a['tube'] for a in assignments))==3
 metrics={};last=trace[-61:];checks['final_two_seconds']=len(last)==61 and last[-1]['timestamp']-last[0]['timestamp']>=1.996
 checks['dedicated_final_stability_phase']=len(last)==61 and all(f['phase']=='final_stability' for f in last)
 slot=np.asarray(actual['slot_world']);ori=x['source_layout']['Geometry']['test_tube_slot'][0]['default_ori'];rackR=Rotation.from_quat(np.asarray(ori)[[1,2,3,0]]).as_matrix()
 for a in assignments:
  label=a['tube'];states=[f['tubes'][label] for f in last];tips=np.asarray([s['tip'] for s in states]);axes=np.asarray([s['axis'] for s in states]);hole=np.asarray(res['holes_world_m'][a['hole']]);depth=hole[2]-tips[:,2];cross=tips[:,:2]+axes[:,:2]*(depth/np.maximum(axes[:,2],1e-8))[:,None];error=np.linalg.norm(cross-hole[:2],axis=1);tilt=np.degrees(np.arccos(np.clip(axes[:,2],-1,1)));local=(tips-slot)@rackR
  metrics[label]={'depth_range_m':[float(depth.min()),float(depth.max())],'hole_axis_max_error_m':float(error.max()),'tilt_max_deg':float(tilt.max()),'drift_m':float(np.linalg.norm(np.ptp(tips,axis=0))),'speed_max_mps':max(s['speed'] for s in states),'angular_speed_max_radps':max(s['angular_speed'] for s in states)}
  checks[label+'_lifted']=max(f['tubes'][label]['tip'][2] for f in trace)-actual['initial_tubes'][label]['tip'][2]>.06
  checks[label+'_inserted_depth']=bool(np.all(depth>.045) and np.all(depth<.075))
  checks[label+'_inside_specific_hole']=bool(np.all(error<.012))
  checks[label+'_upright']=bool(np.all(tilt<30))
  checks[label+'_stable']=metrics[label]['drift_m']<.003 and metrics[label]['speed_max_mps']<.02 and metrics[label]['angular_speed_max_radps']<.2
 joint=pq.read_table(out/'joint.parquet').to_pylist()[-61:]
 checks['arms_home_measured']=all(abs(f[f'{s}_arm_joint_states_{i}']-res['home_positions'][s][i])<.025 for f in joint for s in ['left','right'] for i in range(7))
 checks['grippers_open_measured']=all(abs(f[f'{s}_ee_joint_states_{i}']-.04)<.005 for f in joint for s in ['left','right'] for i in range(2))
 from validate_storage_v2 import validate_storage
 storage=validate_storage(out);checks['synchronized_storage']=storage['passed']
 videos={}
 for name in ['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']:
  v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,r_frame_rate,codec_name,duration','-of','json',str(out/name)]))['streams'][0];videos[name]=v
  checks[name]=v['width']==640 and v['height']==480 and v['r_frame_rate']=='30/1' and v['codec_name']=='h264' and int(v['nb_read_frames'])==n and float(v['duration'])<40
  subprocess.run(['ffmpeg','-v','error','-i',str(out/name),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
 checks={k:bool(v) for k,v in checks.items()};report={'passed':all(checks.values()),'checks':checks,'metrics':metrics,'videos':videos,'duration_s':n/30,'validator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'visual_review':'pending_first_pilot_review'}
 (out/'validation.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':print(json.dumps(validate(sys.argv[1]),indent=2))
