"""Read-only comparison of the recorded pilot against the specified configuration."""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.spatial.transform import Rotation

T=Path(__file__).resolve().parents[1]
O=None
def read(n):return json.loads((O/n).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def quat(q):return Rotation.from_quat([*q[1:],q[0]]).as_matrix()
def run():
 common=yaml.safe_load((O/'franka_config_input.yml').read_text());used=yaml.safe_load((O/'franka_config_used.yml').read_text())
 hw=read('hardware_dependency_readback.json');scene=read('scene_readback.json');source=read('source_correspondence.json');m=read('modalities.json')
 report=dict(time=time.time(),output=str(O),checks={},videos={},known_exceptions=[],playback_findings=[])
 def check(name,ok,**evidence):
  report['checks'][name]=dict(passed=bool(ok),**evidence)
 paths=[T/'configs/franka.yml',Path('/autodl-fs/data/kangning/franka_config/franka.yml'),O/'franka_config_input.yml']
 hashes={str(p):digest(p) for p in paths}
 check('common_config_exact_bytes',len(set(hashes.values()))==1 and used['_sha256']==next(iter(hashes.values())),sha256=hashes)
 for side,robot in hw['robots'].items():
  expected=common['robot']['arms'][side]
  check(side+'_robot_base',np.allclose(robot['position'],expected['base_pos'],atol=1e-6) and np.allclose(quat(robot['quaternion_wxyz']),quat(expected['base_quat_wxyz']),atol=1e-6),actual_position=robot['position'],expected_position=expected['base_pos'])
  check(side+'_robot_dof',robot['joint_names']==common['robot']['arm_joint_names']+common['robot']['finger_joint_names'],actual_joint_names=robot['joint_names'])
 joints=pq.read_table(O/'joint.parquet')
 for side in ['left','right']:
  values=np.column_stack([joints[f'{side}_arm_joint_states_{i}'].to_numpy() for i in range(7)])
  errors=[float(np.max(np.abs(values[i]-common['robot']['arms'][side]['initial_joint_pos']))) for i in [0,-1]]
  check(side+'_recorded_home',max(errors)<.001,first_and_last_joint_error_rad=errors)
 for name,actual in hw['cameras'].items():
  key='wrist' if 'wrist' in name else 'head' if name=='cam_head' else None
  expected=used['cameras'][key] if key else used['cameras']['front'][name]
  optics=all(np.allclose(actual[k],expected[k],atol=1e-6) for k in ['focal_length_mm','horizontal_aperture_mm','vertical_aperture_mm','clipping_range_m'])
  transform=np.asarray(actual['hand_to_camera' if key=='wrist' else 'world_matrix'])
  pose=np.allclose(transform[:3,3],expected['pos'],atol=1e-6) and np.allclose(transform[:3,:3],quat(expected['quat_wxyz']),atol=2e-6)
  check(name+'_optics_and_pose',optics and pose,mount_link=expected.get('mount_link'),focal_length_mm=actual['focal_length_mm'],actual_position=transform[:3,3].tolist(),expected_position=expected['pos'])
 check('physics_dt',hw['physics_dt_s']==common['physics']['dt_s']==.004,actual_s=hw['physics_dt_s'])
 timeline=[json.loads(line) for line in (O/'video_frames.jsonl').read_text().splitlines()]
 n=len(timeline);steps=np.asarray([r['step'] for r in timeline]);times=np.asarray([r['timestamp'] for r in timeline]);expected=np.floor(np.arange(n)/30/.004+.5).astype(int)
 check('capture_cadence',np.array_equal(steps,expected) and np.allclose(times,steps*.004,atol=1e-9),frames=n,step_intervals=sorted(set(np.diff(steps).tolist())),max_timestamp_error_s=float(np.max(np.abs(times-np.arange(n)/30))))
 check('source_table_override',np.allclose(scene['table_actual_size'],source['layout']['Table']['scale'],atol=1e-6) and np.allclose(scene['table_actual_center'],source['layout']['Table']['default_pos'],atol=1e-6),actual_size_m=scene['table_actual_size'],actual_center_m=scene['table_actual_center'],common_default_size_m=common['table']['size_m'],authority='流程.txt: preserve corresponding X5 tabletop and task layout')
 report['known_exceptions'].append('Table deliberately uses current X5 source 1.4 x 1.1 x 0.05 m, center [0,-0.05,0.74], instead of ICL061 default 1.7 x 1.4 x 0.05 m, per task flow.')
 stand=read('camera_stand_used.json');check('camera_stand',stand['style']==common['camera_stand']['mounting_style'] and np.allclose(stand['anchor_pos_m'],common['camera_stand']['anchor_pos_m']) and stand['upper_camera_geometry_unchanged'] and not stand['head_sensor_pose_changed'],style=stand['style'])
 if source['split']=='clean':
  check('white_clean_lighting',all(np.allclose(light['color'],[1,1,1]) for light in scene['lights']),lights=[{k:v for k,v in l.items() if k in ['path','intensity','exposure','color']} for l in scene['lights']])
 else:
  check('hard_source_scene_equivalence',read('source_scene_equivalence.json')['passed'],source_reference_sha256=source['reference_scene_sha256'])
 for name in ['joint','ee_pose','ee_delta','ee_delta_pose6','action','depth','camera_pose']:
  path=O/(name+'.parquet');table=pq.read_table(path);count=n*5 if name in ['depth','camera_pose'] else n
  ok=table.num_rows==count
  if name not in ['depth','camera_pose']:ok=ok and table['frame_idx'].to_pylist()==list(range(n)) and np.allclose(table['timestamp'].to_numpy(),times,atol=1e-9)
  if name in ['depth','camera_pose']:
   columns=['frame_idx','cam_name']+(['timestamp'] if 'timestamp' in table.column_names else [])
   indexed=table.select(columns).to_pylist()
   for cam in m['cameras']:
    records=[r for r in indexed if r['cam_name']==cam]
    ok=ok and [r['frame_idx'] for r in records]==list(range(n))
    if 'timestamp' in columns:ok=ok and np.allclose([r['timestamp'] for r in records],times,atol=1e-9)
  check(name+'_rows_and_clock',ok,rows=table.num_rows)
 for cam,meta in m['camera_metadata'].items():
  p=O/meta['file'];s=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_streams','-of','json',str(p)],text=True))['streams'][0]
  subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
  report['videos'][p.name]={k:s.get(k) for k in ['codec_name','profile','pix_fmt','width','height','r_frame_rate','nb_read_frames','duration']}
  check(cam+'_video_recording',s['codec_name']=='h264' and s['profile'] in ['Main','High','Constrained Baseline','Baseline'] and s['pix_fmt']=='yuv420p' and s['width']==640 and s['height']==480 and s['r_frame_rate']=='30/1' and int(s['nb_read_frames'])==n and float(s['duration'])<=source['duration_limit_s'],fully_decoded=True)
 report['recording_checks_passed']=all(c['passed'] for c in report['checks'].values())
 report['playback_findings']=['All five new videos fully decoded; H264 Main/High and yuv420p required. Browser access depends on the file browser serving these local paths.']
 report['browser_preview_required']=True
 path=O/'strict_configuration_audit.json';path.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(report=str(path),recording_checks_passed=report['recording_checks_passed'],failed=[k for k,v in report['checks'].items() if not v['passed']],videos=report['videos']),indent=2))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);args=parser.parse_args();O=args.output.resolve();run()
