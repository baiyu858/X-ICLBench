"""Independent video, storage, timing, source-scene, and task checks."""
import argparse,hashlib,json,math,subprocess
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
p=argparse.ArgumentParser();p.add_argument('episode',type=Path);args=p.parse_args();out=args.episode
result=json.loads((out/'result.json').read_text());errors=[];checks={}
def check(name,passed,details=None):
 checks[name]=dict(passed=bool(passed),details=details)
 if not passed:errors.append(name)
names=['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4'];videos={}
for name in names:
 info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-show_format','-of','json',str(out/name)],text=True));s=info['streams'][0]
 row=dict(frames=int(s['nb_read_frames']),duration_s=float(info['format']['duration']),fps=s['avg_frame_rate'],width=s['width'],height=s['height'],codec=s['codec_name']);videos[name]=row
 check(name,row['frames']<720 and row['duration_s']<24 and row['width']==640 and row['height']==480 and row['fps']=='30/1' and row['codec']=='h264',row)
frames=[json.loads(line) for line in (out/'video_frames.jsonl').read_text().splitlines()];n=len(frames)
check('five_video_frame_counts',len({x['frames'] for x in videos.values()})==1 and next(iter(videos.values()))['frames']==n)
check('nearest_250Hz_ticks',all(row['frame_idx']==i and row['step']==math.floor(i/(30*.004)+.5) and abs(row['timestamp']-row['step']*.004)<1e-10 for i,row in enumerate(frames)))
check('physical_duration',0<float(result['episode_duration_s'])<24,result.get('episode_duration_s'))
check('capture_has_complete_final_stability',frames[-1]['timestamp']>=float(result['episode_duration_s'])-1/30-.004 and result.get('final_two_second_stability',{}).get('settle_control_steps',0)>=500)
counts={};tables={}
for name in ['joint','ee_pose','ee_delta','ee_delta_pose6','action','depth','camera_pose']:
 table_path=out/(name+'.parquet')
 if name=='ee_delta_pose6':table_path=out/'extensions/ee_delta_pose6.parquet'
 table=pq.read_table(table_path);counts[name]=table.num_rows;tables[name]=table
 check(name+'_row_count',table.num_rows==n*(5 if name in ['depth','camera_pose'] else 1),table.num_rows)
 if name not in ['depth','camera_pose']:
  check(name+'_timestamps',np.allclose(np.array(table['timestamp']),[r['timestamp'] for r in frames],rtol=0,atol=1e-10))
  check(name+'_float32',all(str(f.type)=='float' for f in table.schema if f.name not in ['frame_idx','timestamp']))
for name in ['depth','camera_pose']:
 pairs=list(zip(tables[name]['frame_idx'].to_pylist(),tables[name]['cam_name'].to_pylist()))
 check(name+'_camera_frame_pairs',len(set(pairs))==5*n and len({v for _,v in pairs})==5)
depth=tables['depth'];check('depth_uint16_mm',set(depth['depth_dtype'].to_pylist())=={'uint16_le'} and all(v==640*480*2 for v in depth['depth_nbytes'].to_pylist()) and set(depth['depth_scale_m'].to_pylist())=={.001})
check('source_scene_readback',json.loads((out/'scene_readback.json').read_text())['passed'])
check('task_success',result.get('robot_task_success') and result.get('independent_task_success') and result.get('evaluation',{}).get('released'))
check('handle_threading_before_release',result.get('before_release_geometry',{}).get('peg_through_handle_section'))
check('final_native_hanging_geometry',result.get('final_geometry',{}).get('native_geometry_passed') and result.get('final_geometry',{}).get('peg_through_handle_section'),result.get('final_geometry'))
check('highest_tier_hook',result.get('final_geometry',{}).get('hook') in [4,5],result.get('final_geometry',{}).get('hook'))
check('stable_hanging_position',result['evaluation']['handle_hook_distance_m']<.025 and result['evaluation']['speed_m_s']<.02 and result['final_two_second_stability']['position_span_m']<.005)
check('arm_parked',result.get('parking_max_joint_error_rad',math.inf)<.05)
joint=tables['joint'];check('both_grippers_open',all(joint[f'{side}_ee_joint_states_{i}'][-1].as_py()>.03 for side in ['left','right'] for i in range(2)))
import yaml
common=yaml.safe_load((out/'franka_config_used.yml').read_text())
home_errors={side:max(abs(joint[f'{side}_arm_joint_states_{i}'][-1].as_py()-float(home)) for i,home in enumerate(common['robot']['arms'][side]['initial_joint_pos'])) for side in ['left','right']}
check('both_arms_returned_home',all(value<.05 for value in home_errors.values()),home_errors)
report=dict(passed=not errors,source_episode=result.get('x5_pairing_validation',{}).get('source_episode'),frames=n,videos=videos,physical_duration_s=result['episode_duration_s'],checks=checks,failed_checks=errors,parquet_rows=counts)
(out/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['checks','videos']},indent=2))
raise SystemExit(0 if report['passed'] else 2)
