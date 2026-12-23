"""Recompute task contacts, final state, source geometry and complete media clocks."""
import hashlib,json,subprocess,sys,time,os,tarfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from icl005_strike_contract import strike_contact_metrics
T=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):
 with p.open() as f:return [json.loads(s) for s in f if s.strip()]
def validate(out,row):
 out=Path(out);r=json.loads((out/'result.json').read_text());checks={};n=r.get('frames',0)
 checks['task_result']=r.get('status')=='completed' and r.get('robot_task_success') is True and r.get('accepted') is True
 source=T/'source/x5'/row['source_episode'];original=json.loads((source/'official_layout.json').read_text());actual=json.loads((out/'layout.json').read_text())
 checks['source_table']=all(np.allclose(original['Table'][k],actual['Table'][k],atol=1e-6) for k in ['scale','default_pos','default_ori'])
 checks['source_objects']=original['Rigid']==actual['Rigid']
 if row['source_episode'].startswith('hard/'):
  hard=json.loads((source/'hard_scene.json').read_text());readback=json.loads((out/'source_scene_readback.json').read_text())
  checks['source_hard_scene']=readback['passed'] and readback['clutter']['source_hard_scene_sha256']==sha(source/'hard_scene.json') and len(readback['clutter']['distractors'])==len(hard['distractors']) and all(v['passed'] for v in readback['clutter']['bounds_checks'])
  checks['source_table_appearance']=readback['table']['source']==hard['table'] and abs(readback['table']['roughness']-hard['table']['roughness'])<1e-6 and readback['table']['texture_sha256']==hard['applied_table'].get('texture_sha256')
  lights={v['path']:v for v in readback['lighting']['lights']};dome=hard['lighting'][0];a=lights[dome['prim_path']]
  checks['source_lights']=np.allclose(a['color_rgb'],dome['actual_color_rgb']) and a['intensity']==dome['actual_intensity'] and a['exposure']==dome['actual_exposure_ev'] and all(np.allclose(lights[v['prim_path']]['color_rgb'],v['color_rgb']) and lights[v['prim_path']]['intensity']==v['intensity'] and lights[v['prim_path']]['exposure']==v['exposure_ev'] for v in dome['preserved_native_lights'])
 checks['hardware_input']=sha(out/'franka_config_input.yml')==sha(Path('/autodl-fs/data/kangning/franka_config/franka.yml'))
 revision=json.loads((out/'task_code_revision.json').read_text())
 with tarfile.open(out/'source_code.tar.gz') as archive:
  checks['executed_source_archive_binding']=all(hashlib.sha256(archive.extractfile('code/'+name).read()).hexdigest()==digest for name,digest in revision['code_sha256'].items())
 from franka_config import load_config
 from icl005_synchronization import pose_matrix
 hardware=load_config(out/'franka_config_input.yml')
 config_audit=json.loads((out/'config_conformance.json').read_text())
 runtime=json.loads((out/'runtime_config_readback.json').read_text())
 checks['explicit_config_conformance']=config_audit['passed'] and runtime['passed']
 expected_table=pose_matrix(original['Table']['default_pos']+original['Table']['default_ori'])
 expected_table[:3,:3]=expected_table[:3,:3]@np.diag(original['Table']['scale'])
 checks['actual_stage_source_table']=np.allclose(runtime['records']['table']['world_matrix'],expected_table,atol=2e-6,rtol=0)
 for side in ['left','right']:
  arm=hardware['robot']['arms'][side]
  checks[side+'_actual_stage_base']=np.allclose(runtime['records']['robots'][side]['actual_matrix'],pose_matrix(arm['base_pos']+arm['base_quat_wxyz']),atol=2e-5,rtol=0)
 for name,record in runtime['records']['cameras'].items():
  spec=hardware['cameras']['head'] if name=='cam_head' else hardware['cameras']['wrist'] if 'wrist' in name else hardware['cameras']['front'][name]
  checks[name+'_independent_configuration']=record['resolution']==spec['resolution'] and np.allclose(record['actual_matrix'],pose_matrix(spec['pos']+spec['quat_wxyz']),atol=2e-5,rtol=0) and all(np.allclose(record['optics'][k],spec[k],atol=2e-5,rtol=0) for k in record['optics'])
 checks['native_storage']=all(json.loads((out/f).read_text()).get('passed') for f in ['validation.json','storage_validation.json'])
 trace=lines(out/'action_trace.jsonl');by_step={v['step']:v for v in trace}
 stamps=np.array([v['timestamp_s'] for v in trace]);steps=np.array([v['step'] for v in trace]);frames=np.array([v['frame'] for v in trace])
 checks['full_trace']=len(trace)==n and np.array_equal(frames,np.arange(n))
 checks['250hz_30fps']=r.get('physics_dt_s')==.004 and r.get('fps')==30 and np.allclose(stamps,steps*.004,atol=1e-9) and np.max(abs(stamps-np.arange(n)/30))<=.002001 and set(np.diff(steps))<={8,9}
 measured=[]
 for v in lines(out/'contact_samples.jsonl'):
  state=by_step.get(v['step'])
  if not state:continue
  hp=np.array(state['hammer_pose']);bp=np.array(state['block_pose']);force=float(np.abs(v['forces_n']).sum())
  m=strike_contact_metrics(hp[:3],Rotation.from_quat(hp[[4,5,6,3]]).as_matrix(),bp[:3],Rotation.from_quat(bp[[4,5,6,3]]).as_matrix(),contact_force_n=force,contact_impulse_ns=force*.004,contact_points=v['points_world'])
  if m['passed']:measured.append(dict(step=v['step'],phase=v['phase'],**m))
 checks['measured_working_face_impact']=bool(measured)
 grasp={}
 for v in lines(out/'grasp_contacts.jsonl'):
  forces=[]
  for finger in v['contacts']:
   p=np.asarray(finger['local_points']).reshape(-1,3);f=np.asarray(finger['forces_n']);mask=(abs(p[:,1]+.025*2/1.3)<.04*2/1.3)&(abs(p[:,0])<.018*2/1.3);forces.append(float(abs(f[mask]).sum()))
  grasp[v['step']]=bool(np.all(np.array(forces)>.02))
 stable=longest=0
 for v in trace:
  if v['phase']!='close':continue
  stable=stable+1 if grasp.get(v['step'],False) else 0;longest=max(longest,stable)
 checks['bilateral_handle_contact']=longest>=5
 poses=np.asarray([v['hammer_pose'][:3] for v in trace]);checks['hammer_lift']=float(poses[:,2].max()-poses[0,2])>.04
 tail=[v for v in trace if v['phase']=='final_settle'];home=json.loads((out/'franka_config_used.yml').read_text()) if False else None
 import yaml
 common=yaml.safe_load((out/'franka_config_used.yml').read_text());last=trace[-1]
 errors={side:float(np.max(abs(np.asarray(last['both_arm_joint_positions'][i])-common['robot']['arms'][side]['initial_joint_pos']))) for i,side in enumerate(['left','right'])}
 checks['both_arms_home']=max(errors.values())<.09
 checks['both_grippers_open']=np.max(abs(np.asarray(last['both_gripper_positions'])-.04))<.005
 checks['released']=bool(r.get('placement',{}).get('released'))
 drift=float(np.ptp(np.asarray([v['hammer_pose'][:3] for v in tail]),axis=0).max()) if tail else 999
 checks['supported_stable_hammer']=len(tail)>=60 and drift<.01 and abs(poses[-1,2]-poses[0,2])<.035 and np.linalg.norm(poses[-1,:2]-poses[0,:2])<.06
 media_env=os.environ.copy();media_env.pop('LD_LIBRARY_PATH',None)
 videos={}
 for f in ['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']:
  info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,r_frame_rate,duration,codec_name','-of','json',str(out/f)],text=True,env=media_env))['streams'][0]
  video=dict(duration_s=float(info['duration']),frames=int(info['nb_read_frames']),resolution=[info['width'],info['height']],fps=info['r_frame_rate'],codec=info['codec_name']);video['passed']=video['frames']==n and video['resolution']==[640,480] and video['fps']=='30/1' and video['codec']=='h264' and video['duration_s']<=row['franka_limit_s']+.00001
  decode=subprocess.run(['ffmpeg','-v','error','-i',str(out/f),'-f','null','-'],capture_output=True,timeout=180,env=media_env);video['decode_passed']=decode.returncode==0 and not decode.stderr.strip();videos[f]=video
 checks['all_five_complete_within_source_plus4']=all(v['passed'] and v['decode_passed'] for v in videos.values())
 checks['synchronized_video_lengths']=len({v['frames'] for v in videos.values()})==1
 checks={k:bool(v) for k,v in checks.items()}
 report=dict(passed=all(checks.values()),checks=checks,source_episode=row['source_episode'],source_video_path=row['source_video']['path'],source_video_duration_s=row['source_video']['duration_s'],franka_limit_s=row['franka_limit_s'],videos=videos,raw_frame_count=n,physical_duration_s=float(stamps[-1]),impact_recomputed=measured[:4],bilateral_grasp_max_stable_frames=longest,home_errors_rad=errors,final_hammer_drift_m=drift,visual_review='not_performed_machine_evidence',validated_unix=time.time())
 (out/'independent_validation.json').write_text(json.dumps(report,indent=2)+'\n');return report
if __name__=='__main__':
 rows=json.loads((T/'reports/source_output_mapping.json').read_text())['rows'];row=next(r for r in rows if r['source_episode']==sys.argv[2]);r=validate(Path(sys.argv[1]),row);print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
