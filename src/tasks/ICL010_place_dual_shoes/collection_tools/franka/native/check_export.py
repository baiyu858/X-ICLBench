"""Synthetic contract check only: verifies 7th joints, causal actions and five RGB/depth streams."""
from pathlib import Path
import sys,json,tempfile,shutil
import numpy as np,yaml,h5py,pyarrow.parquet as pq,imageio.v2 as imageio
HERE=Path(__file__).resolve().parent
sys.path.insert(0,'/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo')
from icl010_parquet import SynchronizedParquet
from icl010_observation_trace import ObservationTrace
from export_icl010_episode import export_episode

def check():
 sys.path.insert(0,'/data0/kangning/workspace/franka_validation_kn')
 from franka_config import load_config,apply_scene_config,physics_dt
 common=load_config('/data0/kangning/workspace/franka_validation_kn/franka_config/franka.yml')
 fps=common['cameras']['fps'];dt=physics_dt(common);stride=round(1/(fps*dt));assert stride==10
 actual_cfg=apply_scene_config(yaml.safe_load((HERE/'scene_icl010.yml').read_text()),common)
 grip_open=actual_cfg['robots']['gripper_open_m'];grip_close=actual_cfg['robots']['gripper_close_m']
 with tempfile.TemporaryDirectory(prefix='icl010_schema_') as tmp:
  out=Path(tmp)
  cams={'cam_head':'video.mp4','cam_left_wrist':'video_left_wrist.mp4','cam_right_wrist':'video_right_wrist.mp4','cam_left_front':'video_left_front.mp4','cam_right_front':'video_right_front.mp4'}
  record=SynchronizedParquet(out,{c:(32,24) for c in cams},{s:[f'panda_joint{i}' for i in range(1,8)]+['finger1','finger2'] for s in ('left','right')},fps=fps,tcp_offset_m=actual_cfg['robots']['tcp_offset_m'])
  trace=ObservationTrace(out/'observation_trace.hdf5',cams)
  A={s:np.r_[np.arange(7)*.1+[0 if s=='left' else .2]*7,grip_open,grip_open] for s in ('left','right')}
  B={s:np.r_[v[:7]+.05,grip_close,grip_close] for s,v in A.items()}
  frames={c:np.full((24,32,3),80,dtype=np.uint8) for c in cams}
  for i in range(3):
   target=A if i<2 else B
   robots={s:{'joint':np.arange(7)*.1+.01*i,'fingers':[.02,.02],'ee_pose':[0,0,.8,1,0,0,0],'target':v} for s,v in target.items()}
   trace.observation(frames)
   record.append(i/fps,robots,{c:np.full((24,32),.8) for c in cams},{c:np.eye(4) for c in cams})
   if i<2:
    for j in range(stride):trace.control(i/fps+(j+1)*dt,A if i==0 else B)
  trace.close()
  camera_meta={}
  for c,file in cams.items():
   w=imageio.get_writer(out/file,fps=fps,codec='libx264',macro_block_size=1)
   for i in range(3):w.append_data(frames[c])
   w.close();camera_meta[c]={'file':file,'frames':3}
  record.close(3,camera_meta)
  (out/'scene_config_used.yml').write_text(yaml.safe_dump(actual_cfg,sort_keys=False))
  (out/'video_frames.jsonl').write_text(''.join(json.dumps({'frame':i,'time_s':i/fps})+'\n' for i in range(3)))
  report={'physics_dt_s':dt,'exit_code':0,'independent_task_success':True,'camera_validation':{'passed':True},'data_validation':{'passed':True},'action_contract':'one_held_joint_target_per_observation_v1','camera_videos':camera_meta}
  bundle=export_episode(out,0,0,report);dest=Path(bundle['directory'])
  with h5py.File(dest/'ICL010_episode_000.hdf5') as f:
   assert f.attrs['frequency']==30
   np.testing.assert_allclose(np.diff(f['simulation_timestamps'][:]),1/30,atol=1e-10)
   np.testing.assert_allclose(np.diff(f['control/substep_times'][:]),1/300,atol=1e-10)
   assert f['action'].shape==(2,16)
   assert f['control/substep_targets'].shape==(20,18)
   for side in ('left','right'):
    assert f[f'state/{side}_arm_joint_states'].shape==(3,7)
    np.testing.assert_allclose(f[f'state/{side}_arm_joint_states'][:,6],[.6,.61,.62],atol=1e-6)
   for i,t in enumerate([A,B]):
    expected=np.concatenate([np.r_[t[s][:7],np.clip((t[s][7]-grip_close)/(grip_open-grip_close),0,1)] for s in ('left','right')])
    np.testing.assert_allclose(f['action'][i],expected,atol=1e-6)
   assert bool(f.attrs['success'])
   assert f.attrs['intervals_with_multiple_targets']==0
   for c in cams:
    assert len(f[f'vision/{c}/colors'])==3 and len(f[f'vision/{c}/depth_png16mm'])==3
  assert pq.read_table(dest/'action.parquet').num_rows==2
  assert actual_cfg['cameras']['fps']==common['cameras']['fps']==30
  assert actual_cfg['robots']['initial_joint_pos']==common['robot']['initial_joint_pos']
  assert actual_cfg['robots']['tcp_offset_m']==common['robot']['tcp_offset_m']
  for k in ['resolution','focal_length_mm','horizontal_aperture_mm','vertical_aperture_mm','clipping_range_m']:
   assert actual_cfg['cameras']['wrist'][k]==common['cameras']['wrist'][k]
   assert actual_cfg['cameras']['head']['presets'][0][k]==common['cameras']['head'][k]
  result={'passed':True,'kind':'synthetic_export_contract_only','fps':fps,'physics_dt_s':dt,'observations':3,'actions':2,'cameras':5,'arm_dof':7,'action_dimension':16,'raw_target_dimension':18,'verified':['seventh_joint_retention','causal_actions','gripper_mapping','five_camera_rgb_depth','authoritative_franka_config_and_fps'],'physics_validated':False}
  print(json.dumps(result,indent=2));(HERE/'export_check.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':check()
