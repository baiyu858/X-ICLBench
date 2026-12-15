"""Verify the T32-shaped Franka contract against real synchronized observations."""
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from icl061_storage_schema import SCHEMA_VERSION
from icl061_modalities import CAMERAS

def validate_storage(directory):
 p=Path(directory)
 from franka_config.t32_json import read_metadata
 m=read_metadata(p);assert m['dataset_schema_version']==SCHEMA_VERSION
 n=m['frames'];timeline=[json.loads(l) for l in (p/'video_frames.jsonl').read_text().splitlines()];assert len(timeline)==n
 diagnostics=p/'extensions/video_frame_diagnostics.jsonl'
 if diagnostics.exists():
  extra=[json.loads(l) for l in diagnostics.read_text().splitlines()];assert len(extra)==n and all(a['frame_idx']==b['frame_idx'] for a,b in zip(timeline,extra));timeline=[dict(a,**b) for a,b in zip(timeline,extra)]
 times=np.array([r['timestamp'] for r in timeline]);assert [r['frame_idx'] for r in timeline]==list(range(n));steps=np.array([r['step'] for r in timeline]);dt=m['physics_dt_s'];assert np.isclose(dt,.004);assert np.array_equal(steps,np.floor(np.arange(n)/m['fps']/dt+.5).astype(int));assert np.allclose(times,steps*dt,atol=1e-9);assert np.all(np.diff(times)>0);assert np.max(np.abs(times-np.arange(n)/m['fps']))<=dt/2+1e-8
 native_origin=None
 if (p/'result.json').exists():
  native_origin=json.loads((p/'result.json').read_text()).get('timeline_origin_sim_step')
 assert native_origin is not None,'Missing real simulator recording origin'
 if native_origin is not None:
  assert all(r.get('absolute_step')==native_origin+r['step'] for r in timeline),'Absolute native physics steps disagree with recording origin'
 tables={name:pq.read_table(p/(('extensions/' if name=='ee_delta_pose6' and (p/'extensions/ee_delta_pose6.parquet').exists() else '')+f'{name}.parquet')) for name in ['joint','ee_pose','ee_delta','action','ee_delta_pose6']}
 for name,t in tables.items():
  assert t.num_rows==n and t['frame_idx'].to_pylist()==list(range(n));assert np.allclose(t['timestamp'].to_numpy(),times,atol=1e-9)
  for f in t.schema:
   if f.name not in ['timestamp','frame_idx']:assert f.type==pa.float32() and np.isfinite(t[f.name].to_numpy()).all()
  expected={'joint':20,'ee_pose':16,'ee_delta':8,'action':20,'ee_delta_pose6':14}[name];assert t.num_columns==expected,(name,t.num_columns)
 for side in ['left','right']:
  pose=np.column_stack([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{i}'].to_numpy() for i in range(7)])
  delta=np.column_stack([tables['ee_delta'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy() for i in range(3)])
  assert np.allclose(delta,np.vstack([np.zeros((1,3)),np.diff(pose[:,:3],axis=0)]),atol=2e-6)
  assert np.allclose(np.linalg.norm(pose[:,3:],axis=1),1,atol=1e-3)
  assert all(f'{side}_arm_joint_states_{i}' in tables['joint'].column_names for i in range(7));assert all(f'{side}_joint_target_{i}' in tables['action'].column_names for i in range(9))
 seen={cam:[] for cam in CAMERAS}
 for batch in pq.ParquetFile(p/'depth.parquet').iter_batches(batch_size=8):
  for r in batch.to_pylist():
   assert r['cam_name'] in seen and r['depth_dtype']=='uint16_le' and r['depth_scale_m']==.001 and r['aligned_depth_to_color'];assert (r['depth_width'],r['depth_height'])==(640,480);assert len(r['depth_data'])==640*480*2
   seen[r['cam_name']].append(r['frame_idx'])
 assert all(ids==list(range(n)) for ids in seen.values())
 from scipy.spatial.transform import Rotation
 poses_by_side={side:np.column_stack([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{i}'].to_numpy() for i in range(7)]) for side in ['left','right']}
 for side,pose in poses_by_side.items():
  rotation=Rotation.from_quat(pose[:,[4,5,6,3]])
  expected=np.vstack([np.zeros((1,3)),(rotation[1:]*rotation[:-1].inv()).as_rotvec()])
  actual=np.column_stack([tables['ee_delta_pose6'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy() for i in range(3,6)])
  assert np.allclose(actual,expected,atol=1e-6),'Pose6 rotation delta disagrees with recorded orientations'
  for i in range(3):assert np.allclose(tables['ee_delta_pose6'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy(),tables['ee_delta'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy(),atol=1e-8)
 seen={cam:[] for cam in CAMERAS}
 for r in pq.read_table(p/'camera_pose.parquet').to_pylist():
  assert r['cam_name'] in seen and abs(r['timestamp']-times[r['frame_idx']])<1e-9
  a=np.asarray(r['camera_to_world']).reshape(4,4);
  if r['cam_name'] in ['cam_left_wrist','cam_right_wrist']:
   side='left' if r['cam_name']=='cam_left_wrist' else 'right';pose=poses_by_side[side][r['frame_idx']];rot=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix();hand=np.eye(4);hand[:3,:3]=rot;hand[:3,3]=pose[:3]-rot@np.asarray(m['tcp_offset_m']);mount=m['camera_metadata'][r['cam_name']].get('hand_to_camera',m['camera_metadata'][r['cam_name']].get('link6_to_camera'));assert np.allclose(a,hand@np.asarray(mount),atol=2e-5),'Wrist matrix disagrees with measured hand and TCP'
  assert np.isfinite(a).all() and np.allclose(a[3],[0,0,0,1]);assert np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-4);seen[r['cam_name']].append(r['frame_idx'])
 assert all(ids==list(range(n)) for ids in seen.values())
 report={'passed':True,'schema':SCHEMA_VERSION,'frames':n,'state_scalar':'float32','arm_dof':7,'finger_dof':2,'action_dof':9,'ee_delta_dof':3,'depth_rows':n*5,'camera_pose_rows':n*5,'timeline':'actual recording step * physics_dt_s; T32 nearest-tick cadence','physics_dt_s':dt,'wrist_measured_hand_check':True}
 (p/'storage_validation.json').write_text(json.dumps(report,indent=2)+'\n');return report

if __name__=='__main__':
 import sys
 print(json.dumps(validate_storage(Path(sys.argv[1])),indent=2))
