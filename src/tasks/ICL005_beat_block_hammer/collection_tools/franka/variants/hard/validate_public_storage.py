"""Read and validate six delivered public Parquet tables, without converting schema."""
import json,sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

def validate(p):
 p=Path(p);result=json.loads((p/'result.json').read_text());m=json.loads((p/'modalities.json').read_text());n=result['frames'];tl=[json.loads(x) for x in (p/'video_frames.jsonl').read_text().splitlines()];ts=np.array([x['timestamp'] for x in tl]);steps=np.array([x['step'] for x in tl]);checks={}
 checks['timeline']=len(tl)==n and [x['frame_idx'] for x in tl]==list(range(n)) and np.array_equal(steps,np.floor(np.arange(n)/30/.004+.5).astype(int)) and np.allclose(ts,steps*.004,atol=1e-9)
 tables={k:pq.read_table(p/(k+'.parquet')) for k in ['joint','ee_pose','ee_delta','action']}
 for k,t in tables.items():
  checks[k+'_rows_clock']=t.num_rows==n and t['frame_idx'].to_pylist()==list(range(n)) and np.allclose(t['timestamp'].to_numpy(),ts,atol=1e-9)
  checks[k+'_schema_finite']=t.num_columns==dict(joint=20,ee_pose=16,ee_delta=8,action=20)[k] and all(f.type==pa.float32() and np.isfinite(t[f.name].to_numpy()).all() for f in t.schema if f.name not in ['frame_idx','timestamp'])
 poses={}
 for side in ['left','right']:
  pose=np.column_stack([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{i}'].to_numpy() for i in range(7)]);poses[side]=pose
  delta=np.column_stack([tables['ee_delta'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy() for i in range(3)])
  checks[side+'_ee_delta']=np.allclose(delta,np.vstack([np.zeros((1,3)),np.diff(pose[:,:3],axis=0)]),atol=2e-6) and np.allclose(np.linalg.norm(pose[:,3:],axis=1),1,atol=1e-3)
 cams=list(m['cameras']);seen={c:[] for c in cams};valid=True
 for batch in pq.ParquetFile(p/'depth.parquet').iter_batches(batch_size=8):
  for r in batch.to_pylist():
   valid=valid and r['cam_name'] in seen and r['depth_dtype']=='uint16_le' and r['depth_scale_m']==.001 and r['aligned_depth_to_color'] and (r['depth_width'],r['depth_height'])==(640,480) and len(r['depth_data'])==640*480*2 and r['depth_nbytes']==640*480*2
   if r['cam_name'] in seen:seen[r['cam_name']].append(r['frame_idx'])
 checks['all_depth_rows']=valid and len(cams)==5 and all(v==list(range(n)) for v in seen.values())
 seen={c:[] for c in cams};valid=True;wrist=True
 for r in pq.read_table(p/'camera_pose.parquet').to_pylist():
  a=np.asarray(r['camera_to_world']).reshape(4,4);valid=valid and r['cam_name'] in seen and abs(r['timestamp']-ts[r['frame_idx']])<1e-9 and np.isfinite(a).all() and np.allclose(a[3],[0,0,0,1]) and np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-4)
  if r['cam_name'] in seen:seen[r['cam_name']].append(r['frame_idx'])
  if r['cam_name'] in ['cam_left_wrist','cam_right_wrist']:
   side='left' if r['cam_name']=='cam_left_wrist' else 'right';pose=poses[side][r['frame_idx']];rot=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix();hand=np.eye(4);hand[:3,:3]=rot;hand[:3,3]=pose[:3]-rot@np.asarray(m['tcp_offset_m']);meta=m['camera_metadata'][r['cam_name']];mount=meta.get('hand_to_camera',meta.get('link6_to_camera'));wrist=wrist and mount is not None and np.allclose(a,hand@np.asarray(mount),atol=2e-5)
 checks['camera_rows_matrices']=valid and all(v==list(range(n)) for v in seen.values());checks['measured_wrist']=wrist
 checks={k:bool(v) for k,v in checks.items()};return dict(passed=all(checks.values()),frames=n,checks=checks,scope='complete six public tables; source format preserved')
if __name__=='__main__':
 r=validate(sys.argv[1]);print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
