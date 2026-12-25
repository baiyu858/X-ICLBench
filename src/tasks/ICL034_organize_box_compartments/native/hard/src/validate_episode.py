"""Independent modality validation; never accepts a partial diagnostic rollout."""
from pathlib import Path
import json
import cv2
import numpy as np
import pyarrow.parquet as pq
from core.common.episode_recorder import CAMERAS

def validate_modalities(directory,require_dynamic=True):
    cv2.setNumThreads(1)
    root=Path(directory);failures=[];counts={};dynamic=0
    try:
        rows=[json.loads(x) for x in (root/'video_frames.jsonl').read_text().splitlines()]
        count=len(rows)
        if not count:failures.append('no_frames')
        if [r['frame_idx'] for r in rows]!=list(range(count)):failures.append('noncontiguous_frame_idx')
        times=np.array([r['timestamp'] for r in rows])
        if count>1 and (not np.all(np.diff(times)>0) or np.max(np.abs(np.diff(times)-1/30))>.005):failures.append('invalid_timestamps')
        for camera,file in CAMERAS.items():
            cap=cv2.VideoCapture(str(root/file));n=0;first=last=None
            if abs(cap.get(cv2.CAP_PROP_FPS)-30)>.01:failures.append('wrong_fps:'+camera)
            while True:
                ok,frame=cap.read()
                if not ok:break
                if frame.shape!=(480,640,3):failures.append('wrong_resolution:'+camera)
                if first is None:first=frame.copy()
                last=frame;n+=1
            cap.release();counts[camera]=n
            if n!=count:failures.append('video_count:'+camera)
            if first is not None:
                cv2.imwrite(str(root/(camera+'.jpg')),first)
                if np.mean(np.abs(last.astype(float)-first.astype(float)))>.3:dynamic+=1
        for name in ('joint','ee_pose','ee_delta'):
            t=pq.read_table(root/(name+'.parquet'));d=t.to_pydict()
            if t.num_rows!=count or d['frame_idx']!=list(range(count)):failures.append('state_frame_count:'+name)
            if not np.allclose(d['timestamp'],times,atol=1e-8):failures.append('state_timestamp:'+name)
            numeric=t.drop(['frame_idx','timestamp']).to_pandas().to_numpy()
            if not np.isfinite(numeric).all():failures.append('nonfinite:'+name)
        depth_counts={n:0 for n in CAMERAS}
        for batch in pq.ParquetFile(root/'depth.parquet').iter_batches(batch_size=10):
            for row in batch.to_pylist():
                name=row['cam_name']
                if name not in depth_counts or row['frame_idx']!=depth_counts[name]:failures.append('depth_index');continue
                depth_counts[name]+=1
                if row['depth_dtype']!='uint16_le' or row['depth_scale_m']!=.001 or not row['aligned_depth_to_color']:failures.append('depth_schema')
                decoded=np.frombuffer(row['depth_data'],dtype='<u2')
                if decoded.size!=640*480 or not decoded.any():failures.append('depth_payload')
        if any(n!=count for n in depth_counts.values()):failures.append('depth_count')
        if require_dynamic and dynamic==0:failures.append('static_videos')
        return {'passed':not failures,'failure_reasons':sorted(set(failures)),'frames':count,'video_counts':counts,'depth_counts':depth_counts,'dynamic_cameras':dynamic}
    except Exception as exc:
        return {'passed':False,'failure_reasons':failures+[type(exc).__name__+': '+str(exc)],'video_counts':counts}

def accepted(directory):
    root=Path(directory);result=json.loads((root/'result.json').read_text());exit_code=json.loads((root/'exit_code.json').read_text())
    modalities=validate_modalities(root)
    return bool(result.get('complete_task') and result.get('success') and result.get('official_reward_passed') and
                result.get('strict_success',{}).get('success') and exit_code.get('process_exit_code')==0 and modalities['passed'])
