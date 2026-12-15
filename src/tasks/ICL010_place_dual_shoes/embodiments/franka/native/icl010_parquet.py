"""Bounded-memory standalone collector adapter for the project's Parquet schema.

State is sampled at the RGB/depth cadence. EE deltas are world XYZ differences
between successive observations (first row zero), not commanded actions.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from shared_runtime.lerobot_storage import encode_depth_uint16_mm, DEPTH_DTYPE, DEPTH_SCALE_M
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ICL001_pick_place_block.icl001_storage_schema import metadata_contract,standard_table


class SynchronizedParquet:
    def __init__(self, output, camera_resolutions, joint_names, *, fps, tcp_offset_m, common=None, chunk_frames=8):
        self.output = Path(output)
        self.cameras = {k: tuple(v) for k, v in camera_resolutions.items()}
        self.joint_names = joint_names
        self.common = common
        self.chunk_frames = chunk_frames
        self.frames = 0
        self.previous = {}
        self.last_sim_time = -1.
        self.closed = False
        self.rows = {k: [] for k in ('joint', 'ee_pose', 'ee_delta', 'ee_delta_pose6', 'depth', 'action', 'camera_pose')}
        self.writers = {}
        self.metadata = dict(format='project_shared_lerobot_modalities', fps=fps,
            cameras={k: {'resolution': list(v)} for k, v in self.cameras.items()},
            joint_names=joint_names, ee_point='panda_hand + local Z * tcp_offset_m',
            tcp_offset_m=tcp_offset_m, ee_pose='world xyz metres + quaternion wxyz',
            ee_delta='world XYZ current minus previous observation; first frame zeros; not action',
            joint_units='arm radians; finger metres', action='joint position targets held during the sampled step',
            depth=dict(dtype=DEPTH_DTYPE, scale_m=DEPTH_SCALE_M, invalid_value=0,
                       meaning='distance_to_image_plane', alignment='same render product as RGB'),
            camera_pose='camera_to_world row-major 4x4; USD camera -Z forward, +Y up',
            synchronization='frame_idx shared across tables/video_frames.jsonl; timestamp is simulation seconds')

    @staticmethod
    def _vector(value, size, name):
        v = np.asarray(value, dtype=np.float64)
        if v.shape != (size,) or not np.all(np.isfinite(v)):
            raise ValueError(f'Invalid {name}: expected finite ({size},), got {v.shape}')
        return v

    def append(self, timestamp, robots, depths, camera_matrices):
        if self.closed:
            raise RuntimeError('Recorder already closed')
        if not np.isfinite(timestamp) or timestamp <= self.last_sim_time:
            raise ValueError('Timestamps must increase strictly')
        sim_timestamp=timestamp
        if set(depths) != set(self.cameras) or set(camera_matrices) != set(self.cameras):
            raise ValueError('Every frame must contain depth and pose for all cameras')
        index = self.frames
        timestamp=sim_timestamp
        joint = dict(frame_idx=index, timestamp=float(timestamp))
        pose, delta, delta6, action = (dict(joint) for _ in range(4))
        next_poses = {}
        for arm in ('left', 'right'):
            item = robots[arm]
            q = self._vector(item['joint'], 7, arm+' joints')
            fingers = self._vector(item['fingers'], 2, arm+' fingers')
            ee = self._vector(item['ee_pose'], 7, arm+' EE pose')
            if not np.isclose(np.linalg.norm(ee[3:]), 1., atol=1e-3):
                raise ValueError('EE quaternion must be unit length')
            targets = self._vector(item['target'], 9, arm+' targets')
            dx = ee[:3]-self.previous[arm][:3] if arm in self.previous else np.zeros(3)
            prior=self.previous.get(arm)
            rotvec=(Rotation.from_quat(ee[[4,5,6,3]]) * Rotation.from_quat(prior[[4,5,6,3]]).inv()).as_rotvec() if prior is not None else np.zeros(3)
            for prefix, values, table in (
                (f'{arm}_arm_joint_states', q, joint), (f'{arm}_ee_joint_states', fingers, joint),
                (f'{arm}_arm_joint_state_ee_pose_absolute', ee, pose),
                (f'{arm}_arm_joint_state_ee_delta_cartesian', dx, delta),
                (f'{arm}_joint_target', targets, action)):
                for j, v in enumerate(values):
                    table[f'{prefix}_{j}'] = np.float32(v)
            for j,v in enumerate(np.r_[dx,rotvec]):
                delta6[f'{arm}_arm_joint_state_ee_delta_cartesian_{j}']=np.float32(v)
            next_poses[arm] = ee.copy()
        joint = {key: joint[key] for key in ['frame_idx', 'timestamp'] +
                 [f'{arm}_{kind}_{j}' for kind, size in (('arm_joint_states', 7), ('ee_joint_states', 2))
                  for arm in ('left', 'right') for j in range(size)]}
        depth_rows, camera_rows = [], []
        for name, (width, height) in self.cameras.items():
            encoded = encode_depth_uint16_mm(depths[name])
            if encoded.shape != (height, width) or not encoded.any():
                raise ValueError(f'{name}: empty or wrong-sized depth image')
            raw = encoded.tobytes()
            depth_rows.append(dict(frame_idx=index, cam_name=name, depth_data=raw,
                depth_width=width, depth_height=height, depth_dtype=DEPTH_DTYPE,
                depth_nbytes=len(raw), depth_scale_m=DEPTH_SCALE_M, aligned_depth_to_color=True))
            matrix = np.asarray(camera_matrices[name], dtype=float)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError(f'{name}: invalid camera-to-world matrix')
            camera_rows.append(dict(frame_idx=index, timestamp=float(timestamp), cam_name=name,
                                    camera_to_world=matrix.reshape(-1).tolist()))
        # Commit only after every modality passes validation.
        for key, row in (('joint', joint), ('ee_pose', pose), ('ee_delta', delta),('ee_delta_pose6',delta6),('action', action)):
            self.rows[key].append(row)
        self.rows['depth'].extend(depth_rows)
        self.rows['camera_pose'].extend(camera_rows)
        self.previous = next_poses
        self.last_sim_time = sim_timestamp
        self.frames += 1
        if self.frames % self.chunk_frames == 0:
            self.flush()

    def flush(self):
        for name, rows in self.rows.items():
            if not rows:
                continue
            table = standard_table(pa.Table.from_pylist(rows),name)
            if name not in self.writers:
                self.writers[name] = pq.ParquetWriter(self.output/f'{name}.parquet', table.schema, compression='zstd')
            self.writers[name].write_table(table)
            rows.clear()

    def close(self, expected_frames, camera_metadata=None):
        if self.closed:
            raise RuntimeError('Recorder already closed')
        try:
            self.flush()
        finally:
            for writer in self.writers.values():
                writer.close()
            self.closed = True
        if self.frames == 0 or self.frames != expected_frames:
            raise ValueError(f'Frame count mismatch: {self.frames} != {expected_frames}')
        counts = {}
        for name in self.rows:
            count = pq.ParquetFile(self.output/f'{name}.parquet').metadata.num_rows
            expected = self.frames * (len(self.cameras) if name in ('depth', 'camera_pose') else 1)
            if count != expected:
                raise ValueError(f'{name}: {count} rows != {expected}')
            counts[name] = count
        if self.common is not None:
            cameras={name:{'file':(camera_metadata or {}).get(name,{}).get('file'),'resolution':list(size)} for name,size in self.cameras.items()}
            self.metadata=metadata_contract(self.common,self.frames,cameras,counts,self.metadata['fps'])
            self.metadata['physics_dt_s']=self.common['physics']['dt_s']
            self.metadata['camera_metadata']=camera_metadata
        else:self.metadata.update(frames=self.frames, parquet_rows=counts, camera_metadata=camera_metadata)
        (self.output/'modalities.json').write_text(json.dumps(self.metadata, indent=2)+'\n')
        return dict(passed=True, frames=self.frames, parquet_rows=counts, metadata='modalities.json')
