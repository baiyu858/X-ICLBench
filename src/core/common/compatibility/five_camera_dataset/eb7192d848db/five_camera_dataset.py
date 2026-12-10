"""Strict five-camera RGB/depth and complete dual-arm trajectory contract."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import os
import tempfile
from pathlib import Path
import numpy as np
CAMERAS = {'cam_head', 'cam_left_wrist', 'cam_right_wrist', 'cam_left_front', 'cam_right_front'}

def export_trajectories(directory):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    rows = [_public_loads(line) for line in (directory / 'trajectory.jsonl').read_text().splitlines()]
    if not rows:
        raise ValueError('Empty state trajectory')
    counts = {}
    for (filename, key, width) in [('joint.parquet', 'positions', None), ('ee_pose.parquet', 'ee_pose_world_xyz_wxyz', 7), ('ee_delta.parquet', 'ee_delta_world_xyz_rotvec', 6)]:
        data = {'frame_idx': list(range(len(rows))), 'timestamp': [r['time_s'] for r in rows]}
        for side in ('left', 'right'):
            values = [next((robot for robot in row['robots'] if robot['arm'] == side))[key] for row in rows]
            array = np.asarray(values, dtype=float)
            if array.ndim != 2 or (width is not None and array.shape[1] != width) or (not np.isfinite(array).all()):
                raise ValueError(f'Incomplete {side} {filename}')
            if width is None and array.shape[1] != 8:
                raise ValueError('Require all six arm joints and two finger joints per arm')
            for i in range(array.shape[1]):
                data[f'{side}_{i}'] = array[:, i]
        with tempfile.TemporaryDirectory(prefix='robodojo_tracks_') as scratch:
            local = Path(scratch) / filename
            pq.write_table(pa.table(data), local, compression='zstd')
            if pq.read_table(local).num_rows != len(rows):
                raise ValueError(f'Trajectory write verification failed: {filename}')
            staged = directory / (filename + '.tmp')
            import shutil
            shutil.copyfile(local, staged)
            if pq.read_table(staged).num_rows != len(rows):
                raise ValueError(f'Trajectory copy verification failed: {filename}')
            os.replace(staged, directory / filename)
        counts[filename] = len(rows)
    return counts

def validate_dataset(directory, result, frames, steps):
    import pyarrow.parquet as pq
    from core.common.multi_camera_capture import validate_camera_videos
    directory = Path(directory)
    if frames <= 1 or set(result.get('camera_videos', {})) != CAMERAS:
        raise ValueError('Exactly FIVE nonempty camera streams required')
    video = validate_camera_videos(directory, result, frames, include_third_person=True)
    index = [_public_loads(x) for x in (directory / 'video_frames.jsonl').read_text().splitlines()]
    if len(index) != frames or [r['frame'] for r in index] != list(range(frames)):
        raise ValueError('RGB frame timeline incomplete')
    for row in index:
        if set(row['depth']) != CAMERAS or not 0 <= row['step'] <= steps:
            raise ValueError('Five-camera depth/frame synchronization incomplete')
        if any((meta['frame'] != row['frame'] for meta in row['depth'].values())):
            raise ValueError('Depth and video frame indices differ')
    trajectory = {}
    pose_arrays = {}
    delta_arrays = {}
    timeline = None
    for (filename, width) in [('joint.parquet', 8), ('ee_pose.parquet', 7), ('ee_delta.parquet', 6)]:
        table = pq.read_table(directory / filename)
        required = {'frame_idx', 'timestamp'} | {f'{side}_{i}' for side in ('left', 'right') for i in range(width)}
        if set(table.column_names) != required or table.num_rows != steps + 1:
            raise ValueError(f'Incomplete trajectory schema or rows: {filename}')
        values = table.to_pandas()
        if not np.isfinite(values.to_numpy()).all() or list(values.frame_idx) != list(range(steps + 1)):
            raise ValueError(f'Invalid trajectory values: {filename}')
        times = values.timestamp.to_numpy()
        if not np.allclose(times, np.arange(steps + 1) * result['physics_dt_s'], atol=1e-09):
            raise ValueError(f'Invalid physics timestamps: {filename}')
        if timeline is not None and (not np.array_equal(times, timeline)):
            raise ValueError('Three trajectory timelines differ')
        for side in ('left', 'right'):
            if filename == 'ee_pose.parquet':
                pose_arrays[side] = values[[f'{side}_{i}' for i in range(7)]].to_numpy()
            elif filename == 'ee_delta.parquet':
                delta_arrays[side] = values[[f'{side}_{i}' for i in range(6)]].to_numpy()
        timeline = times
        trajectory[filename] = table.num_rows
    from scipy.spatial.transform import Rotation
    for (side, poses) in pose_arrays.items():
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, atol=0.0001):
            raise ValueError('Invalid end-effector quaternion')
        rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
        expected = np.zeros((len(poses), 6))
        expected[1:, :3] = np.diff(poses[:, :3], axis=0)
        expected[1:, 3:] = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
        if not np.allclose(delta_arrays[side], expected, atol=1e-06):
            raise ValueError('End-effector delta does not match measured consecutive poses')
    seen = {name: set() for name in CAMERAS}
    depth_file = pq.ParquetFile(directory / 'depth.parquet')
    for batch in depth_file.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            (name, frame) = (row['cam_name'], row['frame_idx'])
            if name not in CAMERAS or frame in seen[name]:
                raise ValueError('Duplicate/unknown depth frame')
            if row['depth_dtype'] != 'uint16_le' or row['depth_scale_m'] != 0.001 or row['depth_width'] != 640 or (row['depth_height'] != 480) or (len(row['depth_data']) != 640 * 480 * 2) or (row['depth_nbytes'] != 640 * 480 * 2) or (row['aligned_depth_to_color'] is not True):
                raise ValueError('Invalid depth encoding/dimensions/alignment')
            if not np.any(np.frombuffer(row['depth_data'], dtype='<u2')):
                raise ValueError('Entire depth frame is zero')
            seen[name].add(frame)
    if any((ids != set(range(frames)) for ids in seen.values())):
        raise ValueError('Depth missing a frame or camera')
    for row in index:
        if abs(row['time_s'] - timeline[row['step']]) > 1e-09:
            raise ValueError('Camera timestamps do not match physics states')
    return {'passed': True, 'camera_count': 5, 'camera_names': sorted(CAMERAS), 'video_frames': video, 'trajectory_rows': trajectory, 'depth_rows': {name: len(ids) for (name, ids) in seen.items()}, 'depth_total_rows': depth_file.metadata.num_rows, 'depth_scale_m': 0.001, 'physics_samples': steps + 1}
