"""Strict five-camera RGB/depth and complete dual-arm trajectory contract."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
CAMERAS = {'cam_head', 'cam_left_wrist', 'cam_right_wrist', 'cam_left_front', 'cam_right_front'}

def export_trajectories(directory, *, rows=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    if rows is None:
        rows = [_public_loads(line) for line in (directory / 'trajectory.jsonl').read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty state trajectory')
    def robot_for(row, side, index):
        robots = row.get('robots')
        if not isinstance(robots, list) or len(robots) != 2:
            raise ValueError(f'Trajectory row {index} must contain exactly two robots')
        labeled = [robot for robot in robots if robot.get('arm') == side]
        if len(labeled) == 1:
            return labeled[0]
        if any(robot.get('arm') in ('left', 'right') for robot in robots):
            raise ValueError(f'Trajectory row {index} has an incomplete arm mapping')
        return robots[0 if side == 'left' else 1]

    def vector(robot, key, side, filename, index, width):
        value = robot.get(key)
        if key == 'ee_pose_world_xyz_wxyz' and value is None:
            value = robot.get('pose_world_xyz_wxyz')
        if key == 'ee_delta_world_xyz_rotvec' and value is None:
            from scipy.spatial.transform import Rotation
            current_pose = np.asarray(robot.get('ee_pose_world_xyz_wxyz', robot.get('pose_world_xyz_wxyz')), dtype=float)
            if index == 0:
                value = np.zeros(6)
            else:
                previous_robot = robot_for(rows[index - 1], side, index - 1)
                previous_pose = np.asarray(previous_robot.get('ee_pose_world_xyz_wxyz', previous_robot.get('pose_world_xyz_wxyz')), dtype=float)
                current_rotation = Rotation.from_quat(np.roll(current_pose[3:], -1))
                previous_rotation = Rotation.from_quat(np.roll(previous_pose[3:], -1))
                value = np.r_[current_pose[:3] - previous_pose[:3], (current_rotation * previous_rotation.inv()).as_rotvec()]
        if key == 'ee_delta_world_xyz_rotvec' and isinstance(value, dict):
            value = [*value.get('translation_m', ()), *value.get('rotation_rad', ())]
        array = np.asarray(value, dtype=float)
        if array.shape != (width,) or not np.isfinite(array).all():
            raise ValueError(f'Incomplete {side} {filename} at trajectory row {index}')
        return array

    timestamps = np.asarray([row.get('time_s', row.get('timestamp')) for row in rows], dtype=float)
    if timestamps.shape != (len(rows),) or not np.isfinite(timestamps).all():
        raise ValueError('Trajectory timestamps must be finite numbers')
    counts = {}
    for (filename, key, width) in [('joint.parquet', 'positions', None), ('ee_pose.parquet', 'ee_pose_world_xyz_wxyz', 7), ('ee_delta.parquet', 'ee_delta_world_xyz_rotvec', 6)]:
        data = {'frame_idx': list(range(len(rows))), 'timestamp': timestamps}
        for side in ('left', 'right'):
            values = [vector(robot_for(row, side, row_index), key, side, filename, row_index, 8 if width is None else width) for row_index, row in enumerate(rows)]
            array = np.asarray(values, dtype=float)
            for i in range(array.shape[1]):
                data[f'{side}_{i}'] = array[:, i]
        from core.common.nas_integrity import write_verified_table
        write_verified_table(pa.table(data), directory / filename, compression='zstd')
        counts[filename] = len(rows)
    return counts


def validate_trajectory_parquets(directory, *, expected_rows=None, expected_dt=None):
    import pyarrow.parquet as pq
    from scipy.spatial.transform import Rotation

    directory = Path(directory)
    tables = {}
    timestamps = None
    for (name, width) in (('joint', 8), ('ee_pose', 7), ('ee_delta', 6)):
        table = pq.read_table(directory / f'{name}.parquet')
        expected_columns = ['frame_idx', 'timestamp'] + [
            f'{side}_{index}' for side in ('left', 'right') for index in range(width)
        ]
        if table.column_names != expected_columns:
            raise ValueError(f'{name}.parquet has an unexpected schema')
        if expected_rows is not None and table.num_rows != expected_rows:
            raise ValueError(f'{name}.parquet has {table.num_rows} rows, expected {expected_rows}')
        frame_indices = table['frame_idx'].to_pylist()
        if frame_indices != list(range(table.num_rows)):
            raise ValueError(f'{name}.parquet frame indices are incomplete')
        table_times = table['timestamp'].to_numpy()
        if not np.isfinite(table_times).all():
            raise ValueError(f'{name}.parquet timestamps are invalid')
        if expected_dt is not None and not np.allclose(
            table_times, np.arange(table.num_rows) * expected_dt, rtol=0, atol=1e-8
        ):
            raise ValueError(f'{name}.parquet timestamps differ from the physics clock')
        if timestamps is not None and not np.array_equal(table_times, timestamps):
            raise ValueError('Trajectory Parquet timelines differ')
        timestamps = table_times
        if any(column.null_count or not np.isfinite(column.to_numpy()).all() for column in table.columns):
            raise ValueError(f'{name}.parquet contains invalid values')
        tables[name] = table

    for side in ('left', 'right'):
        poses = np.column_stack([tables['ee_pose'][f'{side}_{index}'].to_numpy() for index in range(7)])
        deltas = np.column_stack([tables['ee_delta'][f'{side}_{index}'].to_numpy() for index in range(6)])
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, atol=1e-3):
            raise ValueError(f'{side} end-effector quaternion is not normalized')
        rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
        expected = np.zeros((len(poses), 6))
        expected[1:, :3] = np.diff(poses[:, :3], axis=0)
        expected[1:, 3:] = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
        if not np.allclose(deltas, expected, atol=2e-5):
            raise ValueError(f'{side} end-effector deltas differ from successive measured poses')
    return tables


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
