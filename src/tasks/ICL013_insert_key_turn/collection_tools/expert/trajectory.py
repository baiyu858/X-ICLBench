"""T13 uses the same physics-rate link6 trajectory tables as native ICL tasks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
SCHEMA_VERSION = 'shared_five_camera_three_trajectory_depth_parquet_v1'
WIDTHS = {'joint': 8, 'ee_pose': 7, 'ee_delta': 6}

def finalize_trajectories(directory, physics_dt):
    import json
    from core.common.five_camera_dataset import export_trajectories
    tracks = export_trajectories(directory)
    path = directory / 'modalities.json'
    metadata = _public_loads(path.read_text())
    metadata['grasp_tcp_offset_m'] = metadata.get('grasp_tcp_offset_m', metadata.get('tcp_offset_m'))
    metadata.update(trajectory_schema_version=SCHEMA_VERSION, ee_point='native link6 world origin', ee_pose='world xyz metres + quaternion wxyz', tcp_offset_m=[0.0, 0.0, 0.0], ee_delta='world XYZ difference + relative world rotation vector; first physics row zeros', trajectory_sampling='every physics tick', trajectory_hz=1 / physics_dt, ee_pose_source='native_link6_world_pose', synchronization='trajectory frame_idx is physics step; timestamp is simulation seconds; video_frames.jsonl maps RGB/depth frames to physics steps')
    for (filename, count) in tracks.items():
        metadata['parquet_rows'][filename.removesuffix('.parquet')] = count
    path.write_text(json.dumps(metadata, indent=2) + '\n')
    return (tracks, metadata)

def delta_from_poses(poses):
    poses = np.asarray(poses, dtype=float)
    out = np.zeros((len(poses), 6))
    out[1:, :3] = np.diff(poses[:, :3], axis=0)
    rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    out[1:, 3:] = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
    return out

def sample_robots(arms, previous):
    rows = []
    for (index, arm) in enumerate(arms):
        side = ('left', 'right')[index]
        order = [arm.names.index(f'joint{i}') for i in range(1, 9)]
        (p, r) = arm.pose()
        quat = Rotation.from_matrix(r).as_quat()
        pose = np.r_[p, quat[3], quat[:3]]
        old = previous.get(side)
        delta = np.zeros(6) if old is None else delta_from_poses([old, pose])[1]
        rows.append(dict(arm=side, joint_names=[arm.names[i] for i in order], positions=np.asarray(arm.robot.get_joint_positions())[order].tolist(), velocities=np.asarray(arm.robot.get_joint_velocities())[order].tolist(), joint_position_command=np.asarray(arm.commanded)[order].tolist(), ee_pose_world_xyz_wxyz=pose.tolist(), ee_delta_world_xyz_rotvec=delta.tolist(), phase=arm.phase, held_object=arm.target))
        previous[side] = pose
    return rows

def validate_trajectories(directory, physics_dt, physics_rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    values = {}
    counts = {}
    for (name, width) in WIDTHS.items():
        table = pq.read_table(directory / f'{name}.parquet')
        expected = ['frame_idx', 'timestamp'] + [f'{side}_{i}' for side in ('left', 'right') for i in range(width)]
        if table.column_names != expected or table.num_rows != physics_rows:
            raise ValueError(f'{name}: shared physics-rate schema/row mismatch')
        expected_schema = pa.schema([(col, pa.int64() if col == 'frame_idx' else pa.float64()) for col in expected])
        if not table.schema.equals(expected_schema):
            raise ValueError(f'{name}: shared trajectory dtype mismatch')
        for col in table.column_names:
            if table[col].null_count or not np.isfinite(table[col].to_numpy()).all():
                raise ValueError(f'{name}: null or nonfinite values')
        if table['frame_idx'].to_pylist() != list(range(physics_rows)) or not np.allclose(table['timestamp'].to_numpy(), np.arange(physics_rows) * physics_dt, rtol=0, atol=1e-09):
            raise ValueError(f'{name}: invalid physics frame index or timestamp')
        values[name] = {side: np.column_stack([table[f'{side}_{i}'].to_numpy() for i in range(width)]) for side in ('left', 'right')}
        counts[name] = table.num_rows
    for side in ('left', 'right'):
        poses = values['ee_pose'][side]
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, atol=0.0001):
            raise ValueError('Nonunit EE quaternion')
        if not np.allclose(values['ee_delta'][side], delta_from_poses(poses), rtol=0, atol=1e-06):
            raise ValueError('EE delta differs from consecutive world XYZ/relative rotation')
    return counts
