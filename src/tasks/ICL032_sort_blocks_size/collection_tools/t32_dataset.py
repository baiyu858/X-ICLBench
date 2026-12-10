"""Bounded-memory adapter to the public five-camera synchronized storage API."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.camera_profile import OFFICIAL_RESOLUTION, RECORDING_FPS
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES
from core.common.synchronized_parquet import SynchronizedParquet
CAMERAS = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
SCHEMA_VERSION = 't32_shared_synchronized_v2'

def capture_due(step, frame_count, dt):
    """Nearest physics tick to the next shared video deadline; never duplicate t=0."""
    return step >= max(1, int(np.floor(frame_count / RECORDING_FPS / dt + 0.5)))

class T32Modalities:

    def __init__(self, episode):
        self.episode = episode
        self.depths = {}
        self.writer = None
        self.paths = {}
        self.mounts = {}
        self.closed = False

    def configure(self):
        from pxr import Usd, UsdGeom
        ep = self.episode
        manager = ep.native_env.camera_manager
        for name in CAMERAS:
            if name in CAMERA_FILES:
                index = list(manager.camera_names[0]).index(name)
                camera = manager.cameras[0][index]
                path = camera.prim_path
                resolution = tuple(map(int, camera.get_resolution()))
            else:
                path = '/World/' + name
                resolution = OFFICIAL_RESOLUTION
            sensor = UsdGeom.Camera(ep.stage.GetPrimAtPath(path))
            if not sensor or resolution != OFFICIAL_RESOLUTION:
                raise RuntimeError(f'Invalid shared camera: {name}')
            self.paths[name] = path
            self.camera_videos[name].update(prim_path=path, resolution=list(resolution))
            for (index, arm) in enumerate(ep.arms):
                root = getattr(arm, 'root_path', None)
                if root and path.startswith(root + '/'):
                    anchor = ep.stage.GetPrimAtPath(root + '/link6')
                    anchor_world = np.array(UsdGeom.Xformable(anchor).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                    camera_world = np.array(UsdGeom.Xformable(sensor).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                    relative = np.linalg.inv(anchor_world) @ camera_world
                    self.mounts[name] = (index, relative)
                    self.camera_videos[name]['link6_to_camera'] = relative.tolist()
        self.writer = SynchronizedParquet(ep.args.output_dir, {name: OFFICIAL_RESOLUTION for name in CAMERAS}, {side: [arm.names[i] for i in arm.arm + arm.grip] for (side, arm) in zip(('left', 'right'), ep.arms)}, fps=RECORDING_FPS, tcp_offset_m=[0.151, 0.0, -0.000244], chunk_frames=4)
        self.writer.metadata['ee_point'] = 'native link6 world pose + rotation @ exact TCP XYZ'
        self.writer.metadata['camera_pose'] = 'measured native link6 pose @ fixed USD camera mount for wrists; USD world pose for fixed cameras'

    def record_depth(self, name, depth):
        if name not in CAMERAS or name in self.depths:
            raise RuntimeError(f'Unexpected or duplicate camera: {name}')
        self.depths[name] = np.asarray(depth).copy()
        (width, height) = OFFICIAL_RESOLUTION
        return dict(file='depth.parquet', frame=self.writer.frames, width=width, height=height, dtype='uint16_le', scale_m=0.001, meaning='distance_to_image_plane')

    def record_frame(self, index, depth_metadata):
        from pxr import Usd, UsdGeom
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import TCP
        ep = self.episode
        if index != self.writer.frames:
            raise RuntimeError('Video/Parquet frame mismatch')
        robots = {}
        wrist_poses = {}
        for (side, arm) in zip(('left', 'right'), ep.arms):
            q = arm.robot.get_joint_positions()
            (p, r) = arm.pose()
            wrist = np.eye(4)
            wrist[:3, :3] = r
            wrist[:3, 3] = p
            wrist_poses[len(wrist_poses)] = wrist
            robots[side] = dict(joint=q[arm.arm], fingers=q[arm.grip], ee_pose=np.r_[p + r @ TCP, np.roll(Rotation.from_matrix(r).as_quat(), 1)], target=arm.commanded[arm.arm + arm.grip])
        matrices = {name: np.array(UsdGeom.Xformable(ep.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T for (name, path) in self.paths.items()}
        for (name, (arm_index, relative)) in self.mounts.items():
            matrices[name] = wrist_poses[arm_index] @ relative
        timestamp = ep.step_count * ep.physics_dt
        self.writer.append(timestamp, robots, self.depths, matrices)
        self.depths.clear()
        row = dict(frame_idx=index, frame=index, step=ep.step_count, timestamp=timestamp, time_s=timestamp, depth=depth_metadata)
        ep.video_index.write(json.dumps(row) + '\n')
        frame = ep.snapshot()
        frame.update(timestamp=timestamp, frame_idx=index, step=ep.step_count)
        ep.stability_samples.append(frame)
        ep.trajectory.write(json.dumps(frame) + '\n')
        ep.frame_count = self.writer.frames

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.depths.clear()
        if self.writer is not None:
            self.episode.result['parquet_validation'] = self.writer.close(self.writer.frames, self.camera_videos)
            self.episode.result['dataset_schema_version'] = SCHEMA_VERSION

def validate_modalities(directory, report):
    """Validate the same timeline across all public tables, with bounded depth reads."""
    import pyarrow.parquet as pq
    directory = Path(directory)
    frames = report['video_frames']
    if report.get('dataset_schema_version') != SCHEMA_VERSION:
        raise ValueError('T32 requires the current shared synchronized dataset schema')
    timeline = [_public_loads(line) for line in (directory / 'video_frames.jsonl').open()]
    if len(timeline) != frames or [r.get('frame_idx') for r in timeline] != list(range(frames)):
        raise ValueError('Video frame index is incomplete or duplicated')
    times = np.asarray([row['timestamp'] for row in timeline])
    steps = np.asarray([row['step'] for row in timeline])
    dt = report['physics_dt_s']
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or (not np.allclose(times, steps * dt, atol=1e-09)) or (np.max(np.abs(times - np.arange(frames) / RECORDING_FPS)) > dt / 2 + 1e-08):
        raise ValueError('Capture timestamps differ from the shared physics/video timeline')
    metadata = _public_loads((directory / 'modalities.json').read_text())
    if metadata.get('frames') != frames or metadata.get('fps') != RECORDING_FPS or set(metadata.get('cameras', {})) != set(CAMERAS):
        raise ValueError('Shared modality metadata does not describe all five cameras')
    tables = {}
    for name in ('joint', 'ee_pose', 'ee_delta', 'action'):
        table = pq.read_table(directory / f'{name}.parquet')
        tables[name] = table
        if table.num_rows != frames or table['frame_idx'].to_pylist() != list(range(frames)) or (not np.allclose(table['timestamp'].to_numpy(), times, atol=1e-09)):
            raise ValueError(f'{name}: frame or time mismatch')
        for column in table.columns:
            if column.null_count or not np.isfinite(column.to_numpy()).all():
                raise ValueError(f'{name}: invalid trajectory values')
        for side in ('left', 'right'):
            prefix = {'joint': f'{side}_arm_joint_states_', 'ee_pose': f'{side}_arm_joint_state_ee_pose_absolute_', 'ee_delta': f'{side}_arm_joint_state_ee_delta_cartesian_', 'action': f'{side}_joint_target_'}[name]
            expected = {'joint': 6, 'ee_pose': 7, 'ee_delta': 3, 'action': 8}[name]
            if any((prefix + str(i) not in table.column_names for i in range(expected))):
                raise ValueError(f'{name}: shared field names missing')
            if name == 'joint' and any((f'{side}_ee_joint_states_{i}' not in table.column_names for i in range(2))):
                raise ValueError('joint: missing measured finger positions')
    for side in ('left', 'right'):
        position = np.column_stack([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{i}'].to_numpy() for i in range(3)])
        delta = np.column_stack([tables['ee_delta'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy() for i in range(3)])
        if not np.allclose(delta, np.vstack([np.zeros((1, 3)), np.diff(position, axis=0)]), atol=2e-06):
            raise ValueError('ee_delta differs from successive measured TCP observations')
        quat = np.column_stack([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{i}'].to_numpy() for i in range(3, 7)])
        if not np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=0.001):
            raise ValueError('Invalid measured EE quaternion')
    cameras = {name: [] for name in CAMERAS}
    depth = pq.ParquetFile(directory / 'depth.parquet')
    for batch in depth.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            name = row['cam_name']
            if name not in cameras or (row['depth_width'], row['depth_height']) != OFFICIAL_RESOLUTION or row['depth_dtype'] != 'uint16_le' or (row['depth_scale_m'] != 0.001) or (not row['aligned_depth_to_color']) or (len(row['depth_data']) != 640 * 480 * 2):
                raise ValueError('Invalid depth camera, dimensions, encoding or alignment')
            cameras[name].append(row['frame_idx'])
    if any((indices != list(range(frames)) for indices in cameras.values())):
        raise ValueError('Depth frame indices differ from RGB')
    poses = pq.read_table(directory / 'camera_pose.parquet')
    if poses.num_rows != frames * 5:
        raise ValueError('Missing camera poses')
    seen = {name: [] for name in CAMERAS}
    camera_metadata = metadata.get('camera_metadata', {})
    for row in poses.to_pylist():
        if row['cam_name'] not in CAMERAS or not 0 <= row['frame_idx'] < frames or abs(row['timestamp'] - times[row['frame_idx']]) > 1e-09:
            raise ValueError('Camera pose timeline mismatch')
        matrix = np.asarray(row['camera_to_world'])
        if matrix.shape != (16,) or not np.isfinite(matrix).all():
            raise ValueError('Invalid camera-to-world matrix')
        mount = camera_metadata.get(row['cam_name'], {}).get('link6_to_camera')
        if mount is not None:
            side = 'left' if row['cam_name'] == 'cam_left_wrist' else 'right'
            i = row['frame_idx']
            pose = np.array([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{j}'][i].as_py() for j in range(7)])
            r = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
            from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import TCP
            wrist = np.eye(4)
            wrist[:3, :3] = r
            wrist[:3, 3] = pose[:3] - r @ TCP
            if not np.allclose(matrix.reshape(4, 4), wrist @ np.asarray(mount), atol=2e-05):
                raise ValueError('Wrist camera pose does not follow measured native link6')
        seen[row['cam_name']].append(row['frame_idx'])
    if any((indices != list(range(frames)) for indices in seen.values())):
        raise ValueError('Duplicate or missing camera pose frames')
    return dict(video_frames_per_camera=frames, trajectory_rows=frames, depth_rows=frames * 5)
