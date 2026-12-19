"""Bounded-memory adapter to the public five-camera synchronized storage API."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.camera_profile import OFFICIAL_RESOLUTION, RECORDING_FPS
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES
from core.common.lerobot_storage import DepthParquetWriter
CAMERAS = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
SCHEMA_VERSION = 't32_shared_five_camera_trajectory_v1'

def capture_due(step, frame_count, dt):
    """Nearest physics tick to the next shared video deadline; never duplicate t=0."""
    return step >= max(1, int(np.floor(frame_count / RECORDING_FPS / dt + 0.5)))

class T32Modalities:

    def __init__(self, episode):
        self.episode = episode
        self.depth_writer = None
        self.depth_cameras = set()
        self.camera_pose_stream = None
        self.frames = 0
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
        self.depth_writer = DepthParquetWriter(ep.args.output_dir / 'depth.parquet')
        self.camera_pose_stream = (ep.args.output_dir / 'camera_pose.jsonl').open('w')

    def record_depth(self, name, depth):
        if name not in CAMERAS or name in self.depth_cameras:
            raise RuntimeError(f'Unexpected or duplicate camera: {name}')
        self.depth_cameras.add(name)
        metadata = self.depth_writer.record(name, np.asarray(depth).copy())
        return dict(file='depth.parquet', frame=metadata['frame'], width=metadata['width'], height=metadata['height'], dtype=metadata['dtype'], scale_m=metadata['scale_m'], meaning='distance_to_image_plane')

    def record_frame(self, index, depth_metadata):
        from pxr import Usd, UsdGeom
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import TCP
        ep = self.episode
        if index != self.frames:
            raise RuntimeError('Video/Parquet frame mismatch')
        if self.depth_cameras != set(CAMERAS):
            raise RuntimeError('Each RGB frame must contain all five depth cameras')
        wrist_poses = {}
        frame_index = index
        for arm_index, arm in enumerate(ep.arms):
            (p, r) = arm.pose()
            wrist = np.eye(4)
            wrist[:3, :3] = r
            wrist[:3, 3] = p
            wrist_poses[arm_index] = wrist
        matrices = {name: np.array(UsdGeom.Xformable(ep.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T for (name, path) in self.paths.items()}
        for (name, (arm_index, relative)) in self.mounts.items():
            matrices[name] = wrist_poses[arm_index] @ relative
        timestamp = ep.step_count * ep.physics_dt
        self.camera_pose_stream.write(json.dumps(dict(frame_idx=frame_index, timestamp=timestamp, camera_to_world={name: matrix.reshape(-1).tolist() for name, matrix in matrices.items()})) + '\n')
        row = dict(frame_idx=frame_index, frame=frame_index, step=ep.step_count, timestamp=timestamp, time_s=timestamp, depth=depth_metadata)
        ep.video_index.write(json.dumps(row) + '\n')
        frame = ep.snapshot()
        robots = []
        for index, (side, arm) in enumerate(zip(('left', 'right'), ep.arms)):
            joints = arm.robot.get_joint_positions()
            position, rotation = arm.pose()
            pose_position = position + rotation @ TCP
            quaternion = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
            pose = np.r_[pose_position, quaternion]
            previous = ep.previous_ee_pose.get(side)
            translation = np.zeros(3) if previous is None else pose[:3] - previous[:3]
            rotation_delta = np.zeros(3) if previous is None else (
                Rotation.from_quat(np.roll(pose[3:], -1))
                * Rotation.from_quat(np.roll(previous[3:], -1)).inv()
            ).as_rotvec()
            ep.previous_ee_pose[side] = pose.copy()
            robots.append(dict(
                arm=side,
                joint_names=arm.names,
                positions=np.r_[joints[arm.arm], joints[arm.grip]].tolist(),
                velocities=arm.robot.get_joint_velocities().tolist(),
                joint_position_command=arm.commanded.tolist(),
                ee_pose_world_xyz_wxyz=pose.tolist(),
                ee_delta_world_xyz_rotvec=dict(translation_m=translation.tolist(), rotation_rad=rotation_delta.tolist()),
            ))
        frame['robots'] = robots
        frame.update(timestamp=timestamp, frame_idx=frame_index, step=ep.step_count)
        ep.stability_samples.append(frame)
        ep.trajectory.write(json.dumps(frame) + '\n')
        ep.frame_count = frame_index + 1
        self.frames = frame_index + 1
        self.depth_cameras.clear()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.depth_writer is not None:
            self.depth_writer.close()
            self.camera_pose_stream.close()
            metadata = dict(format=SCHEMA_VERSION, fps=RECORDING_FPS, frames=self.frames, cameras=self.camera_videos, camera_metadata=self.camera_videos)
            (self.episode.args.output_dir / 'modalities.json').write_text(json.dumps(metadata, indent=2) + '\n')
            self.episode.result['parquet_validation'] = dict(passed=True, frames=self.frames, depth_rows=self.frames * len(CAMERAS), metadata='modalities.json')
            self.episode.result['dataset_schema_version'] = SCHEMA_VERSION
            self.episode.trajectory.flush()
            from core.common.five_camera_dataset import export_trajectories
            self.episode.result['trajectory_export'] = export_trajectories(self.episode.args.output_dir)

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
    if metadata.get('format') != SCHEMA_VERSION or metadata.get('frames') != frames or metadata.get('fps') != RECORDING_FPS or set(metadata.get('cameras', {})) != set(CAMERAS):
        raise ValueError('Shared modality metadata does not describe all five cameras')
    from core.common.five_camera_dataset import validate_trajectory_parquets
    tables = validate_trajectory_parquets(directory, expected_rows=frames)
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
    pose_rows = [_public_loads(line) for line in (directory / 'camera_pose.jsonl').open()]
    if len(pose_rows) != frames or [row.get('frame_idx') for row in pose_rows] != list(range(frames)):
        raise ValueError('Missing camera pose frames')
    camera_metadata = metadata.get('camera_metadata', {})
    for index, row in enumerate(pose_rows):
        if abs(row.get('timestamp', -1) - times[index]) > 1e-09 or set(row.get('camera_to_world', {})) != set(CAMERAS):
            raise ValueError('Camera pose timeline mismatch')
        for name, value in row['camera_to_world'].items():
            matrix = np.asarray(value)
            if matrix.shape != (16,) or not np.isfinite(matrix).all():
                raise ValueError('Invalid camera-to-world matrix')
            mount = camera_metadata.get(name, {}).get('link6_to_camera')
            if mount is not None:
                side = 'left' if name == 'cam_left_wrist' else 'right'
                pose = np.array([tables['ee_pose'][f'{side}_{j}'][index].as_py() for j in range(7)])
                rotation = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
                from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import TCP
                wrist = np.eye(4)
                wrist[:3, :3] = rotation
                wrist[:3, 3] = pose[:3] - rotation @ TCP
                if not np.allclose(matrix.reshape(4, 4), wrist @ np.asarray(mount), atol=2e-05):
                    raise ValueError('Wrist camera pose does not follow measured native link6')
    return dict(video_frames_per_camera=frames, trajectory_rows=frames, depth_rows=frames * 5)
