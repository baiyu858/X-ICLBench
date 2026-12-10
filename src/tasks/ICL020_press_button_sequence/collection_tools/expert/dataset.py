"""T20 adapter for the public shared synchronized Parquet schema."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.camera_profile import OFFICIAL_RESOLUTION
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES, validate_camera_videos
from core.common.synchronized_parquet import SynchronizedParquet
CAMERAS = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
TCP = np.asarray([0.151, 0.0, -0.000244])
SCHEMA_VERSION = 't20_shared_synchronized_v2'

class Modalities:

    def __init__(self, episode):
        self.episode = episode
        self.depths = {}
        self.paths = {}
        self.writer = None
        self.closed = False

    def configure(self):
        from pxr import UsdGeom
        e = self.episode
        manager = e.native_env.camera_manager
        for name in CAMERAS:
            if name in CAMERA_FILES:
                camera = manager.cameras[0][list(manager.camera_names[0]).index(name)]
                path = camera.prim_path
                resolution = tuple(map(int, camera.get_resolution()))
            else:
                (path, resolution) = ('/World/' + name, OFFICIAL_RESOLUTION)
            sensor = UsdGeom.Camera(e.stage.GetPrimAtPath(path))
            if not sensor or resolution != OFFICIAL_RESOLUTION:
                raise ValueError(f'Invalid shared camera {name}: {resolution}')
            self.paths[name] = path
            (w, h) = resolution
            f = float(sensor.GetFocalLengthAttr().Get())
            (ha, va) = (float(sensor.GetHorizontalApertureAttr().Get()), float(sensor.GetVerticalApertureAttr().Get()))
            self.camera_videos[name].update(prim_path=path, resolution=list(resolution), intrinsic_matrix=[[w * f / ha, 0, w / 2], [0, h * f / va, h / 2], [0, 0, 1]])
        self.writer = SynchronizedParquet(e.args.output_dir, {name: OFFICIAL_RESOLUTION for name in CAMERAS}, {side: [arm.names[i] for i in arm.arm + arm.grip] for (side, arm) in zip(('left', 'right'), e.arms)}, fps=30, tcp_offset_m=TCP.tolist(), chunk_frames=4)
        self.writer.metadata['ee_point'] = 'native link6 world pose + rotation @ exact local TCP XYZ'

    def record_depth(self, name, depth):
        if name not in CAMERAS or name in self.depths:
            raise ValueError(f'Duplicate or unknown depth camera: {name}')
        self.depths[name] = np.asarray(depth).copy()
        return dict(file='depth.parquet', frame=self.writer.frames, width=640, height=480, dtype='uint16_le', scale_m=0.001)

    def record_frame(self, index, depth_metadata):
        from pxr import Usd, UsdGeom
        e = self.episode
        if index != self.writer.frames:
            raise ValueError('Video and Parquet indices differ')
        robots = {}
        for (side, arm) in zip(('left', 'right'), e.arms):
            q = arm.robot.get_joint_positions()
            (p, r) = arm.pose()
            robots[side] = dict(joint=q[arm.arm], fingers=q[arm.grip], ee_pose=np.r_[p + r @ TCP, np.roll(Rotation.from_matrix(r).as_quat(), 1)], target=arm.commanded[arm.arm + arm.grip])
        matrices = {name: np.asarray(UsdGeom.Xformable(e.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float).T for (name, path) in self.paths.items()}
        timestamp = e.step_count * e.physics_dt
        self.writer.append(timestamp, robots, self.depths, matrices)
        self.depths.clear()
        e.video_index.write(json.dumps(dict(frame=index, frame_idx=index, step=e.step_count, time_s=timestamp, timestamp=timestamp, depth=depth_metadata)) + '\n')
        e.frame_count = self.writer.frames

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.writer is not None:
            self.episode.result['parquet_validation'] = self.writer.close(self.writer.frames, self.camera_videos)
            self.episode.result['dataset_schema_version'] = SCHEMA_VERSION

def validate_dataset(directory, result):
    import pyarrow.parquet as pq
    directory = Path(directory)
    frames = result['video_frames']
    if result.get('dataset_schema_version') != SCHEMA_VERSION or frames < 2:
        raise ValueError('Missing shared schema or nonempty frame count')
    videos = validate_camera_videos(directory, result, frames, include_third_person=True)
    timeline = [_public_loads(x) for x in (directory / 'video_frames.jsonl').open()]
    times = np.asarray([x['time_s'] for x in timeline])
    if len(timeline) != frames or [x['frame_idx'] for x in timeline] != list(range(frames)) or np.any(np.diff(times) <= 0) or (times[0] != 0) or (not np.allclose(times, np.asarray([x['step'] for x in timeline]) * result['physics_dt_s'])) or (np.max(np.abs(times - np.arange(frames) / 30)) > result['physics_dt_s'] + 1e-08):
        raise ValueError('Invalid shared simulation/video timeline')
    tables = {}
    for name in ('joint', 'ee_pose', 'ee_delta', 'action'):
        table = pq.read_table(directory / f'{name}.parquet')
        if table.num_rows != frames or table['frame_idx'].to_pylist() != list(range(frames)) or (not np.allclose(table['timestamp'].to_numpy(), times, atol=1e-09)) or any((c.null_count or not np.isfinite(c.to_numpy()).all() for c in table.columns)):
            raise ValueError(f'Invalid {name} frame count or values')
        tables[name] = table
    for side in ('left', 'right'):
        poses = np.column_stack([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{i}'].to_numpy() for i in range(7)])
        delta = np.column_stack([tables['ee_delta'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy() for i in range(3)])
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=0.001) or not np.allclose(delta, np.vstack([np.zeros((1, 3)), np.diff(poses[:, :3], axis=0)]), atol=2e-06):
            raise ValueError('Measured EE pose/delta mismatch')
        for (prefix, width) in ((f'{side}_arm_joint_states_', 6), (f'{side}_ee_joint_states_', 2)):
            if any((prefix + str(i) not in tables['joint'].column_names for i in range(width))):
                raise ValueError('Incomplete measured joint schema')
    seen = {name: [] for name in CAMERAS}
    depth = pq.ParquetFile(directory / 'depth.parquet')
    for batch in depth.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            if row['cam_name'] not in CAMERAS or (row['depth_width'], row['depth_height']) != OFFICIAL_RESOLUTION or row['depth_dtype'] != 'uint16_le' or (row['depth_scale_m'] != 0.001) or (not row['aligned_depth_to_color']) or (row['depth_nbytes'] != 640 * 480 * 2) or (len(row['depth_data']) != 640 * 480 * 2) or (not np.frombuffer(row['depth_data'], dtype='<u2').any()):
                raise ValueError('Invalid depth payload or alignment')
            seen[row['cam_name']].append(row['frame_idx'])
    if any((indices != list(range(frames)) for indices in seen.values())):
        raise ValueError('Missing/duplicate depth frames')
    poses = pq.read_table(directory / 'camera_pose.parquet').to_pylist()
    seen = {name: [] for name in CAMERAS}
    for row in poses:
        if row['cam_name'] not in CAMERAS or not 0 <= row['frame_idx'] < frames or abs(row['timestamp'] - times[row['frame_idx']]) > 1e-09 or (len(row['camera_to_world']) != 16) or (not np.isfinite(row['camera_to_world']).all()):
            raise ValueError('Invalid camera pose timeline')
        seen[row['cam_name']].append(row['frame_idx'])
    if any((indices != list(range(frames)) for indices in seen.values())):
        raise ValueError('Missing/duplicate camera poses')
    return dict(passed=True, cameras=5, video_frames=frames, trajectory_rows=frames, depth_rows=depth.metadata.num_rows, video_validation=videos)
