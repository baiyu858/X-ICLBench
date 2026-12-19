"""T20 adapter for the public shared synchronized Parquet schema."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
from core.common.camera_profile import OFFICIAL_RESOLUTION
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES, validate_camera_videos
from core.common.lerobot_storage import DepthParquetWriter
CAMERAS = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
TCP = np.asarray([0.151, 0.0, -0.000244])
SCHEMA_VERSION = 't20_shared_five_camera_trajectory_v1'

class Modalities:

    def __init__(self, episode):
        self.episode = episode
        self.depth_writer = None
        self.depth_cameras = set()
        self.camera_pose_stream = None
        self.paths = {}
        self.frames = 0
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
        self.depth_writer = DepthParquetWriter(e.args.output_dir / 'depth.parquet')
        self.camera_pose_stream = (e.args.output_dir / 'camera_pose.jsonl').open('w')

    def record_depth(self, name, depth):
        if name not in CAMERAS or name in self.depth_cameras:
            raise ValueError(f'Duplicate or unknown depth camera: {name}')
        self.depth_cameras.add(name)
        metadata = self.depth_writer.record(name, np.asarray(depth).copy())
        return dict(file='depth.parquet', frame=metadata['frame'], width=metadata['width'], height=metadata['height'], dtype=metadata['dtype'], scale_m=metadata['scale_m'])

    def record_frame(self, index, depth_metadata):
        from pxr import Usd, UsdGeom
        e = self.episode
        if index != self.frames:
            raise ValueError('Video and Parquet indices differ')
        if self.depth_cameras != set(CAMERAS):
            raise ValueError('Each RGB frame must contain all five depth cameras')
        matrices = {name: np.asarray(UsdGeom.Xformable(e.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float).T for (name, path) in self.paths.items()}
        timestamp = e.step_count * e.physics_dt
        self.camera_pose_stream.write(json.dumps(dict(frame_idx=index, timestamp=timestamp, camera_to_world={name: matrix.reshape(-1).tolist() for name, matrix in matrices.items()})) + '\n')
        e.video_index.write(json.dumps(dict(frame=index, frame_idx=index, step=e.step_count, time_s=timestamp, timestamp=timestamp, depth=depth_metadata)) + '\n')
        e.frame_count = index + 1
        self.frames = index + 1
        self.depth_cameras.clear()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.depth_writer is not None:
            self.depth_writer.close()
            self.camera_pose_stream.close()
            metadata = dict(format=SCHEMA_VERSION, fps=30, frames=self.frames, cameras=self.camera_videos)
            (self.episode.args.output_dir / 'modalities.json').write_text(json.dumps(metadata, indent=2) + '\n')
            self.episode.result['parquet_validation'] = dict(passed=True, frames=self.frames, depth_rows=self.frames * 5, metadata='modalities.json')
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
    from core.common.five_camera_dataset import validate_trajectory_parquets
    validate_trajectory_parquets(
        directory,
        expected_rows=result['steps_completed'] + 1,
        expected_dt=result['physics_dt_s'],
    )
    metadata = _public_loads((directory / 'modalities.json').read_text())
    if metadata.get('format') != SCHEMA_VERSION or metadata.get('frames') != frames or metadata.get('fps') != 30 or set(metadata.get('cameras', {})) != set(CAMERAS):
        raise ValueError('Invalid camera capture metadata')
    seen = {name: [] for name in CAMERAS}
    depth = pq.ParquetFile(directory / 'depth.parquet')
    for batch in depth.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            if row['cam_name'] not in CAMERAS or (row['depth_width'], row['depth_height']) != OFFICIAL_RESOLUTION or row['depth_dtype'] != 'uint16_le' or (row['depth_scale_m'] != 0.001) or (not row['aligned_depth_to_color']) or (row['depth_nbytes'] != 640 * 480 * 2) or (len(row['depth_data']) != 640 * 480 * 2) or (not np.frombuffer(row['depth_data'], dtype='<u2').any()):
                raise ValueError('Invalid depth payload or alignment')
            seen[row['cam_name']].append(row['frame_idx'])
    if any((indices != list(range(frames)) for indices in seen.values())):
        raise ValueError('Missing/duplicate depth frames')
    pose_rows = [_public_loads(line) for line in (directory / 'camera_pose.jsonl').open()]
    if len(pose_rows) != frames or [row.get('frame_idx') for row in pose_rows] != list(range(frames)):
        raise ValueError('Invalid camera pose frame sequence')
    for index, row in enumerate(pose_rows):
        poses = row.get('camera_to_world', {})
        if set(poses) != set(CAMERAS) or abs(row.get('timestamp', -1) - times[index]) > 1e-09:
            raise ValueError('Invalid camera pose timeline')
        for pose in poses.values():
            matrix = np.asarray(pose)
            if matrix.shape != (16,) or not np.isfinite(matrix).all():
                raise ValueError('Invalid camera-to-world matrix')
    return dict(passed=True, cameras=5, video_frames=frames, trajectory_rows=frames, depth_rows=depth.metadata.num_rows, video_validation=videos)
