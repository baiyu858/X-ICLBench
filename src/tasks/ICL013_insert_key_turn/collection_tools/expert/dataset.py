"""T13 adapter to shared five-camera RGB and synchronized Parquet storage."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES, validate_camera_videos
from core.common.lerobot_storage import DepthParquetWriter
from core.common.native_x5 import numpy_value
from .timing import validate_capture_clock, validate_physics_trajectory
from .trajectory import SCHEMA_VERSION, validate_trajectories
CAMERAS = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
TABLES = ('joint', 'ee_pose', 'ee_delta', 'depth')

class EpisodeModalities:
    """Recorder callback: commit all modalities at the same sampled physics step."""

    def __init__(self, episode):
        self.episode = episode
        self.depth_writer = None
        self.camera_pose_stream = None
        self.depth_cameras = set()
        self.frames = 0
        self.paths = {}
        self.camera_metadata = {}

    def configure(self):
        episode = self.episode
        manager = episode.native_env.camera_manager
        from pxr import UsdGeom
        from core.common.camera_profile import THIRD_PERSON_CAMERAS, OFFICIAL_RESOLUTION
        for name in CAMERAS:
            if name in CAMERA_FILES:
                index = list(manager.camera_names[0]).index(name)
                camera = manager.cameras[0][index]
                path = camera.prim_path
                resolution = tuple(map(int, camera.get_resolution()))
            else:
                path = '/World/' + name
                resolution = tuple(THIRD_PERSON_CAMERAS[name]['resolution'])
            if resolution != tuple(OFFICIAL_RESOLUTION):
                raise RuntimeError(f'{name}: camera resolution differs from the shared profile: {resolution}')
            sensor = UsdGeom.Camera(episode.stage.GetPrimAtPath(path))
            if not sensor:
                raise RuntimeError(f'Missing actual USD camera: {name}: {path}')
            (width, height) = resolution
            focal = float(sensor.GetFocalLengthAttr().Get())
            (ha, va) = (float(sensor.GetHorizontalApertureAttr().Get()), float(sensor.GetVerticalApertureAttr().Get()))
            self.paths[name] = path
            self.camera_metadata[name] = dict(prim_path=path, resolution=list(resolution), intrinsic_matrix=[[width * focal / ha, 0, width / 2], [0, height * focal / va, height / 2], [0, 0, 1]], focal_length=focal, horizontal_aperture=ha, vertical_aperture=va)
            self.camera_videos[name].update(self.camera_metadata[name])
        self.depth_writer = DepthParquetWriter(episode.args.output_dir / 'depth.parquet')
        self.camera_pose_stream = (episode.args.output_dir / 'camera_pose.jsonl').open('w')

    def record_depth(self, camera_name, depth):
        if camera_name not in CAMERAS or camera_name in self.depth_cameras:
            raise ValueError(f'Unexpected or duplicate depth camera: {camera_name}')
        self.depth_cameras.add(camera_name)
        value = numpy_value(depth).copy()
        metadata = self.depth_writer.record(camera_name, value)
        return dict(file='depth.parquet', frame=metadata['frame'], width=metadata['width'], height=metadata['height'], dtype=metadata['dtype'], scale_m=metadata['scale_m'])

    def record_frame(self, index, depth_metadata=None):
        if index != self.frames:
            raise ValueError('Video and Parquet frame indices differ')
        if self.depth_cameras != set(CAMERAS):
            raise ValueError('Each video frame must have one depth image from every camera')
        e = self.episode
        from scipy.spatial.transform import Rotation
        from pxr import Usd, UsdGeom
        matrices = {name: np.array(UsdGeom.Xformable(e.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T for (name, path) in self.paths.items()}
        timestamp = e.step_count * e.physics_dt
        self.camera_pose_stream.write(json.dumps(dict(frame_idx=index, timestamp=timestamp, camera_to_world={name: matrix.reshape(-1).tolist() for name, matrix in matrices.items()})) + '\n')
        e.video_index.write(json.dumps(dict(frame=index, frame_idx=index, step=e.step_count, time_s=timestamp, depth=depth_metadata)) + '\n')
        e.frame_count = index + 1
        self.frames = index + 1
        self.depth_cameras.clear()

    def close(self):
        if self.depth_writer is None:
            return
        self.depth_writer.close()
        self.camera_pose_stream.close()
        e = self.episode
        report = dict(passed=True, frames=self.frames, parquet_rows={'depth': self.frames * len(CAMERAS)}, metadata='modalities.json')
        metadata = dict(format='project_shared_five_camera_capture', fps=30, frames=self.frames, cameras=self.camera_metadata, parquet_rows=report['parquet_rows'])
        (e.args.output_dir / 'modalities.json').write_text(json.dumps(metadata, indent=2) + '\n')
        from .trajectory import finalize_trajectories
        e.stream.flush()
        (tracks, metadata) = finalize_trajectories(e.args.output_dir, e.physics_dt)
        report['parquet_rows'] = metadata['parquet_rows']
        e.result['trajectory_export'] = tracks
        e.result['parquet_validation'] = report
        e.result['camera_depth'] = {name: dict(file='depth.parquet', frames=self.frames, dtype='uint16_le', scale_m=0.001) for name in CAMERAS}

def validate_dataset(directory, result, *, decode_videos=True):
    """Reject missing modalities, corrupt payloads, misaligned frames or timestamps."""
    import pyarrow.parquet as pq
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    from core.common.camera_profile import OFFICIAL_RESOLUTION
    directory = Path(directory)
    if result.get('execution_profile') == 'fast30':
        from core.common.fast30 import validate_budget
        validate_budget(result)
    frames = result.get('video_frames', 0)
    if not isinstance(frames, int) or frames <= 0 or result.get('dataset_schema_version') != SCHEMA_VERSION:
        raise ValueError('Missing current dataset schema or nonempty frame count')
    if set(result.get('camera_videos', {})) != set(CAMERAS):
        raise ValueError('Exactly five shared camera streams required')
    hard = result.get('dataset_split') == 'hard'
    hard_plan = result.get('hard_scene', {}) if hard else {}
    expected_color = np.asarray(hard_plan.get('table', {}).get('base_color_rgb', []), dtype=float) if hard else np.asarray(DEFAULT_SCENE_PROFILE.table_color(result['seed']))
    expected_policy = hard_plan.get('policy_version') if hard else DEFAULT_SCENE_PROFILE.metadata(result['seed'])['color_policy']
    visuals = result.get('visual_overrides', {})
    if hard and hard_plan.get('table', {}).get('kind') != 'solid':
        visual_color_ok = visuals.get('color_rgb') is None
    else:
        visual_color_ok = np.asarray(visuals.get('color_rgb', [])).shape == (3,) and np.allclose(visuals['color_rgb'], expected_color, atol=1e-06)
    if not visuals.get('table_path') or visuals.get('physics_modified') is not False or (not visual_color_ok):
        raise ValueError('Scene must use its recorded shared visual-only table color')
    for cam in CAMERAS:
        if tuple(result['camera_videos'][cam].get('resolution', [])) != tuple(OFFICIAL_RESOLUTION):
            raise ValueError(f'{cam}: resolution does not match shared camera profile')
    profile = result.get('scene_profile', {})
    profile_color_ok = profile.get('table_color_rgb') is None if hard and hard_plan.get('table', {}).get('kind') != 'solid' else np.allclose(profile.get('table_color_rgb', []), expected_color, atol=1e-06)
    if profile.get('interface_version') != 'official_scene_v1' or profile.get('color_policy') != expected_policy or (not profile_color_ok):
        raise ValueError('Missing shared official scene profile')
    table_audit = result.get('table_material_validation', {})
    if table_audit.get('passed') is not True or not table_audit.get('checked_prims') or table_audit.get('table_path') != visuals['table_path'] or (not np.allclose(table_audit.get('color_rgb', []), expected_color, atol=1e-06)):
        raise ValueError('Missing effective USD table material audit')
    if hard:
        if hard_plan.get('status') != 'applied' or hard_plan.get('applied_table', {}).get('table_path') != visuals['table_path'] or hard_plan.get('applied_table', {}).get('verified_geometry_count', 0) <= 0:
            raise ValueError('Hard table application did not pass its USD binding audit')
    if decode_videos:
        videos = validate_camera_videos(directory, result, frames, include_third_person=True)
        import imageio.v2 as imageio
        for (cam, filename) in CAMERAS.items():
            reader = imageio.get_reader(str(directory / filename))
            try:
                if tuple(reader.get_meta_data().get('size', ())) != tuple(OFFICIAL_RESOLUTION):
                    raise ValueError(f'{cam}: encoded video resolution differs from shared profile')
            finally:
                reader.close()
    else:
        videos = {}
        for (name, filename) in CAMERAS.items():
            item = result['camera_videos'][name]
            if item.get('file') != filename or item.get('frames') != frames or (not (directory / filename).is_file()) or ((directory / filename).stat().st_size == 0):
                raise ValueError(f'{name}: missing video or mismatched metadata')
            videos[name] = frames
    with (directory / 'video_frames.jsonl').open() as stream:
        timeline = [_public_loads(line) for line in stream]
    if len(timeline) != frames or [row['frame'] for row in timeline] != list(range(frames)):
        raise ValueError('Invalid video frame index')
    times = np.asarray([row['time_s'] for row in timeline], dtype=float)
    steps = np.asarray([row['step'] for row in timeline], dtype=int)
    validate_capture_clock(timeline, result)
    clock_audit = validate_physics_trajectory(directory / 'trajectory.jsonl', result, timeline)
    metadata = _public_loads((directory / 'modalities.json').read_text())
    if metadata.get('frames') != frames or metadata.get('fps') != 30 or set(metadata.get('cameras', {})) != set(CAMERAS) or (metadata.get('format') != 'project_shared_five_camera_capture'):
        raise ValueError('Invalid shared modalities metadata')
    for cam in CAMERAS:
        if tuple(metadata['cameras'][cam].get('resolution', [])) != tuple(OFFICIAL_RESOLUTION):
            raise ValueError(f'{cam}: Parquet resolution differs from shared profile')
    if metadata.get('trajectory_schema_version') != SCHEMA_VERSION or metadata.get('ee_point') != 'native link6 world origin' or np.asarray(metadata.get('tcp_offset_m', [])).shape != (3,) or (not np.allclose(metadata['tcp_offset_m'], [0.0, 0.0, 0.0])) or (metadata.get('trajectory_sampling') != 'every physics tick') or (not np.isclose(metadata.get('trajectory_hz', 0), 1 / result['physics_dt_s'])):
        raise ValueError('Missing shared physics-rate link6 trajectory metadata')
    counts = validate_trajectories(directory, result['physics_dt_s'], clock_audit['trajectory_rows'])
    depth_file = pq.ParquetFile(directory / 'depth.parquet')
    counts['depth'] = depth_file.metadata.num_rows
    if counts['depth'] != 5 * frames:
        raise ValueError('depth.parquet: expected five rows per frame')
    seen = {cam: 0 for cam in CAMERAS}
    for batch in depth_file.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            cam = row['cam_name']
            index = row['frame_idx']
            if cam not in seen or index != seen[cam]:
                raise ValueError('depth.parquet: duplicate or missing camera frame')
            seen[cam] += 1
            (w, h) = metadata['cameras'][cam]['resolution']
            raw = row['depth_data']
            if row['depth_dtype'] != 'uint16_le' or row['depth_scale_m'] != 0.001 or row['aligned_depth_to_color'] is not True or (row['depth_width'] != w) or (row['depth_height'] != h) or (len(raw) != 2 * w * h) or (row['depth_nbytes'] != len(raw)) or (not np.frombuffer(raw, dtype='<u2').any()):
                raise ValueError(f'{cam}: invalid depth payload')
    if any((count != frames for count in seen.values())):
        raise ValueError('depth.parquet: incomplete camera frames')
    pose_rows = [_public_loads(line) for line in (directory / 'camera_pose.jsonl').read_text().splitlines() if line.strip()]
    if len(pose_rows) != frames or [row.get('frame_idx') for row in pose_rows] != list(range(frames)):
        raise ValueError('camera_pose.jsonl: incomplete frame sequence')
    for index, row in enumerate(pose_rows):
        if set(row.get('camera_to_world', {})) != set(CAMERAS) or abs(row.get('timestamp', -1) - times[index]) > 1e-08:
            raise ValueError('camera_pose.jsonl: invalid camera set or timestamp')
        for value in row['camera_to_world'].values():
            matrix = np.asarray(value).reshape(4, 4)
            if not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-05) or (not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=0.0001)) or (not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=0.0001)):
                raise ValueError('camera_pose.jsonl: invalid camera transform')
    counts['camera_pose_jsonl'] = len(pose_rows)
    if metadata.get('parquet_rows') != {name: counts[name] for name in ('joint', 'ee_pose', 'ee_delta', 'depth')}:
        raise ValueError('Parquet counts differ from modalities metadata')
    return dict(passed=True, frames=frames, camera_validation=videos, parquet_rows=counts, table_color_rgb=expected_color.tolist(), schema_version=SCHEMA_VERSION, clock_validation=clock_audit)

def audit_table_material(stage, visuals, seed):
    """Read effective USD bindings; result metadata alone is not a color check."""
    from pxr import Usd, UsdGeom, UsdShade
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    path = visuals['table_path']
    root = stage.GetPrimAtPath(path)
    if not root.IsValid():
        raise RuntimeError('Official table prim is missing')
    expected = np.asarray(DEFAULT_SCENE_PROFILE.table_color(seed))
    checked = []
    for prim in Usd.PrimRange(root):
        if prim != root and (not prim.IsA(UsdGeom.Gprim)):
            continue
        if prim.IsA(UsdGeom.Gprim) and UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        (material, _) = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            raise RuntimeError(f'Table has no effective material at {prim.GetPath()}')
        source = material.GetSurfaceOutput().GetConnectedSource()
        if not source:
            raise RuntimeError('Shared table material has no surface shader')
        color = UsdShade.Shader(source[0].GetPrim()).GetInput('diffuseColor').Get()
        if color is None or not np.allclose(color, expected, atol=1e-06):
            raise RuntimeError(f'Table material differs from shared color at {prim.GetPath()}')
        checked.append(str(prim.GetPath()))
    return dict(passed=True, table_path=path, color_rgb=expected.tolist(), checked_prims=checked, source='effective USD material bindings; shared DEFAULT_SCENE_PROFILE')
