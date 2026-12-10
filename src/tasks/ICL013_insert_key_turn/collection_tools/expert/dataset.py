"""T13 adapter to shared five-camera RGB and synchronized Parquet storage."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES, validate_camera_videos
from core.common.synchronized_parquet import SynchronizedParquet
from core.common.native_x5 import numpy_value
from .timing import validate_capture_clock, validate_physics_trajectory
from .trajectory import SCHEMA_VERSION, validate_trajectories
CAMERAS = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
TABLES = ('joint', 'ee_pose', 'ee_delta', 'depth', 'action', 'camera_pose')

class EpisodeModalities:
    """Recorder callback: commit all modalities at the same sampled physics step."""

    def __init__(self, episode):
        self.episode = episode
        self.depths = {}
        self.writer = None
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
        self.writer = SynchronizedParquet(episode.args.output_dir, {name: item['resolution'] for (name, item) in self.camera_metadata.items()}, {side: [arm.names[i] for i in arm.arm + arm.grip] for (side, arm) in zip(('left', 'right'), episode.arms)}, fps=30, tcp_offset_m=list(episode.arms[0].TCP))
        self.writer.metadata['ee_point'] = 'link6 world position + link6 world rotation @ local TCP XYZ offset'

    def record_depth(self, camera_name, depth):
        if camera_name not in CAMERAS or camera_name in self.depths:
            raise ValueError(f'Unexpected or duplicate depth camera: {camera_name}')
        value = numpy_value(depth).copy()
        self.depths[camera_name] = value
        return dict(file='depth.parquet', frame=self.writer.frames, width=self.writer.cameras[camera_name][0], height=self.writer.cameras[camera_name][1], dtype='uint16_le', scale_m=0.001)

    def record_frame(self, index, depth_metadata=None):
        if index != self.writer.frames:
            raise ValueError('Video and Parquet frame indices differ')
        e = self.episode
        from scipy.spatial.transform import Rotation
        from pxr import Usd, UsdGeom
        robots = {}
        for (side, arm) in zip(('left', 'right'), e.arms):
            q = arm.robot.get_joint_positions()
            (p, r) = arm.pose()
            p = np.asarray(p) + r @ np.asarray(arm.TCP)
            quat = Rotation.from_matrix(r).as_quat()
            robots[side] = dict(joint=q[arm.arm], fingers=q[arm.grip], ee_pose=np.r_[p, quat[3], quat[:3]], target=arm.commanded[arm.arm + arm.grip])
        matrices = {name: np.array(UsdGeom.Xformable(e.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T for (name, path) in self.paths.items()}
        timestamp = e.step_count * e.physics_dt
        self.writer.append(timestamp, robots, self.depths, matrices)
        e.video_index.write(json.dumps(dict(frame=index, frame_idx=index, step=e.step_count, time_s=timestamp, depth=depth_metadata)) + '\n')
        e.frame_count = self.writer.frames
        self.depths.clear()

    def close(self):
        if self.writer is None:
            return
        report = self.writer.close(self.episode.frame_count, self.camera_metadata)
        e = self.episode
        from .trajectory import finalize_trajectories
        e.stream.flush()
        (tracks, metadata) = finalize_trajectories(e.args.output_dir, e.physics_dt)
        report['parquet_rows'] = metadata['parquet_rows']
        e.result['trajectory_export'] = tracks
        e.result['parquet_validation'] = report
        e.result['camera_depth'] = {name: dict(file='depth.parquet', frames=self.writer.frames, dtype='uint16_le', scale_m=0.001) for name in CAMERAS}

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
    if metadata.get('frames') != frames or metadata.get('fps') != 30 or set(metadata.get('cameras', {})) != set(CAMERAS) or (metadata.get('format') != 'project_shared_lerobot_modalities'):
        raise ValueError('Invalid shared modalities metadata')
    for cam in CAMERAS:
        if tuple(metadata['cameras'][cam].get('resolution', [])) != tuple(OFFICIAL_RESOLUTION):
            raise ValueError(f'{cam}: Parquet resolution differs from shared profile')
    if metadata.get('trajectory_schema_version') != SCHEMA_VERSION or metadata.get('ee_point') != 'native link6 world origin' or np.asarray(metadata.get('tcp_offset_m', [])).shape != (3,) or (not np.allclose(metadata['tcp_offset_m'], [0.0, 0.0, 0.0])) or (metadata.get('trajectory_sampling') != 'every physics tick') or (not np.isclose(metadata.get('trajectory_hz', 0), 1 / result['physics_dt_s'])):
        raise ValueError('Missing shared physics-rate link6 trajectory metadata')
    counts = validate_trajectories(directory, result['physics_dt_s'], clock_audit['trajectory_rows'])
    for name in ('action',):
        table = pq.read_table(directory / f'{name}.parquet')
        counts[name] = table.num_rows
        if table.num_rows != frames or table['frame_idx'].to_pylist() != list(range(frames)):
            raise ValueError(f'{name}: row count or frame mismatch')
        if not np.allclose(table['timestamp'].to_numpy(), times, atol=1e-08):
            raise ValueError(f'{name}: timestamp mismatch')
        expected = {'frame_idx', 'timestamp'}
        kinds = [('joint_target', 8)]
        expected.update((f'{side}_{kind}_{i}' for side in ('left', 'right') for (kind, n) in kinds for i in range(n)))
        if set(table.column_names) != expected or any((table[col].null_count or not np.isfinite(table[col].to_numpy()).all() for col in expected)):
            raise ValueError(f'{name}: bad schema, null or nonfinite value')
    for name in ('depth', 'camera_pose'):
        file = pq.ParquetFile(directory / f'{name}.parquet')
        counts[name] = file.metadata.num_rows
        if counts[name] != 5 * frames:
            raise ValueError(f'{name}: expected five rows per frame')
        seen = {cam: 0 for cam in CAMERAS}
        for batch in file.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                cam = row['cam_name']
                index = row['frame_idx']
                if cam not in seen or index != seen[cam]:
                    raise ValueError(f'{name}: duplicate/missing camera frame')
                seen[cam] += 1
                if name == 'depth':
                    (w, h) = metadata['cameras'][cam]['resolution']
                    raw = row['depth_data']
                    if row['depth_dtype'] != 'uint16_le' or row['depth_scale_m'] != 0.001 or row['aligned_depth_to_color'] is not True or (row['depth_width'] != w) or (row['depth_height'] != h) or (len(raw) != 2 * w * h) or (row['depth_nbytes'] != len(raw)) or (not np.frombuffer(raw, dtype='<u2').any()):
                        raise ValueError(f'{cam}: invalid depth payload')
                else:
                    matrix = np.asarray(row['camera_to_world']).reshape(4, 4)
                    if not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-05) or (not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=0.0001)) or (not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=0.0001)) or (abs(row['timestamp'] - times[index]) > 1e-08):
                        raise ValueError(f'{cam}: invalid camera pose/timestamp')
        if any((count != frames for count in seen.values())):
            raise ValueError(f'{name}: incomplete camera frames')
    if metadata.get('parquet_rows') != counts:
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
