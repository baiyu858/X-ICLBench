"""T01 physics-step state/control logs and aligned video frame indices."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import sys as _shared_sys
from pathlib import Path as _SharedPath
_shared_sys.path.insert(0, str(_SharedPath(__file__).resolve().parents[3]))
import json
from pathlib import Path
import numpy as np
import hashlib
from smoke_scene import _jsonable, _runtime_rigid

class EpisodeWriter:

    def __init__(self, task, layout, output_dir, *, seed, sampling, video_fps=30):
        self.task = task
        self.output = Path(output_dir)
        self.step_count = 0
        self.phase = 'initial'
        self.command = None
        self.seed = seed
        self.physics_dt = float(getattr(task, 'dt', 1 / 240))
        self.video_fps = video_fps
        self.sampling = sampling
        self.metadata = {}
        self.layout_path = self.output / 'layout.json'
        layout = _jsonable(layout)
        self.layout = layout
        layout_bytes = json.dumps(layout, sort_keys=True, separators=(',', ':')).encode()
        self.layout_sha256 = hashlib.sha256(layout_bytes).hexdigest()
        self.layout_path.write_text(json.dumps(layout, indent=2) + '\n')
        self.stream = (self.output / 'trajectory.jsonl').open('w')
        self.frames = (self.output / 'video_frames.jsonl').open('w')
        from core.common.lerobot_storage import DepthParquetWriter
        self.depth_writer = DepthParquetWriter(self.output / 'depth.parquet')
        self.depth_frame_counts = {}
        self.objects = {i['label']: _runtime_rigid(task.scene_manager, i) for instances in layout['Rigid'].values() for i in instances}
        self.robots = []
        self.previous_ee_pose = {}
        manager = task.robot_manager
        for arm in ('left', 'right'):
            robot = manager.get_robot_by_arm_name(arm + '_arm')
            key = manager.robot_key[manager.robot_list.index(robot)]
            self.robots.append((arm, robot, key))
        self.original_step = task.step
        self.original_sim_step = task.sim_step

        def step(*args, **kwargs):
            self.command = _jsonable(kwargs.get('meta_control_list', args[0] if args else kwargs))
            return self.original_step(*args, **kwargs)

        def sim_step(*args, **kwargs):
            result = self.original_sim_step(*args, **kwargs)
            self.step_count += 1
            self.sample()
            return result
        task.step = step
        task.sim_step = sim_step
        self.sample()

    def sample(self):
        guard = getattr(self.task, '_t1_hard_guard', None)
        if guard is not None:
            guard.check()
        robots = []
        for (arm, robot, key) in self.robots:
            ee_world = self.task.robot_manager.get_real_endpose(robot, env_idx_list=[0], is_relative=False)[0]
            pose = np.asarray(_jsonable(ee_world), dtype=np.float64).reshape(-1)
            if pose.size != 7:
                raise RuntimeError(f'{arm}: expected world EE pose [xyz,wxyz], got {pose.shape}')
            previous = self.previous_ee_pose.get(arm)
            if previous is None:
                delta_xyz = np.zeros(3, dtype=np.float64)
                delta_rotvec = np.zeros(3, dtype=np.float64)
            else:
                delta_xyz = pose[:3] - previous[:3]
                current_q = pose[3:] / np.linalg.norm(pose[3:])
                previous_q = previous[3:] / np.linalg.norm(previous[3:])
                (w1, x1, y1, z1) = current_q
                (w2, x2, y2, z2) = previous_q
                delta_q = np.asarray([w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2, -w1 * x2 + x1 * w2 - y1 * z2 + z1 * y2, -w1 * y2 + x1 * z2 + y1 * w2 - z1 * x2, -w1 * z2 - x1 * y2 + y1 * x2 + z1 * w2])
                if delta_q[0] < 0:
                    delta_q = -delta_q
                sin_half = float(np.linalg.norm(delta_q[1:]))
                if sin_half < 1e-12:
                    delta_rotvec = 2.0 * delta_q[1:]
                else:
                    angle = 2.0 * np.arctan2(sin_half, np.clip(delta_q[0], -1.0, 1.0))
                    delta_rotvec = delta_q[1:] * (angle / sin_half)
            self.previous_ee_pose[arm] = pose.copy()
            robots.append({'arm': arm, 'joint_names': list(key.joint_names), 'positions': _jsonable(key.data.joint_pos[0]), 'velocities': _jsonable(key.data.joint_vel[0]), 'ee_pose_world_xyz_wxyz': _jsonable(ee_world), 'ee_delta_world_xyz_rotvec': {'translation_m': _jsonable(delta_xyz), 'rotation_rad': _jsonable(delta_rotvec), 'reference': 'previous trajectory sample; first sample is zero'}, 'phase': self.phase})
        objects = {}
        for (label, obj) in self.objects.items():
            (position, quaternion) = obj.get_world_pose()
            objects[label] = {'position': _jsonable(position), 'quaternion_wxyz': _jsonable(quaternion), 'linear_velocity': _jsonable(obj.get_linear_velocity()), 'angular_velocity': _jsonable(obj.get_angular_velocity())}
        self.stream.write(json.dumps({'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'robots': robots, 'objects': objects, 'meta_control_list': self.command}) + '\n')

    def record_frame(self, index, depth_metadata=None):
        guard = getattr(self.task, '_t1_hard_guard', None)
        if guard is not None:
            guard.check(check_view=True)
        record = {'frame': index, 'step': self.step_count, 'time_s': self.step_count * self.physics_dt}
        if depth_metadata is not None:
            record['depth'] = depth_metadata
        self.frames.write(json.dumps(record) + '\n')

    def record_depth(self, camera_name, depth):
        """Append metric camera-plane depth as little-endian uint16 millimetres."""
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2 or not np.isfinite(depth).any():
            raise RuntimeError(f'{camera_name}: invalid depth image shape/data {depth.shape}')
        meta = self.depth_writer.record(camera_name, depth)
        self.depth_frame_counts[camera_name] = self.depth_writer.counts[camera_name]
        return {'file': 'depth.parquet', 'frame': meta['frame'], 'width': int(depth.shape[1]), 'height': int(depth.shape[0]), 'dtype': 'uint16_le', 'unit': 'millimetre', 'scale_m': 0.001, 'meaning': 'distance_to_image_plane'}

    def result(self, *, success, stage, error=None):
        value = {'task': self.sampling.get('task', 'pick_red_cube_place_in_green_plate'), 'success': success, 'physical_pick_place_verified': success, 'seed': self.seed, 'stage': stage, 'physics_dt_s': self.physics_dt, 'state_hz': 1 / self.physics_dt, 'video_fps': self.video_fps, 'steps': self.step_count, 'layout_sampling': self.sampling, 'error': error, 'control_representation': 'RoboDojo meta_control_list actually passed to TaskEnv.step', 'dataset_files': ['video.mp4', 'trajectory.jsonl', 'video_frames.jsonl', 'result.json']}
        value['layout_file'] = self.layout_path.name
        value['layout_sha256'] = self.layout_sha256
        value['replay'] = {'command': 'run_p00_oracle.py ... --layout-file layout.json', 'layout_file': self.layout_path.name}
        value['camera_profile'] = {'head_position_world_xyz_m': [0.0, -0.34, 1.515], 'head_orientation_euler_xyz_deg': [25.0, 0.0, 0.0], 'head_quaternion_wxyz': [0.9762960071, 0.2164396139, 0.0, 0.0], 'resolution': [640, 480], 'rgb_fps': self.video_fps, 'depth': 'distance_to_image_plane, uint16 little-endian millimetres, scale_m=0.001'}
        appearance = self.output / 'randomization.json'
        if hasattr(self, 'camera_videos'):
            value['camera_videos'] = self.camera_videos
            value['dataset_files'] = list(dict.fromkeys(value['dataset_files'] + [Path(item['file']).name for item in self.camera_videos.values()]))
        if self.depth_frame_counts:
            value['camera_depth'] = {name: {'file': 'depth.parquet', 'frames': count, 'dtype': 'uint16_le', 'unit': 'millimetre', 'scale_m': 0.001, 'meaning': 'distance_to_image_plane'} for (name, count) in self.depth_frame_counts.items()}
            value['dataset_files'] = list(dict.fromkeys(value['dataset_files'] + ['depth.parquet']))
        value['end_effector_pose_schema'] = {'field': 'trajectory.jsonl:robots[].ee_pose_world_xyz_wxyz', 'frame': 'Isaac Sim world', 'position_unit': 'meter', 'quaternion_order': 'wxyz'}
        value['end_effector_delta_schema'] = {'field': 'trajectory.jsonl:robots[].ee_delta_world_xyz_rotvec', 'translation_frame': 'Isaac Sim world; current minus previous sampled position', 'rotation': 'world-frame shortest-arc relative quaternion as rotation vector', 'position_unit': 'meter', 'rotation_unit': 'radian', 'first_sample': 'zero'}
        if appearance.is_file():
            value['randomization'] = _public_loads(appearance.read_text())
        value.update(self.metadata)
        if self.metadata.get('dataset_split') == 'hard':
            value['dataset_files'] = list(dict.fromkeys(value['dataset_files'] + ['joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet', 'hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json', 'hard_layout_quality.json', 'hard_head_rgb.png', 'hard_head_masks.npz']))
        temporary = self.output / 'result.json.tmp'
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        temporary.replace(self.output / 'result.json')
        return value

    def _write_parquet_modalities(self):
        """Materialize the buildtower-compatible narrow Parquet tables."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            if getattr(self.task, '_t1_hard_guard', None) is not None:
                raise RuntimeError('Hard collection requires pyarrow; missing trajectories cannot be accepted')
            return
        if self.stream.closed:
            return
        self.stream.flush()
        self.frames.flush()
        rows = [_public_loads(line) for line in self.stream_path.read_text().splitlines()] if hasattr(self, 'stream_path') else []
        if not rows:
            try:
                rows = [_public_loads(line) for line in (self.output / 'trajectory.jsonl').read_text().splitlines()]
            except Exception:
                return

        def table(kind):
            out = {'frame_idx': list(range(len(rows))), 'timestamp': [float(r.get('time_s', 0.0)) for r in rows]}
            for arm in ('left', 'right'):
                vals = []
                for r in rows:
                    robot = next((x for x in r.get('robots', []) if x.get('arm') == arm), {})
                    if kind == 'joint':
                        v = robot.get('positions', [])
                    elif kind == 'pose':
                        v = robot.get('ee_pose_world_xyz_wxyz', [])
                    else:
                        d = robot.get('ee_delta_world_xyz_rotvec', {})
                        v = list(d.get('translation_m', [])) + list(d.get('rotation_rad', []))
                    vals.append(v)
                width = max((len(v) for v in vals), default=0)
                for j in range(width):
                    out[f'{arm}_{j}'] = [float(v[j]) if j < len(v) else 0.0 for v in vals]
            return pa.table(out)
        pq.write_table(table('joint'), self.output / 'joint.parquet', compression='zstd')
        pq.write_table(table('pose'), self.output / 'ee_pose.parquet', compression='zstd')
        pq.write_table(table('delta'), self.output / 'ee_delta.parquet', compression='zstd')

    def close(self):
        if getattr(self, '_closed', False):
            return
        self._closed = True
        self.task.step = self.original_step
        self.task.sim_step = self.original_sim_step
        self.stream.flush()
        self.frames.flush()
        self.depth_writer.close()
        self._write_parquet_modalities()
        self.stream.close()
        self.frames.close()
