"""Five-camera RGB/depth, physics-rate dual-X5 state and three Parquet tracks.

Mixin for native episodes exposing arms, native_objects, state(), native_env,
args.output_dir, result, physics_dt, step_count and frame_count.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.curobo_planning import quaternion

class NativeRecording:

    def open_recording(self):
        from core.common.lerobot_storage import DepthParquetWriter
        self.previous_ee_pose = {}
        self.stream = (self.args.output_dir / 'trajectory.jsonl').open('w')
        self.depth_writer = DepthParquetWriter(self.args.output_dir / 'depth.parquet')
        self.sample()

    def sample(self):
        robots = []
        for arm in self.arms:
            (p, r) = arm.pose()
            pose = np.r_[p, quaternion(r)]
            previous = self.previous_ee_pose.get(arm.index)
            delta = np.zeros(6) if previous is None else np.r_[p - previous[:3], (Rotation.from_quat(np.roll(pose[3:], -1)) * Rotation.from_quat(np.roll(previous[3:], -1)).inv()).as_rotvec()]
            self.previous_ee_pose[arm.index] = pose.copy()
            robots.append({'arm': 'left' if arm.index == 0 else 'right', 'joint_names': arm.names, 'positions': arm.robot.get_joint_positions().tolist(), 'velocities': arm.robot.get_joint_velocities().tolist(), 'joint_position_command': arm.commanded.tolist(), 'ee_pose_world_xyz_wxyz': pose.tolist(), 'ee_delta_world_xyz_rotvec': delta.tolist(), 'phase': arm.phase, 'held_object': arm.target})
        self.stream.write(json.dumps({'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'robots': robots, 'objects': {label: self.state(label) for label in self.native_objects}}) + '\n')

    def record_depth(self, camera_name, depth):
        return self.depth_writer.record(camera_name, depth)

    def record_frame(self, index, depth_metadata=None):
        self.video_index.write(json.dumps({'frame': index, 'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'depth': depth_metadata or {}}) + '\n')

    def setup_video(self):
        from core.common.tiled_video_capture import RGBVideoRecorder
        self.video_index = (self.args.output_dir / 'video_frames.jsonl').open('w')
        self.recorder = RGBVideoRecorder(self.native_env, self.args.output_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True, episode_writer=self)
        self.recorder.warmup(render_frames=10)
        self.result['camera_videos'] = self.recorder.camera_videos
        self.next_capture = self.step_count * self.physics_dt
        if self.recorder.frame_count == 0:
            self.recorder.capture(force=True)
        self.frame_count = self.recorder.frame_count
        self.next_capture += 1 / 30

    def capture_after_step(self):
        self.sample()
        if self.recorder is not None and self.step_count * self.physics_dt + 1e-09 >= self.next_capture:
            self.recorder.capture(force=True)
            self.frame_count = self.recorder.frame_count
            self.next_capture += 1 / 30

    def close_recording(self, bounds=None):
        errors = []
        for name in ('stream', 'video_index', 'recorder', 'depth_writer'):
            item = getattr(self, name, None)
            if item is not None:
                try:
                    item.close()
                except Exception as exc:
                    errors.append(f'{name}: {exc}')
        if self.stream is not None:
            try:
                from core.common.five_camera_dataset import export_trajectories, validate_dataset
                self.result['trajectory_export'] = export_trajectories(self.args.output_dir)
                files = self.result.setdefault('dataset_files', [])
                files.extend(name for name in self.result['trajectory_export'] if name not in files)
                if (self.args.output_dir / 'depth.parquet').is_file() and 'depth.parquet' not in files:
                    files.append('depth.parquet')
                for camera in self.result.get('camera_videos', {}).values():
                    filename = camera.get('file')
                    if filename and filename not in files:
                        files.append(filename)
                if self.result.get('camera_videos') and 'video_frames.jsonl' not in files:
                    files.append('video_frames.jsonl')
                if bounds is not None:
                    from core.common.motion_quality import audit_trajectory
                    self.result['trajectory_quality'] = audit_trajectory(self.args.output_dir, self.physics_dt, bounds, **getattr(self, 'motion_limits', {}))
                if self.frame_count:
                    self.result['dataset_validation'] = validate_dataset(self.args.output_dir, self.result, self.frame_count, self.step_count)
            except Exception as exc:
                errors.append(f'dataset: {exc}')
        if errors:
            raise RuntimeError('; '.join(errors))
