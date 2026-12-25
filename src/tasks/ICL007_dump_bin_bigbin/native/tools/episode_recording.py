"""Adapt the native ICL007 scene to the shared dataset writer."""
from contextlib import contextmanager
import json
import os
from unittest.mock import patch

import numpy as np

from shared_runtime.curobo_planning import quaternion
from shared_runtime.native_recording import NativeRecording
from shared_runtime.native_x5 import numpy_value


class EpisodeRecording(NativeRecording):
    def __init__(self, episode, pose, *, validate_clutter=True, motion_only=False,
                 commands_only=False):
        self.args = episode.args
        self.arms = episode.arms
        self.native_env = episode.native_env
        self.native_objects = episode.native_objects
        self.physics_dt = episode.physics_dt
        self.result = episode.result
        self.result["physics_dt_s"] = self.physics_dt
        self.step_count = self.frame_count = 0
        self.pose = pose
        self.motion_only = motion_only
        self.commands_only = commands_only
        self.check_initial_clutter = validate_clutter and os.environ.get('ICL007_BATCH_TAG') in (
            'fast30_surround', 'fast30_compact')
        self.stream = self.video_index = self.depth_writer = self.recorder = None

    @contextmanager
    def session(self):
        if self.motion_only:
            self.previous_ee_pose = {}
            with (self.args.output_dir / 'trajectory.jsonl').open('w') as stream:
                self.stream = stream
                self.sample()
                # The shared RGB-D warmup advances one native physics step
                # before its real capture. Match that initial state in drafts.
                self.native_env.sim_step(render=False)
                yield
            self.result['draft_physics_samples'] = self.step_count + 1
            self.result['draft_capture_warmup_physics_steps'] = 1
            return

        import imageio.v2 as imageio
        from mp4_writer import MP4Reader, MP4Writer

        # The shared imageio/ffmpeg reader intermittently fails to probe newly
        # closed episode MP4s under concurrent capture. Use the task-local
        # PyAV writer and reader already used by the ICL025 pour collector.
        with patch.object(imageio, 'get_writer', MP4Writer), \
                patch.object(imageio, 'get_reader', MP4Reader):
            try:
                self.open_recording()
                self.setup_video()
                yield
            except BaseException:
                try:
                    self.close_recording()
                except Exception as exc:
                    print(f'Failed to finalize partial recording: {exc}', flush=True)
                raise
            self.close_recording()
            if self.check_initial_clutter:
                from clutter_surround import recorded_coverage

                directory = self.args.output_dir
                plan = json.loads((directory / 'hard_scene.json').read_text())
                self.result['clutter_head_frame'] = recorded_coverage(directory, plan)

    def record_depth(self, camera_name, depth):
        if (self.check_initial_clutter and camera_name == 'cam_head'
                and self.depth_writer.counts.get(camera_name, 0) == 0):
            from clutter_surround import first_frame_coverage
            from shared_runtime.lerobot_storage import DEPTH_SCALE_M, encode_depth_uint16_mm

            plan = json.loads((self.args.output_dir / 'hard_scene.json').read_text())
            encoded = encode_depth_uint16_mm(depth)
            self.result['clutter_head_frame'] = first_frame_coverage(encoded * DEPTH_SCALE_M, plan)
        return super().record_depth(camera_name, depth)

    def sample(self):
        if not self.commands_only:
            return super().sample()
        # A Clean draft needs exact motor commands for independent full
        # recapture. The Hard draft also needs measured poses for clutter.
        commands = [{
            'arm': 'left' if arm.index == 0 else 'right',
            'joint_names': arm.names,
            'joint_position_command': arm.commanded.tolist(),
            'phase': arm.phase,
            'held_object': arm.target,
        } for arm in self.arms]
        self.stream.write(json.dumps({'step': self.step_count,
                                      'time_s': self.step_count * self.physics_dt,
                                      'robots': commands}) + '\n')

    def state(self, label):
        obj = self.native_objects[label]
        position, rotation = self.pose(label)
        return {
            "position_m": position.tolist(),
            "quaternion_wxyz": np.asarray(quaternion(rotation)).tolist(),
            "linear_velocity_m_s": numpy_value(obj.get_linear_velocity()).reshape(3).tolist(),
            "angular_velocity_rad_s": numpy_value(obj.get_angular_velocity()).reshape(3).tolist(),
        }
