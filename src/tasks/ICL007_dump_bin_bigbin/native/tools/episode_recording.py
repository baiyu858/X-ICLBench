"""Adapt the native ICL007 scene to the shared dataset writer."""
from contextlib import contextmanager

import numpy as np

from shared_runtime.curobo_planning import quaternion
from shared_runtime.native_recording import NativeRecording
from shared_runtime.native_x5 import numpy_value


class EpisodeRecording(NativeRecording):
    def __init__(self, episode, pose):
        self.args = episode.args
        self.arms = episode.arms
        self.native_env = episode.native_env
        self.native_objects = episode.native_objects
        self.physics_dt = episode.physics_dt
        self.result = episode.result
        self.result["physics_dt_s"] = self.physics_dt
        self.step_count = self.frame_count = 0
        self.pose = pose
        self.stream = self.video_index = self.depth_writer = self.recorder = None

    @contextmanager
    def session(self):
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

    def state(self, label):
        obj = self.native_objects[label]
        position, rotation = self.pose(label)
        return {
            "position_m": position.tolist(),
            "quaternion_wxyz": np.asarray(quaternion(rotation)).tolist(),
            "linear_velocity_m_s": numpy_value(obj.get_linear_velocity()).reshape(3).tolist(),
            "angular_velocity_rad_s": numpy_value(obj.get_angular_velocity()).reshape(3).tolist(),
        }
