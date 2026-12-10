"""Measured world-pose velocities and a continuous relative-pose stability window."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

class GripStability:

    def __init__(self, dt, seconds=0.15):
        self.dt = float(dt)
        self.required = max(8, int(np.ceil(seconds / self.dt)))
        self.window = deque(maxlen=self.required)
        self.previous = None
        self.anchor = None
        self.max_translation = 0.0
        self.max_angle = 0.0

    def update(self, position, rotation, tool_position, tool_rotation, jaw_speed, contacts):
        p = np.asarray(position, float)
        r = np.asarray(rotation, float)
        relative_p = tool_rotation.T @ (p - tool_position)
        relative_r = tool_rotation.T @ r
        linear = angular = float('inf')
        if self.previous is not None:
            linear = float(np.linalg.norm(p - self.previous[0]) / self.dt)
            angular = float(Rotation.from_matrix(r @ self.previous[1].T).magnitude() / self.dt)
        self.previous = (p.copy(), r.copy())
        if self.anchor is None:
            self.anchor = (relative_p.copy(), relative_r.copy())
        self.max_translation = max(self.max_translation, float(np.linalg.norm(relative_p - self.anchor[0])))
        self.max_angle = max(self.max_angle, float(Rotation.from_matrix(relative_r @ self.anchor[1].T).magnitude()))
        good = bool(np.isfinite(linear + angular + jaw_speed) and jaw_speed < 0.001 and (min(contacts) >= 1) and (linear <= 0.02) and (angular <= 0.5))
        self.window.append((relative_p.copy(), relative_r.copy(), good))
        origin = self.window[0]
        translation = max((float(np.linalg.norm(v[0] - origin[0])) for v in self.window))
        angle = max((float(Rotation.from_matrix(v[1] @ origin[1].T).magnitude()) for v in self.window))
        stable = 0
        for v in reversed(self.window):
            if not v[2]:
                break
            stable += 1
        return dict(passed=bool(stable >= self.required and translation <= 0.002 and (angle <= np.deg2rad(3.0))), stable_contact_samples=stable, object_linear_speed_m_s=linear, object_angular_speed_rad_s=angular, window_translation_m=translation, window_angle_deg=float(np.rad2deg(angle)), maximum_relative_translation_m=self.max_translation, maximum_relative_angle_deg=float(np.rad2deg(self.max_angle)))
