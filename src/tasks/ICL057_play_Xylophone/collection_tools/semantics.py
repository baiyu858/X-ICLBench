"""Ordered, measured physical strikes. Key numbers alone do not define image order."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation

def key_order(metadata, position, quaternion, scale, camera_position, camera_quaternion):
    rotation = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()
    camera = Rotation.from_quat(np.roll(camera_quaternion, -1)).as_matrix()
    keys = []
    for i in range(8):
        local = np.asarray(metadata['passive']['functional'][f'hit_{i}']['frame'][0][:3])
        world = np.asarray(position) + rotation @ (local * np.asarray(scale))
        view = camera.T @ (world - np.asarray(camera_position))
        if -view[2] <= 0:
            raise ValueError('Xylophone is behind the head camera')
        keys.append(dict(key=i, hit_world_m=world.tolist(), screen_x=float(view[0] / -view[2])))
    keys.sort(key=lambda x: x['screen_x'])
    if np.any(np.diff([k['screen_x'] for k in keys]) <= 1e-06):
        raise ValueError('Cannot determine distinct left-to-right key order')
    return keys

class StrikeSequence:
    """Require a downward physical contact and a lift between consecutive keys."""

    def __init__(self, order):
        self.order = list(order)
        self.events = []
        self.armed = True
        self.previous = None

    def observe(self, key, force_n, vertical_velocity_m_s, lifted, step, contact_count=0):
        if lifted:
            self.armed = True
        if key is None or (force_n <= 0.01 and contact_count <= 0) or vertical_velocity_m_s >= -0.005:
            return False
        if not self.armed:
            return False
        expected = self.order[len(self.events)] if len(self.events) < len(self.order) else None
        if key != expected:
            raise RuntimeError(f'Unexpected physical strike {key}; expected {expected}')
        self.events.append(dict(key=key, step=step, force_n=float(force_n), vertical_velocity_m_s=float(vertical_velocity_m_s), native_contact_count=int(contact_count)))
        self.armed = False
        return True

    @property
    def complete(self):
        return [e['key'] for e in self.events] == self.order
