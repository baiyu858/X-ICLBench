"""Geometrically equivalent release attitudes, using measured real pinch tilt."""
import numpy as np
from scipy.spatial.transform import Rotation


def release_bases(name):
    if name == 'blue_arch':
        return (180., 0.)
    if name.endswith('_small'):
        return (0., 180., 90., 270.)
    return (0., 180.)


def release_attitudes(name, box_rotation, object_rotation, *, yaw_offsets=(0., -5., 5., -10., 10.)):
    # Reuse ICL030's actual held-attitude alternative without relaxing final
    # containment. Only yaw changes; measured modest tilt may settle in PhysX.
    local = np.asarray(box_rotation).T @ np.asarray(object_rotation)
    yaw = np.arctan2(local[1, 0], local[0, 0])
    tilt = Rotation.from_euler('z', -yaw).as_matrix() @ local
    angle = float(np.degrees(Rotation.from_matrix(tilt).magnitude()))
    for base in release_bases(name):
        for delta in yaw_offsets:
            target_yaw = base + delta
            flat = np.asarray(box_rotation) @ Rotation.from_euler('z', target_yaw, degrees=True).as_matrix()
            yield target_yaw, flat, 'flat'
            if .1 < angle <= 8.:
                yield target_yaw, flat @ tilt, 'measured_tilt'
