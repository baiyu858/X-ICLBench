"""Short measured-pose links between strokes of the same closed gripper."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
FINGER_HALF_WIDTH_M = 0.00651
FINGER_FRONT_M = 0.00779
FINGER_BACK_M = 0.01003

def push_face_offset(proposal):
    normal = np.asarray(proposal.get('contact_normal', proposal['direction']))
    local = proposal['rotation'].T @ normal
    support = abs(local[1]) * FINGER_HALF_WIDTH_M + max(local[2] * FINGER_FRONT_M, -local[2] * FINGER_BACK_M)
    return support / float(np.dot(normal, proposal['direction']))

def release_route(wrist, rotation, tcp, direction, *, backoff=0.012, clearance=0.025):
    """Break side contact horizontally before a small lift; never lift the T."""
    tip = np.asarray(wrist) + rotation @ tcp
    backed = tip - np.asarray(direction) * backoff - rotation @ tcp
    return [(backed, rotation, 'backoff_from_t'), (backed + [0.0, 0.0, clearance], rotation, 'clear_t')]

def contact_route(proposal, tcp, *, current_pose=None, previous_direction=None):
    rotation = proposal['rotation']
    (direction, contact) = (proposal['direction'], proposal['contact'])
    surface_offset = rotation @ tcp + direction * push_face_offset(proposal)
    start = contact - direction * 0.008 - surface_offset
    end = contact + direction * proposal['travel'] - surface_offset
    prefix = []
    if current_pose is not None:
        (wrist, old_rotation) = current_pose
        tip = wrist + old_rotation @ tcp + previous_direction * push_face_offset(proposal)
        aligned = np.dot(direction, previous_direction) > np.cos(np.radians(12)) and Rotation.from_matrix(rotation @ old_rotation.T).magnitude() < np.radians(12) and (np.linalg.norm(tip - (contact - direction * 0.008)) < 0.035)
        if not aligned:
            prefix = release_route(wrist, old_rotation, tcp, previous_direction, backoff=proposal.get('backoff_m', 0.012), clearance=proposal.get('clearance_m', 0.025))
            prefix.append((start + [0.0, 0.0, proposal.get('clearance_m', 0.025)], rotation, 'reposition_above_t'))
    else:
        prefix.append((start + [0.0, 0.0, proposal.get('approach_height_m', 0.055)], rotation, 'approach_above_t'))
    return prefix + [(start, rotation, 'contact_t'), (end, rotation, proposal['phase'])]
