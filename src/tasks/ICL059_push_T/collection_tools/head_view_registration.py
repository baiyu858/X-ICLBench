"""Place PushT objects by their normalized position in the shared head image."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import numpy as np
from core.common.camera_profile import OFFICIAL_CAMERA_POSITION, OFFICIAL_CAMERA_QUATERNION, OFFICIAL_FOCAL_LENGTH, OFFICIAL_HORIZONTAL_APERTURE, OFFICIAL_VERTICAL_APERTURE, OFFICIAL_RESOLUTION
SOURCE_RESOLUTION = (1280, 720)
METHOD = 'shared_head_view_pixel_registration_v2'

def camera_model():
    (width, height) = OFFICIAL_RESOLUTION
    fx = width * OFFICIAL_FOCAL_LENGTH / OFFICIAL_HORIZONTAL_APERTURE
    fy = height * OFFICIAL_FOCAL_LENGTH / OFFICIAL_VERTICAL_APERTURE
    quaternion = np.asarray(OFFICIAL_CAMERA_QUATERNION, dtype=float)
    quaternion /= np.linalg.norm(quaternion)
    if abs(quaternion[2]) > 1e-10 or abs(quaternion[3]) > 1e-10:
        raise ValueError('Head-view mapping expects the shared X-axis camera pitch')
    pitch = 2 * math.atan2(quaternion[1], quaternion[0])
    return (np.asarray(OFFICIAL_CAMERA_POSITION, dtype=float), fx, fy, math.cos(pitch), math.sin(pitch))

def target_uv(source_uv):
    return np.asarray(source_uv, dtype=float) * np.asarray(OFFICIAL_RESOLUTION) / np.asarray(SOURCE_RESOLUTION)

def world_xy(source_uv, visible_center_z):
    (camera, fx, fy, cosine, sine) = camera_model()
    (width, height) = OFFICIAL_RESOLUTION
    (u, v) = target_uv(source_uv)
    ray_camera = np.asarray([(u - width / 2) / fx, -(v - height / 2) / fy, -1.0])
    ray_world = np.asarray([ray_camera[0], cosine * ray_camera[1] - sine * ray_camera[2], sine * ray_camera[1] + cosine * ray_camera[2]])
    distance = (visible_center_z - camera[2]) / ray_world[2]
    if distance <= 0:
        raise ValueError('Source pixel does not project onto the Sim tabletop')
    return (camera + distance * ray_world)[:2]

def project_xy(xy, visible_center_z):
    (camera, fx, fy, cosine, sine) = camera_model()
    (width, height) = OFFICIAL_RESOLUTION
    delta = np.asarray([*xy, visible_center_z], dtype=float) - camera
    camera_y = cosine * delta[1] + sine * delta[2]
    camera_z = -sine * delta[1] + cosine * delta[2]
    depth = -camera_z
    if depth <= 0:
        raise ValueError('Object center is behind the Sim head camera')
    return np.asarray([width / 2 + fx * delta[0] / depth, height / 2 - fy * camera_y / depth])

def yaw_from_image_axis(source_uv, angle_image_deg, visible_center_z):
    theta = math.radians(angle_image_deg)
    offset = 20 * np.asarray([math.cos(theta), math.sin(theta)])
    direction = world_xy(np.asarray(source_uv) + offset, visible_center_z) - world_xy(source_uv, visible_center_z)
    return math.atan2(direction[1], direction[0])

def mapping_record():
    return {'method': METHOD, 'source_resolution_px': list(SOURCE_RESOLUTION), 'sim_resolution_px': list(OFFICIAL_RESOLUTION), 'target_uv_rule': 'source_uv multiplied componentwise by sim_resolution / source_resolution', 'sim_camera_position_m': list(OFFICIAL_CAMERA_POSITION), 'sim_camera_quaternion_wxyz': list(OFFICIAL_CAMERA_QUATERNION), 'sim_focal_length_mm': OFFICIAL_FOCAL_LENGTH, 'sim_horizontal_aperture_mm': OFFICIAL_HORIZONTAL_APERTURE, 'sim_vertical_aperture_mm': OFFICIAL_VERTICAL_APERTURE, 'object_center_heights_m': {'t': 0.7725, 'target_t': 0.7651}, 'metric_calibrated': False, 'limitations': 'Matches normalized object-center image positions; source and Sim aspect ratios and asset appearance differ.'}
