import math

import numpy as np
from scipy.spatial.transform import Rotation

from .catalog import (
    CAMERA_ANGLE_THRESHOLD_DEG,
    CAMERA_HORIZONTAL_FOV_DEG,
    CAMERA_LENS_CENTER_LOCAL_M,
    CAMERA_LENS_FORWARD_LOCAL,
    CAMERA_TARGET_ROI_FRACTION,
    CAMERA_VERTICAL_FOV_DEG,
)


def quaternion_wxyz_to_rotation(quaternion):
    quaternion = np.asarray(quaternion, dtype=float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("Expected a finite wxyz quaternion")
    norm = np.linalg.norm(quaternion)
    if norm <= 1e-12:
        raise ValueError("Quaternion must be nonzero")
    w, x, y, z = quaternion / norm
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def yaw_quaternion_wxyz(yaw_rad):
    return (math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0))


def camera_frame(position, quaternion_wxyz):
    position = np.asarray(position, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Expected a finite camera position")
    rotation = quaternion_wxyz_to_rotation(quaternion_wxyz)
    lens_center = position + rotation @ np.asarray(CAMERA_LENS_CENTER_LOCAL_M)
    forward = rotation @ np.asarray(CAMERA_LENS_FORWARD_LOCAL)
    forward /= np.linalg.norm(forward)
    return lens_center, forward


def aim_metrics(camera_position, camera_quaternion_wxyz, target_center):
    lens_center, forward = camera_frame(camera_position, camera_quaternion_wxyz)
    target_vector = np.asarray(target_center, dtype=float) - lens_center
    distance = float(np.linalg.norm(target_vector))
    if distance <= 1e-8:
        return {
            "passed": False,
            "distance_m": distance,
            "angle_error_deg": float("inf"),
            "in_center_roi": False,
        }
    direction = target_vector / distance
    angle_deg = math.degrees(math.acos(float(np.clip(direction @ forward, -1.0, 1.0))))

    # A pinhole projection from the toy camera's declared lens frame. The
    # image is normalized to [-.5,.5] in both axes for ROI calculations.
    camera_right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(camera_right) <= 1e-8:
        camera_right = np.array([0.0, 1.0, 0.0])
    camera_right /= np.linalg.norm(camera_right)
    camera_up = np.cross(camera_right, forward)
    camera_up /= np.linalg.norm(camera_up)
    depth = float(target_vector @ forward)
    if depth <= 1e-8:
        x_norm = y_norm = float("inf")
    else:
        tan_half_horizontal = math.tan(math.radians(CAMERA_HORIZONTAL_FOV_DEG) / 2.0)
        tan_half_vertical = math.tan(math.radians(CAMERA_VERTICAL_FOV_DEG) / 2.0)
        x_norm = float(target_vector @ camera_right) / depth / (2.0 * tan_half_horizontal)
        y_norm = float(target_vector @ camera_up) / depth / (2.0 * tan_half_vertical)
    in_roi = (
        math.isfinite(x_norm)
        and math.isfinite(y_norm)
        and abs(x_norm) <= CAMERA_TARGET_ROI_FRACTION / 2.0
        and abs(y_norm) <= CAMERA_TARGET_ROI_FRACTION / 2.0
    )
    return {
        "passed": bool(
            angle_deg <= CAMERA_ANGLE_THRESHOLD_DEG
            and in_roi
            and depth > 0.0
        ),
        "distance_m": distance,
        "angle_error_deg": angle_deg,
        "in_center_roi": bool(in_roi),
        "normalized_center": [float(x_norm), float(y_norm)],
        "lens_center_world_m": lens_center.tolist(),
        "lens_forward_world": forward.tolist(),
        "target_center_world_m": np.asarray(target_center, dtype=float).tolist(),
        "angle_threshold_deg": CAMERA_ANGLE_THRESHOLD_DEG,
        "roi_fraction": CAMERA_TARGET_ROI_FRACTION,
    }


def choose_aim_yaw(camera_position, target_center):
    delta = np.asarray(target_center, dtype=float) - np.asarray(camera_position, dtype=float)
    if np.linalg.norm(delta[:2]) <= 1e-8:
        raise ValueError("Camera and target do not define a horizontal aim direction")
    target_yaw = math.atan2(float(delta[1]), float(delta[0]))
    forward = np.asarray(CAMERA_LENS_FORWARD_LOCAL, dtype=float)
    if np.linalg.norm(forward[:2]) <= 1e-8:
        raise ValueError("Camera lens axis has no horizontal component")
    lens_yaw = math.atan2(float(forward[1]), float(forward[0]))
    return target_yaw - lens_yaw


def predicted_aim_metrics(camera_position, target_center, yaw_rad):
    return aim_metrics(camera_position, yaw_quaternion_wxyz(yaw_rad), target_center)


def table_root_z(local_min_z, table_top_z=0.765):
    return float(table_top_z - local_min_z)
