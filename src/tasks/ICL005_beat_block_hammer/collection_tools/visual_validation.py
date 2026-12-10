"""Verify actual head-camera RGB over the projected T05 block top."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation

def validate_green_block(frame, position, rotation, extents, camera, hammer_pose=None):
    import cv2
    frame = np.asarray(frame)
    (height, width) = frame.shape[:2]
    (hx, hy, hz) = np.asarray(extents) / 2
    local = np.array([[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]])
    points = local @ np.asarray(rotation).T + position
    origin = np.asarray(camera['position'])
    cam_rotation = Rotation.from_quat(np.roll(camera['quaternion_wxyz'], -1)).as_matrix()
    view = (points - origin) @ cam_rotation
    if np.any(view[:, 2] >= 0):
        raise RuntimeError('T05 block top lies behind the head camera')
    focal = camera['focal_length_mm'] / camera['horizontal_aperture_mm'] * width
    uv = np.column_stack((width / 2 + focal * view[:, 0] / -view[:, 2], height / 2 - focal * view[:, 1] / -view[:, 2]))
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(uv).astype(np.int32), 1)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
    excluded = 0
    if hammer_pose is not None:
        from .manipulation_geometry import hammer_collision_vertices
        (hp, hr) = hammer_pose
        hv = (hammer_collision_vertices() @ np.asarray(hr).T + hp - origin) @ cam_rotation
        if np.all(hv[:, 2] < 0):
            huv = np.column_stack((width / 2 + focal * hv[:, 0] / -hv[:, 2], height / 2 - focal * hv[:, 1] / -hv[:, 2]))
            silhouette = np.zeros((height, width), np.uint8)
            cv2.fillConvexPoly(silhouette, cv2.convexHull(np.rint(huv).astype(np.int32)), 1)
            excluded = int(np.count_nonzero(mask & (silhouette > 0)))
            mask &= silhouette == 0
    pixels = frame[mask, :3].astype(float)
    if len(pixels) < 30:
        raise RuntimeError('T05 block projection has too few visible pixels')
    (r, g, b) = pixels.T
    green = (g > 1.15 * r) & (g > 1.15 * b) & (g - r > 18) & (g - b > 18)
    fraction = float(np.mean(green))
    return dict(passed=fraction >= 0.65, green_fraction=fraction, median_rgb=np.median(pixels, axis=0).tolist(), projected_polygon_px=uv.tolist(), evaluated_pixels=len(pixels), occlusion_excluded_pixels=excluded, criteria='At least 65% of inset block-top pixels have G > 1.15*R/B and G-R/B > 18', source='actual rendered head-camera RGB; not material metadata')
