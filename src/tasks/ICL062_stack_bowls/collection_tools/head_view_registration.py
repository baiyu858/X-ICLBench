"""Map real head-image bowl centers into the shared Sim head-camera view."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import numpy as np
from core.common.camera_profile import OFFICIAL_CAMERA_POSITION, OFFICIAL_CAMERA_QUATERNION, OFFICIAL_FOCAL_LENGTH, OFFICIAL_HORIZONTAL_APERTURE, OFFICIAL_VERTICAL_APERTURE, OFFICIAL_RESOLUTION
REAL_RESOLUTION = (1280, 720)
BOWL_ORIGIN_Z_M = 0.7951
VISIBLE_CENTER_Z_M = 0.82

def camera_model():
    (width, height) = OFFICIAL_RESOLUTION
    fx = width * OFFICIAL_FOCAL_LENGTH / OFFICIAL_HORIZONTAL_APERTURE
    fy = height * OFFICIAL_FOCAL_LENGTH / OFFICIAL_VERTICAL_APERTURE
    quat = np.asarray(OFFICIAL_CAMERA_QUATERNION, dtype=float)
    quat /= np.linalg.norm(quat)
    if abs(quat[2]) > 1e-10 or abs(quat[3]) > 1e-10:
        raise ValueError('Head-view registration expects the shared X-axis camera pitch')
    pitch = 2 * math.atan2(quat[1], quat[0])
    return (np.asarray(OFFICIAL_CAMERA_POSITION, dtype=float), fx, fy, math.cos(pitch), math.sin(pitch))

def target_sim_uv(real_uv):
    return np.asarray(real_uv, dtype=float) * np.asarray(OFFICIAL_RESOLUTION) / np.asarray(REAL_RESOLUTION)

def world_xy_for_sim_uv(sim_uv):
    (camera, fx, fy, cosine, sine) = camera_model()
    (width, height) = OFFICIAL_RESOLUTION
    (u, v) = np.asarray(sim_uv, dtype=float)
    ray_camera = np.array([(u - width / 2) / fx, -(v - height / 2) / fy, -1.0])
    ray_world = np.array([ray_camera[0], cosine * ray_camera[1] - sine * ray_camera[2], sine * ray_camera[1] + cosine * ray_camera[2]])
    distance = (VISIBLE_CENTER_Z_M - camera[2]) / ray_world[2]
    if distance <= 0:
        raise ValueError('Target pixel ray does not reach the tabletop')
    return (camera + distance * ray_world)[:2]

def project_visible_center(world_xy):
    (camera, fx, fy, cosine, sine) = camera_model()
    (width, height) = OFFICIAL_RESOLUTION
    delta = np.asarray([*world_xy, VISIBLE_CENTER_Z_M], dtype=float) - camera
    camera_y = cosine * delta[1] + sine * delta[2]
    camera_z = -sine * delta[1] + cosine * delta[2]
    depth = -camera_z
    if depth <= 0:
        raise ValueError('Bowl center is behind the Sim head camera')
    return np.asarray([width / 2 + fx * delta[0] / depth, height / 2 - fy * camera_y / depth])

def world_xy_for_real_uv(real_uv):
    return world_xy_for_sim_uv(target_sim_uv(real_uv))

def fit_complete_bowl(position, half_extents=(0.075, 0.075, 0.03), margin_px=8.0):
    """Minimum iterative XY correction of a complete conservative bowl box."""
    import itertools
    p = np.asarray(position, float).copy()
    original = p.copy()
    (camera, fx, fy, c, s) = camera_model()
    half = np.asarray(half_extents, float)

    def project(points):
        d = points - camera
        depth = s * d[:, 1] - c * d[:, 2]
        if np.any(depth <= 0):
            raise ValueError('Bowl bounds behind main camera')
        return np.column_stack([320 + fx * d[:, 0] / depth, 240 - fy * (c * d[:, 1] + s * d[:, 2]) / depth])
    for _ in range(60):
        uv = project(np.array(list(itertools.product(*zip(p - half, p + half)))))
        (low, high) = (uv.min(0), uv.max(0))
        error = np.maximum(margin_px - low, 0) - np.maximum(high - (np.asarray(OFFICIAL_RESOLUTION) - margin_px), 0)
        if np.max(np.abs(error)) < 0.05:
            return (p, dict(translation_m=(p - original).tolist(), bounds_px=[low.tolist(), high.tolist()], margin_px=margin_px))
        base = project(p[None, :])[0]
        jac = np.column_stack([(project((p + np.eye(3)[i] * 0.001)[None, :])[0] - base) / 0.001 for i in (0, 1)])
        p[:2] += np.linalg.solve(jac, error) * 0.9
    raise ValueError('Complete bowl cannot fit main-camera view')

def separate_initial_bowls(bowls, gap_m=0.005):
    """Jointly preserve framing and a small gap between initial bowl silhouettes."""
    original = {b['label']: np.array(b['default_pos'], float) for b in bowls}
    for _ in range(60):
        changed = False
        for (i, a) in enumerate(bowls):
            for b in bowls[:i]:
                (pa, pb) = (np.array(a['default_pos'], float), np.array(b['default_pos'], float))
                delta = pa[:2] - pb[:2]
                distance = float(np.linalg.norm(delta))
                required = 0.075 * (max(a['scale'][:2]) + max(b['scale'][:2])) + gap_m
                if distance >= required - 1e-08:
                    continue
                direction = delta / distance if distance > 1e-09 else np.array([1.0, 0.0])
                shift = direction * (required - distance + 1e-06) / 2
                pa[:2] += shift
                pb[:2] -= shift
                for (bowl, pos) in [(a, pa), (b, pb)]:
                    (fitted, _) = fit_complete_bowl(pos, np.array([0.075, 0.075, 0.03]) * bowl['scale'])
                    bowl['default_pos'] = fitted.tolist()
                changed = True
        if not changed:
            break
    else:
        raise ValueError('Cannot jointly satisfy initial bowl spacing and framing')
    report = []
    for bowl in bowls:
        pos = np.array(bowl['default_pos'])
        bowl['xlim'] = [float(pos[0])] * 2
        bowl['ylim'] = [float(pos[1])] * 2
        report.append(dict(label=bowl['label'], translation_m=(pos - original[bowl['label']]).tolist(), position_m=pos.tolist()))
    return dict(policy='initial_bowl_disc_gap5mm_v1', minimum_gap_m=gap_m, objects=report)
