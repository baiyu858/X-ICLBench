"""CPU-only bounded native-route checks for the carried T05 hammer."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

def centerline_deviation(points, start, goal):
    (points, start, goal) = map(lambda v: np.asarray(v, float), (points, start, goal))
    axis = goal - start
    denominator = float(axis @ axis)
    t = np.clip((points - start) @ axis / denominator, 0.0, 1.0) if denominator > 1e-12 else np.zeros(len(points))
    return np.linalg.norm(points - (start + t[:, None] * axis), axis=1)

def validate_center_path(points, start, goal, *, corridor_m=0.03):
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or (not len(points)) or (not np.isfinite(points).all()):
        raise RuntimeError('Invalid hammer-center path')
    deviation = float(centerline_deviation(points, start, goal).max())
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    limit = max(0.04, 3.0 * float(np.linalg.norm(np.asarray(goal) - start)) + 0.01)
    if deviation > corridor_m or length > limit:
        raise RuntimeError(f'Unnatural hammer return: corridor deviation={deviation:.6f} m (limit={corridor_m:.6f}), length={length:.6f} m (limit={limit:.6f})')
    return dict(max_deviation_m=deviation, path_length_m=length, path_length_limit_m=limit)

def bounded_native_route(plan, fk, current, position, rotation, relative, validate, *, max_depth=4):
    """Retry rejected native routes via midpoint poses; never interpolate joints.

    Every returned segment comes from the native planner, passes collision and
    height checks, and stays within the original centerline corridor globally.
    """
    (rp, rr) = relative
    start_tool = fk(current)
    start = start_tool[:3, 3] + start_tool[:3, :3] @ rp
    goal = np.asarray(position) + np.asarray(rotation) @ rp

    def centers(path):
        return np.asarray([pose[:3, 3] + pose[:3, :3] @ rp for pose in (fk(q) for q in path)])

    def solve(q, p, r, depth):
        pose = fk(q)
        local_start = pose[:3, 3] + pose[:3, :3] @ rp
        local_goal = np.asarray(p) + np.asarray(r) @ rp
        try:
            path = np.asarray(plan(q, p, r), float)
            validate(path)
            validate_center_path(centers(path), local_start, local_goal)
            return path
        except RuntimeError as exc:
            if depth >= max_depth:
                raise RuntimeError(f'Bounded return failed at subdivision depth={depth}: {exc}') from exc
        mid_center = (local_start + local_goal) * 0.5
        mid_rotation = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack((pose[:3, :3] @ rr, np.asarray(r) @ rr))))([0.5]).as_matrix()[0] @ rr.T
        mid_position = mid_center - mid_rotation @ rp
        first = solve(q, mid_position, mid_rotation, depth + 1)
        second = solve(first[-1], p, r, depth + 1)
        return np.vstack((first, second[1:]))
    path = solve(current, position, rotation, 0)
    validate(path)
    metrics = validate_center_path(centers(path), start, goal)
    return (path, metrics)
