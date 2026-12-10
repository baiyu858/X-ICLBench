"""Small recorded XY translations of one bottle, with conservative static guards."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.camera_profile import OFFICIAL_CAMERA_POSITION, OFFICIAL_CAMERA_QUATERNION, OFFICIAL_RESOLUTION, OFFICIAL_FOCAL_LENGTH, OFFICIAL_HORIZONTAL_APERTURE, OFFICIAL_VERTICAL_APERTURE

def corners(item, half):
    rotation = Rotation.from_quat(np.roll(item['default_ori'], -1)).as_matrix()
    scale = np.asarray(item.get('scale', [1, 1, 1]), float)
    return np.array(list(itertools.product(*zip(-np.array(half) * scale, np.array(half) * scale)))) @ rotation.T + item['default_pos']

def separated_xy(a, b, gap=0.012):
    from scipy.spatial import ConvexHull
    for points in (a, b):
        poly = points[ConvexHull(points[:, :2]).vertices, :2]
        edges = np.roll(poly, -1, axis=0) - poly
        for edge in edges:
            axis = np.array([-edge[1], edge[0]])
            axis /= np.linalg.norm(axis)
            (x, y) = (a[:, :2] @ axis, b[:, :2] @ axis)
            if x.max() + gap <= y.min() or y.max() + gap <= x.min():
                return True
    return False

def safe_bottle_shift(layout, label, delta, max_shift=0.04):
    delta = np.asarray(delta, float)
    if delta.shape != (2,) or np.linalg.norm(delta) > max_shift + 1e-08:
        raise ValueError(f'Bottle XY adjustment exceeds {max_shift * 100:g} cm')
    bottles = layout['Rigid']['bottle']
    selected = next((b for b in bottles if b['label'] == label))
    shifted = dict(selected, default_pos=(np.array(selected['default_pos']) + np.r_[delta, 0.0]).tolist())
    points = corners(shifted, [0.035, 0.035, 0.11])
    if np.any(points[:, :2].min(0) < [-0.67, -0.57]) or np.any(points[:, :2].max(0) > [0.67, 0.47]):
        return False
    for item in bottles:
        if item['label'] != label and (not separated_xy(points, corners(item, [0.035, 0.035, 0.11]))):
            return False
    bin_item = layout['Geometry']['dustbin'][0]
    if not separated_xy(points, corners(bin_item, [0.125, 0.125, 0.11])):
        return False
    cam = np.array(OFFICIAL_CAMERA_POSITION)
    rot = Rotation.from_quat(np.roll(OFFICIAL_CAMERA_QUATERNION, -1)).as_matrix()
    local = (points - cam) @ rot
    depth = -local[:, 2]
    if np.any(depth <= 0):
        return False
    (w, h) = OFFICIAL_RESOLUTION
    fx = w * OFFICIAL_FOCAL_LENGTH / OFFICIAL_HORIZONTAL_APERTURE
    fy = h * OFFICIAL_FOCAL_LENGTH / OFFICIAL_VERTICAL_APERTURE
    uv = np.column_stack([w / 2 + fx * local[:, 0] / depth, h / 2 - fy * local[:, 1] / depth])
    return bool(np.all(uv.min(0) >= [8, 8]) and np.all(uv.max(0) <= [w - 8, h - 8]))

def footprint_gap(a, b):
    """Minimum XY distance between conservative convex footprints."""
    from scipy.spatial import ConvexHull
    if not separated_xy(a, b, gap=0.0):
        return 0.0
    polygons = [points[ConvexHull(points[:, :2]).vertices, :2] for points in (a, b)]
    best = float('inf')
    for (points, edges) in (polygons, polygons[::-1]):
        for point in points:
            for (start, end) in zip(edges, np.roll(edges, -1, axis=0)):
                delta = end - start
                t = np.clip((point - start) @ delta / (delta @ delta), 0.0, 1.0)
                best = min(best, float(np.linalg.norm(point - start - t * delta)))
    return best

def move_close_bottles(layout, minimum_gap=0.06, max_shift=0.04):
    """Move close bottles by the smallest safe outward translation; preserve source input."""
    import copy
    adjusted = copy.deepcopy(layout)
    bin_item = adjusted['Geometry']['dustbin'][0]
    bin_points = corners(bin_item, [0.125, 0.125, 0.11])
    changes = []
    for bottle in adjusted['Rigid']['bottle']:
        before = np.array(bottle['default_pos'], float)
        gap = footprint_gap(corners(bottle, [0.035, 0.035, 0.11]), bin_points)
        if gap >= minimum_gap:
            continue
        direction = before[:2] - np.asarray(bin_item['default_pos'])[:2]
        length = np.linalg.norm(direction)
        if length < 1e-08:
            raise ValueError('Bottle center coincides with bin; cannot choose a small outward shift')
        direction /= length
        best = None
        for distance in np.arange(0.005, max_shift + 1e-06, 0.005):
            reached = []
            for angle in (0.0, -0.262, 0.262, -0.524, 0.524, -0.785, 0.785, -1.047, 1.047):
                (c, sn) = (np.cos(angle), np.sin(angle))
                delta = np.array([[c, -sn], [sn, c]]) @ direction * distance
                if not safe_bottle_shift(adjusted, bottle['label'], delta, max_shift):
                    continue
                trial = dict(bottle, default_pos=(before + np.r_[delta, 0.0]).tolist())
                new_gap = footprint_gap(corners(trial, [0.035, 0.035, 0.11]), bin_points)
                if new_gap > gap and (best is None or new_gap > best[1]):
                    best = (trial, new_gap, delta)
                if new_gap >= minimum_gap:
                    reached.append((trial, new_gap, delta))
            if reached:
                best = reached[0]
                break
        if best is None:
            raise ValueError(f"{bottle['label']}: no safe outward shift within permitted distance")
        (trial, new_gap, delta) = best
        bottle['default_pos'] = trial['default_pos']
        for (axis, key) in enumerate(('xlim', 'ylim')):
            if bottle.get(key) is not None:
                bottle[key] = (np.asarray(bottle[key]) + delta[axis]).tolist()
        changes.append(dict(label=bottle['label'], before_m=before.tolist(), after_m=bottle['default_pos'], shift_xy_m=delta.tolist(), gap_before_m=gap, gap_after_m=new_gap, target_gap_met=bool(new_gap >= minimum_gap)))
    return (adjusted, changes)
