"""Full X5 link capsules used by hard scene placement and motion checks.

Extracted from the validated T14 hard adapter without changing its geometry.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
LINK_RADIUS_M = 0.065
WORKSPACE_PADDING_M = 0.035
GRID_M = 0.04

def link_points(kine, joints):
    """World joint origins and TCP for every configuration, including full links."""
    from scipy.spatial.transform import Rotation
    q = np.atleast_2d(np.asarray(joints, float))
    if q.shape[1] != 6 or not np.isfinite(q).all():
        raise ValueError('Expected finite Nx6 joint angles')
    t = np.broadcast_to(kine.base, (len(q), 4, 4)).copy()
    points = [t[:, :3, 3].copy()]
    for (i, (origin, axis)) in enumerate(zip(kine.origins, kine.axes)):
        t = t @ origin
        r = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        r[:, :3, :3] = Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
        t = t @ r
        points.append(t[:, :3, 3].copy())
    tcp = (t @ np.array([0.151, 0.0, -0.000244, 1.0]))[:, :3]
    points.append(tcp)
    return np.stack(points, axis=1)

def rasterize_swept_regions(chains, bounds, *, grid=GRID_M, padding=LINK_RADIUS_M + WORKSPACE_PADDING_M, z_max=None):
    """Rasterize every sampled full link, dilate, merge cells into XY rectangles."""
    from scipy.ndimage import binary_dilation
    bounds = np.asarray(bounds, float)
    origin = bounds[:2] - 0.24
    shape = np.ceil((bounds[2:] - origin + 0.24) / grid).astype(int)
    mask = np.zeros(tuple(shape[::-1]), bool)
    for points in chains:
        points = np.asarray(points, float)
        for j in range(points.shape[1] - 1):
            (first3, last3) = (points[:, j, :3], points[:, j + 1, :3])
            if z_max is not None:
                (first3, last3) = low_segments(first3, last3, z_max)
                if not len(first3):
                    continue
            (first, last) = (first3[:, :2], last3[:, :2])
            n = max(2, int(np.ceil(np.linalg.norm(last - first, axis=1).max() / (grid * 0.5))) + 1)
            xy = first[:, None, :] + (last - first)[:, None, :] * np.linspace(0, 1, n)[None, :, None]
            cells = np.floor((xy.reshape(-1, 2) - origin) / grid).astype(int)
            valid = np.all(cells >= 0, axis=1) & np.all(cells < shape, axis=1)
            cells = cells[valid]
            mask[cells[:, 1], cells[:, 0]] = True
    radius = int(np.ceil(padding / grid)) + 1
    (yy, xx) = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    mask = binary_dilation(mask, structure=xx * xx + yy * yy <= radius * radius)
    rectangles = []
    open_spans = {}
    for row in range(mask.shape[0] + 1):
        occupied = mask[row] if row < mask.shape[0] else np.zeros(mask.shape[1], bool)
        edges = np.diff(np.r_[False, occupied, False].astype(int))
        spans = list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))
        spans = set(spans)
        for (span, start) in list(open_spans.items()):
            if span not in spans:
                rectangles.append([origin[0] + span[0] * grid, origin[1] + start * grid, origin[0] + span[1] * grid, origin[1] + row * grid])
                del open_spans[span]
        for span in spans:
            open_spans.setdefault(span, row)
    return rectangles

def low_segments(a, b, z_max):
    a = np.asarray(a, float).copy()
    b = np.asarray(b, float).copy()
    keep = np.minimum(a[:, 2], b[:, 2]) <= z_max
    (a, b) = (a[keep], b[keep])
    if not len(a):
        return (a, b)
    cross = (a[:, 2] > z_max) | (b[:, 2] > z_max)
    t = np.divide(z_max - a[:, 2], b[:, 2] - a[:, 2], out=np.zeros(len(a)), where=np.abs(b[:, 2] - a[:, 2]) > 1e-12)
    intersection = a + (b - a) * t[:, None]
    a = np.where((cross & (a[:, 2] > z_max))[:, None], intersection, a)
    b = np.where((cross & (b[:, 2] > z_max))[:, None], intersection, b)
    return (a, b)

def clearance_to_distractors(points, distractors, *, height_aware=False):
    """XY full-link capsules; vertical projection protects all clutter heights."""
    if not distractors:
        return float('inf')
    p = np.asarray(points, float)
    first = p[:, :-1, :3].reshape(-1, 3)
    last = p[:, 1:, :3].reshape(-1, 3)
    minimum = float('inf')
    if height_aware:
        n = max(2, int(np.ceil(np.linalg.norm(last - first, axis=1).max() / 0.01)) + 1)
        samples = (first[:, None, :] + (last - first)[:, None, :] * np.linspace(0, 1, n)[None, :, None]).reshape(-1, 3)
        for item in distractors:
            center = np.asarray(item['position_xyz_m'], float)
            height = float(item['size_m'][2])
            radius = float(item['footprint_radius_m'])
            delta = samples - center - np.array([0.0, 0.0, height / 2])
            angle = np.deg2rad(item.get('yaw_deg', 0.0))
            (c, s) = (np.cos(angle), np.sin(angle))
            local = np.column_stack([c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1], delta[:, 2]])
            distance = np.linalg.norm(np.maximum(np.abs(local) - np.asarray(item['size_m']) / 2, 0.0), axis=1)
            minimum = min(minimum, float(distance.min()) - LINK_RADIUS_M - 0.005)
        return minimum
    minimum = float('inf')
    for item in distractors:
        (a, b) = (first, last)
        if height_aware:
            top = float(item['position_xyz_m'][2]) + float(item['size_m'][2])
            (a, b) = low_segments(a, b, top + LINK_RADIUS_M + WORKSPACE_PADDING_M + 0.04)
            if not len(a):
                continue
        (a, b) = (a[:, :2], b[:, :2])
        delta = b - a
        denom = np.maximum(np.einsum('ij,ij->i', delta, delta), 1e-16)
        center = np.asarray(item['position_xyz_m'][:2], float)
        t = np.clip(((center - a) * delta).sum(1) / denom, 0.0, 1.0)
        distance = np.linalg.norm(a + delta * t[:, None] - center, axis=1).min()
        minimum = min(minimum, float(distance) - float(item['footprint_radius_m']) - LINK_RADIUS_M)
    return minimum
