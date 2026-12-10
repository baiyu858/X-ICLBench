"""Deterministic multi-orientation packing; projections guide, masks decide.

The conservative XY exclusion regions, full scale and 4 cm clearance are kept.
Candidate yaw changes rotate only about world Z, retaining certified support.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation

def separated(boxes, other, clearance):
    gap = np.maximum(np.maximum(other[:2] - boxes[:, 2:], boxes[:, :2] - other[2:]), 0.0)
    return np.linalg.norm(gap, axis=1) >= clearance

def projected_boxes(boxes, height, z, camera):
    corners = np.asarray(list(product((0, 1), repeat=3)))
    lo = np.column_stack((boxes[:, :2], np.full(len(boxes), z)))
    hi = np.column_stack((boxes[:, 2:], np.full(len(boxes), z + height)))
    points = lo[:, None] + corners[None] * (hi - lo)[:, None]
    (w, x, y, qz) = camera.quaternion_wxyz
    local = (points - np.asarray(camera.position)) @ Rotation.from_quat([x, y, qz, w]).as_matrix()
    depth = -local[:, :, 2]
    u = 0.5 + local[:, :, 0] / depth * camera.focal_length_mm / camera.horizontal_aperture_mm
    v = 0.5 - local[:, :, 1] / depth * camera.focal_length_mm / camera.vertical_aperture_mm
    rects = np.column_stack((u.min(1), v.min(1), u.max(1), v.max(1)))
    valid = ((depth > camera.clipping_range_m[0]) & (depth < camera.clipping_range_m[1])).all(1)
    valid &= (rects[:, :2] >= 0.02).all(1) & (rects[:, 2:] <= 0.98).all(1)
    return (rects, valid)

def overlap_area(rects, other):
    return np.prod(np.maximum(0.0, np.minimum(rects[:, 2:], other[2:]) - np.maximum(rects[:, :2], other[:2])), axis=1)

def pack(items, *, bounds, regions, tabletop_z, camera, rng, clearance=0.04, restarts=96):
    """Optimize many distinct complete packings, never return a partial count."""
    (bounds, regions) = (np.asarray(bounds), np.asarray(regions))
    pools = []
    for item in items:
        size = np.asarray(item['size_m'])
        yaws = np.r_[item['yaw_deg'], np.arange(0.0, 360.0, 45.0), rng.uniform(-180, 180, 7)]
        yaws = np.repeat(yaws, 160)
        a = np.radians(yaws)
        half = np.column_stack((abs(np.cos(a)) * size[0] + abs(np.sin(a)) * size[1], abs(np.sin(a)) * size[0] + abs(np.cos(a)) * size[1])) / 2
        (low, high) = (bounds[:2] + half + clearance, bounds[2:] - half - clearance)
        fits = (high > low).all(1)
        if not fits.any():
            raise ValueError('Asset larger than actual table at required clearance')
        (half, low, high, yaws) = (half[fits], low[fits], high[fits], yaws[fits])
        centers = rng.uniform(low, high)
        boxes = np.column_stack((centers - half, centers + half))
        valid = np.ones(len(boxes), dtype=bool)
        for region in regions:
            valid &= separated(boxes, region, clearance)
        (boxes, centers, yaws) = (boxes[valid], centers[valid], yaws[valid])
        (rects, valid) = projected_boxes(boxes, size[2], tabletop_z, camera)
        (boxes, centers, yaws, rects) = (boxes[valid], centers[valid], yaws[valid], rects[valid])
        if not len(boxes):
            raise ValueError(f"No visible feasible candidate for {item['asset']['id']}")
        areas = np.prod(rects[:, 2:] - rects[:, :2], axis=1)
        pools.append(dict(boxes=boxes, centers=centers, yaws=yaws, rects=rects, areas=areas))
    (best, best_score, complete) = (None, -np.inf, 0)
    for restart in range(restarts):
        (selected, remaining) = ({}, set(range(len(items))))
        valid = [np.arange(len(p['boxes'])) for p in pools]
        while remaining:
            i = min(remaining, key=lambda k: len(valid[k]) * rng.uniform(0.7, 1.3))
            (indices, pool) = (valid[i], pools[i])
            if not len(indices):
                break
            score = pool['areas'][indices].copy()
            for (j, chosen) in selected.items():
                score -= 0.85 * overlap_area(pool['rects'][indices], pools[j]['rects'][chosen])
            score += rng.gumbel(size=len(score)) * (0.0005 + 0.003 * (restart % 8) / 7)
            chosen = int(indices[np.argmax(score)])
            selected[i] = chosen
            remaining.remove(i)
            for j in remaining:
                valid[j] = valid[j][separated(pools[j]['boxes'][valid[j]], pool['boxes'][chosen], clearance)]
                if not len(valid[j]):
                    break
            if any((not len(valid[j]) for j in remaining)):
                break
        if remaining:
            continue
        complete += 1
        score = sum((pools[i]['areas'][k] for (i, k) in selected.items()))
        for (i, k) in selected.items():
            for (j, l) in selected.items():
                if j < i:
                    score -= 0.85 * float(overlap_area(pools[i]['rects'][k:k + 1], pools[j]['rects'][l])[0])
        if score > best_score:
            (best, best_score) = (selected, score)
    if best is None:
        raise ValueError('Cannot pack fixed Hard count at full scale, 4cm clearance and complete head visibility')
    (placed, rectangles) = ([], [])
    for (i, item) in enumerate(items):
        (k, pool) = (best[i], pools[i])
        placed.append({**item, 'position_xyz_m': [*pool['centers'][k].tolist(), tabletop_z], 'yaw_deg': float(pool['yaws'][k])})
        rectangles.append(pool['rects'][k])
    return (placed, rectangles, dict(restarts=restarts, complete_packings=complete, projected_search_score=float(best_score), score_is_acceptance=False, candidate_counts=[len(p['boxes']) for p in pools]))
