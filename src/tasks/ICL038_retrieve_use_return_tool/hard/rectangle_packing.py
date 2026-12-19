"""Conservative rotated AABB packing with vectorized world and image tests."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.hard_scene import sample_hard_scene
from core.common.task_hard import head_rectangle, require_in_frame, overlap_fraction

def sample_rectangular_scene(seed, *, task_bounds, camera, config, robot_bounds=(), verified_catalog=None, **kwargs):
    bounds = np.asarray(kwargs['table_bounds_xy'])
    regions = [np.asarray(r) for r in kwargs['protected_regions']]
    rc = Rotation.from_quat(np.roll(np.asarray(camera.quaternion_wxyz), -1)).as_matrix()
    cabinet, board = (head_rectangle(*box, camera) for box in task_bounds)
    # Keep the fixed cabinet's visible extent for the image overlap test.
    cabinet = np.clip(cabinet, 0.0, 1.0)
    if np.any(cabinet[2:] <= cabinet[:2]):
        raise ValueError('Cabinet is outside the main camera')
    require_in_frame(board, 'board', margin=0.005)
    targets = (cabinet, board)
    options = {k: v for (k, v) in kwargs.items() if k not in ('task_image_margin', 'require_both_image_halves', 'minimum_projection_cells')}
    draft = sample_hard_scene(seed, verified_catalog=verified_catalog, **{**options, 'config': config, 'table_bounds_xy': [-3.0, -3.0, 3.0, 3.0], 'protected_regions': [[-0.01, -0.01, 0.01, 0.01]]})
    rng = np.random.default_rng(int(hashlib.sha256(f'{seed}:icl038_rectangle_v1'.encode()).hexdigest()[:16], 16))
    items = sorted(draft['distractors'], key=lambda x: np.prod(x['size_m'][:2]), reverse=True)
    best = 0
    z = float(kwargs['tabletop_z'])

    def image_rects(centers, half, height):
        offsets = np.array([[x, y, h] for x in (-half[0], half[0]) for y in (-half[1], half[1]) for h in (0, height)])
        world = np.concatenate([centers, np.full((len(centers), 1), z)], axis=1)[:, None, :] + offsets
        local = (world - np.asarray(camera.position)) @ rc
        depth = -local[:, :, 2]
        valid = np.all((depth > camera.clipping_range_m[0]) & (depth < camera.clipping_range_m[1]), axis=1)
        depth = np.maximum(depth, 1e-06)
        uv = np.stack((0.5 + local[:, :, 0] / depth * camera.focal_length_mm / camera.horizontal_aperture_mm, 0.5 - local[:, :, 1] / depth * camera.focal_length_mm / camera.vertical_aperture_mm), axis=-1)
        rect = np.concatenate([uv.min(1), uv.max(1)], axis=1)
        valid &= np.all(rect[:, :2] >= 0.025, axis=1) & np.all(rect[:, 2:] <= 0.975, axis=1)
        return (rect, valid)
    sweep_masks = {}
    for arrangement in range(72):
        placed = []
        rectangles = []
        boxes = []
        for item in items:
            found = False
            for turn in range(8):
                size = np.asarray(item['size_m'])
                ratio = max(size[:2]) / min(size[:2])
                yaw = float(rng.choice([0, 90, 180, 270]) + rng.uniform(-8, 8)) if ratio > 1.5 else float(rng.uniform(-180, 180))
                angle = np.radians(yaw)
                (c, s) = (abs(np.cos(angle)), abs(np.sin(angle)))
                half = np.array([c * size[0] + s * size[1], s * size[0] + c * size[1]]) / 2
                (low, high) = (bounds[:2] + half + config.clearance_m, bounds[2:] - half - config.clearance_m)
                if np.any(low >= high):
                    continue
                centers = rng.uniform(low, high, (1200, 2))
                valid = np.ones(len(centers), bool)
                for box in regions + boxes:
                    valid &= ~np.all((centers + half + config.clearance_m > box[:2]) & (centers - half - config.clearance_m < box[2:]), axis=1)
                key = round(float(size[2]), 6)
                if key not in sweep_masks:
                    shape = np.ceil((bounds[2:] - bounds[:2]) / 0.005).astype(int) + 2
                    mask = np.zeros(tuple(shape), np.int32)
                    for (rlo, rhi) in robot_bounds:
                        rlo = np.asarray(rlo)
                        rhi = np.asarray(rhi)
                        if min(z + size[2], rhi[2] + 0.008) - max(z, rlo[2] - 0.008) <= 0:
                            continue
                        a = np.maximum(0, np.floor((rlo[:2] - 0.008 - bounds[:2]) / 0.005).astype(int))
                        b = np.minimum(shape, np.ceil((rhi[:2] + 0.008 - bounds[:2]) / 0.005).astype(int) + 1)
                        if np.all(b > a):
                            mask[a[0]:b[0], a[1]:b[1]] = 1
                    sweep_masks[key] = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
                integral = sweep_masks[key]
                a = np.maximum(0, np.floor((centers - half - bounds[:2]) / 0.005).astype(int))
                b = np.minimum(np.array(integral.shape) - 1, np.ceil((centers + half - bounds[:2]) / 0.005).astype(int) + 1)
                valid &= integral[b[:, 0], b[:, 1]] - integral[a[:, 0], b[:, 1]] - integral[b[:, 0], a[:, 1]] + integral[a[:, 0], a[:, 1]] == 0
                indexes = np.flatnonzero(valid)
                if not len(indexes):
                    continue
                (candidate_rects, visible) = image_rects(centers[indexes], half, size[2])
                areas = np.prod(np.maximum(0, candidate_rects[:, 2:] - candidate_rects[:, :2]), axis=1)
                for (r, threshold) in [(x, 0.12) for x in targets] + [(x, 0.15) for x in rectangles]:
                    intersection = np.prod(np.maximum(0, np.minimum(candidate_rects[:, 2:], r[2:]) - np.maximum(candidate_rects[:, :2], r[:2])), axis=1)
                    visible &= intersection / np.maximum(1e-12, np.minimum(areas, np.prod(r[2:] - r[:2]))) <= threshold
                choices = np.flatnonzero(visible)
                if not len(choices):
                    continue
                choice = int(choices[0])
                center = centers[indexes[choice]]
                rect = candidate_rects[choice]
                candidate = {**item, 'yaw_deg': yaw, 'position_xyz_m': [*center.tolist(), z]}
                placed.append(candidate)
                rectangles.append(rect)
                boxes.append(np.r_[center - half, center + half])
                found = True
                break
            if not found:
                break
        best = max(best, len(placed))
        if len(placed) != len(items):
            continue
        occupied = set()
        for rect in rectangles:
            for gx in range(4):
                for gy in range(3):
                    if overlap_fraction(rect, np.array([gx / 4, gy / 3, (gx + 1) / 4, (gy + 1) / 3])) > 0.05:
                        occupied.add((gx, gy))
        if len(occupied) < 6:
            continue
        draft.update(distractors=placed, config=asdict(config), placement_policy='icl038_rotated_visible_AABB_vectorized_v9', head_view_validation={'method': 'complete_projected_AABBs', 'task_image_margin': 0.005, 'clutter_image_margin': 0.025, 'distractors': [{'id': p['asset']['id'], 'normalized_image_bounds': r.tolist()} for (p, r) in zip(placed, rectangles)]})
        draft['placement'].update(table_bounds_xy=bounds.tolist(), protected_regions=[r.tolist() for r in regions])
        return draft
    raise ValueError(f'Cannot rectangle-pack fixed clutter count: best={best}/{len(items)}')
