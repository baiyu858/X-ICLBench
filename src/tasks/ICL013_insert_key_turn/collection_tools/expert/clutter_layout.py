"""T13 rectangular-footprint packing with image-space candidate ranking.

Image rectangles are proposal heuristics only. Actual rendered masks, exact
support, runtime robot clearance and task execution still decide acceptance.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict, replace
import hashlib, json
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.distractor_assets import asset_allowed_in_split
from core.common.hard_scene import sample_hard_scene
from core.common.task_hard import head_rectangle, require_in_frame, digest
from . import unified_assets
VERSION = 't13_visible_silhouette_real_scale_v6'
CLUTTER_GAP_M = 0.015
CLUTTER_IMAGE_OVERLAP = 0.35

def family(name):
    if 'bottle' in name or name in ('shampoo', 'perfume_bottle', 'milk_carton'):
        return 'bottle'
    for prefix in ('square_block', 'building_block', 'button', 'plate', 'bowl'):
        if name.startswith(prefix):
            return prefix
    return name

def box_clearance(a, b):
    """Euclidean gap between conservative XY boxes; zero means touching."""
    a = np.asarray(a)
    b = np.asarray(b)
    return np.linalg.norm(np.maximum(0.0, np.maximum(b[..., :2] - a[..., 2:], a[..., :2] - b[..., 2:])), axis=-1)

def project_boxes(low, high, camera):
    """Project N world boxes together; invalid/behind-camera rows are rejected."""
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    points = low[:, None, :] + corners[None, :, :] * (high - low)[:, None, :]
    q = camera.quaternion_wxyz
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    local = (points - np.asarray(camera.position)) @ rot
    depth = -local[:, :, 2]
    safe = np.maximum(depth, 1e-12)
    u = 0.5 + local[:, :, 0] / safe * camera.focal_length_mm / camera.horizontal_aperture_mm
    v = 0.5 - local[:, :, 1] / safe * camera.focal_length_mm / camera.vertical_aperture_mm
    rect = np.column_stack([u.min(1), v.min(1), u.max(1), v.max(1)])
    valid = (depth.min(1) > camera.clipping_range_m[0]) & (depth.max(1) < camera.clipping_range_m[1])
    valid &= (rect[:, :2] >= 0.02).all(1) & (rect[:, 2:] <= 0.98).all(1)
    return (rect, valid)

def overlaps(rect, other):
    rect = np.asarray(rect)
    other = np.asarray(other)
    intersection = np.prod(np.maximum(0.0, np.minimum(rect[:, 2:], other[2:]) - np.maximum(rect[:, :2], other[:2])), axis=1)
    area = np.prod(rect[:, 2:] - rect[:, :2], axis=1)
    return intersection / np.maximum(1e-12, np.minimum(area, np.prod(other[2:] - other[:2])))

def coverage_proxy(rectangles, table_rect, weights=None):
    """Union on a proposal grid; never reported as rendered coverage."""
    (xx, yy) = np.meshgrid(np.linspace(table_rect[0], table_rect[2], 64), np.linspace(table_rect[1], table_rect[3], 48))
    covered = np.zeros(xx.shape, float)
    for (r, w) in zip(rectangles, weights if weights is not None else [1.0] * len(rectangles)):
        inside = (xx >= r[0]) & (xx <= r[2]) & (yy >= r[1]) & (yy <= r[3])
        covered = np.maximum(covered, inside * float(w))
    return float(covered.mean())

def select_assets(assets, count, rng, appearance_counts=None, *, area_power=0.5):
    """Use the full eligible pool; favor useful area and underrepresented families."""
    appearance_counts = appearance_counts or {}
    selected = []
    used_families = {}
    candidates = list(assets)
    while len(selected) < count:
        eligible = [a for a in candidates if used_families.get(family(a['id']), 0) < (1 if family(a['id']) in ('bottle', 'headphones') else 2)]
        if not eligible:
            raise ValueError('Cannot assemble diverse eligible clutter')
        weights = np.asarray([(np.prod(a['size_m'][:2]) * a.get('proposal_silhouette_mean', 1.0)) ** area_power / np.sqrt(1 + appearance_counts.get(a['id'], 0)) for a in eligible])
        weights /= weights.sum()
        a = eligible[int(rng.choice(len(eligible), p=weights))]
        selected.append(a)
        candidates = [b for b in candidates if b['id'] != a['id']]
        f = family(a['id'])
        used_families[f] = used_families.get(f, 0) + 1
    return sorted(selected, key=lambda a: np.prod(a['size_m'][:2]), reverse=True)

@lru_cache(maxsize=1)
def silhouette_profiles():
    p = Path(__file__).resolve().parents[2] / 'assets/clutter_silhouette_profiles.json'
    data = _public_loads(p.read_text())
    if data['catalog_sha256'] != unified_assets.PIN:
        raise ValueError('Clutter silhouette profile catalog changed')
    return data['assets']

def sample(seed, *, task_bounds, camera, appearance_counts=None, **kwargs):
    config = kwargs['config']
    bounds = np.asarray(kwargs['table_bounds_xy'], float)
    z = float(kwargs['tabletop_z'])
    protected = [np.asarray(r) for r in kwargs['protected_regions']]
    targets = [head_rectangle(*b, camera) for b in task_bounds]
    for (i, r) in enumerate(targets):
        require_in_frame(r, f'task_{i}')
    c = unified_assets.catalog()
    assets = [a for a in c['assets'] if a['id'] in config.distractor_asset_ids and asset_allowed_in_split(a, config.clutter_split)]
    assets = [a for a in assets if np.all(np.asarray(a['size_m'][:2]) + 2 * config.clearance_m < bounds[2:] - bounds[:2])]
    profiles = silhouette_profiles()
    assets = [{**a, 'proposal_silhouette_mean': profiles[a['id']]['mean']} for a in assets]
    for a in assets:
        if profiles[a['id']]['sha256'] != a['sha256']:
            raise ValueError('Changed silhouette asset: ' + a['id'])
    rng = np.random.default_rng(int(hashlib.sha256(f'{seed}:{VERSION}'.encode()).hexdigest()[:16], 16))
    table_rect = np.clip(head_rectangle(np.r_[bounds[:2], z], np.r_[bounds[2:], z + 0.001], camera), 0.0, 1.0)
    best = None
    best_score = -1.0
    evaluated = 0
    for asset_set in range(24):
        chosen = select_assets(assets, config.distractor_count[1], rng, appearance_counts, area_power=1.25 if asset_set < 4 else 2.0 if asset_set < 10 else 3.0)
        for arrangement in range(6):
            placed = []
            boxes = []
            rectangles = []
            silhouettes = []
            fallback = [a for a in assets if a['id'] not in {x['id'] for x in chosen}]
            rng.shuffle(fallback)
            for a in chosen + fallback:
                if len(placed) == config.distractor_count[1]:
                    break
                f = family(a['id'])
                cap = 1 if f in ('bottle', 'headphones') else 2
                if sum((family(x['asset']['id']) == f for x in placed)) >= cap:
                    continue
                size = np.asarray(a['size_m'])
                yaw = rng.uniform(-180, 180, 512)
                yaw[:256] = rng.integers(-2, 2, 256) * 90 + rng.uniform(-8, 8, 256)
                theta = np.radians(yaw)
                half = np.column_stack([(abs(np.cos(theta)) * size[0] + abs(np.sin(theta)) * size[1]) / 2, (abs(np.sin(theta)) * size[0] + abs(np.cos(theta)) * size[1]) / 2])
                lo = bounds[:2] + half + config.clearance_m
                hi = bounds[2:] - half - config.clearance_m
                valid = (hi > lo).all(1)
                centers = lo + rng.random(lo.shape) * np.maximum(0, hi - lo)
                xy = np.column_stack([centers - half, centers + half])
                for other in protected:
                    valid &= box_clearance(xy, other) > config.clearance_m
                for other in boxes:
                    valid &= box_clearance(xy, other) > CLUTTER_GAP_M
                low = np.column_stack([xy[:, :2], np.full(512, z)])
                high = np.column_stack([xy[:, 2:], np.full(512, z + size[2])])
                (rect, view_ok) = project_boxes(low, high, camera)
                valid &= view_ok
                yaw_index = np.rint(yaw % 180 / 45).astype(int) % 4
                fill = np.asarray(profiles[a['id']]['silhouette_to_world_aabb_area'])[yaw_index]
                for other in targets:
                    valid &= overlaps(rect, other) <= 0.12
                for other in rectangles:
                    valid &= overlaps(rect, other) <= CLUTTER_IMAGE_OVERLAP
                candidates = np.flatnonzero(valid)
                if not len(candidates):
                    continue
                scored = []
                for index in candidates[:48]:
                    rs = rectangles + [rect[index]]
                    proxy = coverage_proxy(rs, table_rect, silhouettes + [fill[index]])
                    centers_uv = np.asarray([(r[:2] + r[2:]) / 2 for r in rs])
                    spread = np.unique(np.minimum([3, 2], np.maximum(0, (centers_uv * [4, 3]).astype(int))), axis=0).shape[0]
                    scored.append((proxy + 0.002 * spread, int(index)))
                if arrangement % 3 == 1:
                    ranked = sorted(scored, reverse=True)
                    index = ranked[int(rng.integers(min(12, len(ranked))))][1]
                elif arrangement % 3 == 2:

                    def frontier(entry):
                        idx = entry[1]
                        gap = min([float(box_clearance(xy[idx], b)) for b in boxes] or [0.0])
                        return entry[0] - 0.04 * gap
                    (_, index) = max(scored, key=frontier)
                else:
                    (_, index) = max(scored)
                item = dict(asset=a, scale=1.0, size_m=size.tolist(), position_xyz_m=[*centers[index].tolist(), z], yaw_deg=float(yaw[index]), footprint_radius_m=float(np.linalg.norm(size[:2]) / 2))
                placed.append(item)
                boxes.append(xy[index])
                rectangles.append(rect[index])
                silhouettes.append(fill[index])
            evaluated += 1
            if len(placed) != config.distractor_count[1]:
                continue
            score = coverage_proxy(rectangles, table_rect, silhouettes)
            if score > best_score:
                best_score = score
                best = (placed, rectangles)
        if best_score >= 0.24:
            break
    if best is None:
        raise ValueError('No rectangular-footprint layout fits task corridors and head view')
    (placed, rectangles) = best
    template = sample_hard_scene(seed, **{**kwargs, 'config': replace(config, distractor_count=(0, 0))})
    template.update(config=asdict(config), catalog={k: c[k] for k in ('path', 'sha256', 'schema_version')}, distractors=placed, layout_generation=dict(policy=VERSION, candidate_arrangements=evaluated, packing_strategies=['coverage_first', 'randomized_top12', 'compact_frontier'], proposal_silhouette_weighted_coverage=best_score, proposal_is_not_rendered_acceptance=True, full_eligible_asset_count=len(assets), sampled_asset_ids=[p['asset']['id'] for p in placed], clearance_m=config.clearance_m, clutter_gap_m=CLUTTER_GAP_M, clutter_proposal_image_overlap=CLUTTER_IMAGE_OVERLAP, compact_policy_reason='User requested slightly closer clutter; task/robot exclusions and rendered acceptance unchanged', appearance_counts_used=appearance_counts or {}, frequency_weight='inverse_square_root', selection_area_power_range=[1.25, 3.0], asset_scale_policy='published_metric_size_fixed_1.0', score_method='clipped_head_view_mesh_silhouette_weighted_rectangles', silhouette_profile_catalog_sha256=unified_assets.PIN))
    template['plan_sha256'] = digest(template)
    return template
