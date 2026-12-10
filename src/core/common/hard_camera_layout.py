"""Metric camera-aware packing with optional adaptive visual coverage."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import replace, asdict
from pathlib import Path
import json, hashlib
import numpy as np
from core.common.hard_workspace import rasterize_swept_regions, LINK_RADIUS_M, WORKSPACE_PADDING_M
from core.common.hard_scene import sample_hard_scene, _rng
from core.common.distractor_assets import load_distractor_catalog
POLICY = 'camera_visible_metric_v2'

class HeadCamera:

    def __init__(self, camera_to_world, fx, fy, width=640, height=480):
        self.world_to_camera = np.linalg.inv(np.asarray(camera_to_world, float))
        self.fx = fx
        self.fy = fy
        self.width = width
        self.height = height

    @classmethod
    def from_episode(cls, episode):
        from pxr import Usd, UsdGeom
        manager = episode.native_env.camera_manager
        index = manager.camera_names[0].index('cam_head')
        camera = manager.cameras[0][index]
        prim = episode.stage.GetPrimAtPath(camera.prim_path)
        usd = UsdGeom.Camera(prim)
        matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        (width, height) = episode.result['camera_profile']['resolution']
        f = float(usd.GetFocalLengthAttr().Get())
        obj = cls(matrix, width * f / float(usd.GetHorizontalApertureAttr().Get()), height * f / float(usd.GetVerticalApertureAttr().Get()), width, height)
        obj.prim_path = str(prim.GetPath())
        return obj

    def project(self, points):
        points = np.asarray(points, float)
        shape = points.shape[:-1]
        c = np.c_[points.reshape(-1, 3), np.ones(points.reshape(-1, 3).shape[0])] @ self.world_to_camera.T
        depth = -c[:, 2]
        u = self.width / 2 + self.fx * c[:, 0] / np.maximum(depth, 1e-09)
        v = self.height / 2 - self.fy * c[:, 1] / np.maximum(depth, 1e-09)
        return np.column_stack([u, v, depth]).reshape(*shape, 3)

    def boxes(self, centers, size, yaws):
        corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0.0, 1.0)]) * np.asarray(size)
        angle = np.deg2rad(yaws)
        (c, s) = (np.cos(angle), np.sin(angle))
        points = np.empty((len(centers), 8, 3))
        points[:, :, 0] = c[:, None] * corners[:, 0] - s[:, None] * corners[:, 1] + centers[:, None, 0]
        points[:, :, 1] = s[:, None] * corners[:, 0] + c[:, None] * corners[:, 1] + centers[:, None, 1]
        points[:, :, 2] = corners[:, 2] + centers[:, None, 2]
        pixels = self.project(points)
        boxes = np.c_[pixels[:, :, 0].min(1), pixels[:, :, 1].min(1), pixels[:, :, 0].max(1), pixels[:, :, 1].max(1)]
        return (boxes, pixels[:, :, 2].min(1))

    def record(self):
        return dict(camera_to_world=np.linalg.inv(self.world_to_camera).tolist(), fx=self.fx, fy=self.fy, resolution=[self.width, self.height], prim_path=getattr(self, 'prim_path', 'canonical_head'))

def _overlap(a, b):
    return np.maximum(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0) * np.maximum(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0)

class ReferenceWorkspace:
    """Conservative sampled 3D swept capsules, with a bounded sampling error."""

    def __init__(self, chains, bounds, tabletop_z, max_height):
        from scipy.spatial import cKDTree
        cells = []
        grid = 0.01
        self.error_m = 0.02
        for points in chains:
            for j in range(points.shape[1] - 1):
                (a, b) = (points[:, j, :3], points[:, j + 1, :3])
                count = max(2, int(np.ceil(np.linalg.norm(b - a, axis=1).max() / 0.015)) + 1)
                cloud = (a[:, None, :] + (b - a)[:, None, :] * np.linspace(0, 1, count)[None, :, None]).reshape(-1, 3)
                good = (cloud[:, 2] <= tabletop_z + max_height + 0.2) & (cloud[:, 2] >= tabletop_z - 0.2)
                cloud = cloud[good]
                if len(cloud):
                    cells.append(np.unique(np.rint(cloud / grid).astype(np.int32), axis=0))
        self.points = np.unique(np.concatenate(cells), axis=0).astype(float) * grid
        self.tree = cKDTree(self.points)

    def candidate_clearance(self, centers, size, radius, yaws=None):
        centers = np.asarray(centers, float)
        height = float(size[2])
        middle = centers.copy()
        middle[:, 2] += height / 2
        safety = LINK_RADIUS_M + 0.04 + WORKSPACE_PADDING_M + self.error_m
        reach = np.hypot(radius + safety, height / 2 + safety)
        neighborhoods = self.tree.query_ball_point(middle, reach)
        out = np.full(len(centers), np.inf)
        for (index, neighbors) in enumerate(neighborhoods):
            if not neighbors:
                continue
            p = self.points[neighbors] - middle[index]
            angle = np.deg2rad(0.0 if yaws is None else yaws[index])
            (c, s) = (np.cos(angle), np.sin(angle))
            local = np.column_stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]])
            distance = np.linalg.norm(np.maximum(np.abs(local) - np.asarray(size) / 2, 0), axis=1)
            out[index] = float(distance.min()) - LINK_RADIUS_M - self.error_m
        return out

def visible_sampler(camera, chains, targets, *, restarts=12, workspace=None, min_visual_coverage=None):
    if min_visual_coverage is not None and (not 0 < min_visual_coverage <= 1):
        raise ValueError('Visual coverage must be in (0, 1]')
    cache = {} if workspace is None else {'workspace': workspace}

    def sample(seed, *, episode_index, batch_seed, table_bounds_xy, tabletop_z, protected_regions, light_paths, config):
        if 'catalog' not in cache:
            cache['catalog'] = load_distractor_catalog(config.catalog_path)
        catalog = cache['catalog']
        eligible = [a for a in catalog['assets'] if a['id'] in config.distractor_asset_ids]
        rng = _rng(seed, 'distractors')
        count = int(rng.integers(*[config.distractor_count[0], config.distractor_count[1] + 1]))
        if min_visual_coverage is not None:
            count = len(eligible)
        selection = rng.choice(len(eligible), count, replace=False)
        specs = []
        for index in selection:
            asset = eligible[int(index)]
            scale = float(rng.uniform(*config.distractor_scale))
            size = np.asarray(asset['size_m']) * scale
            radius = float(np.linalg.norm(size[:2]) / 2)
            spec = dict(asset=asset, scale=scale, size_m=size.tolist(), footprint_radius_m=radius)
            specs.append(spec)
        if 'workspace' not in cache:
            cache['workspace'] = ReferenceWorkspace(chains, table_bounds_xy, tabletop_z, max((a['size_m'][2] for a in eligible)) * config.distractor_scale[1])
        workspace = cache['workspace']
        sample.workspace = workspace
        specs.sort(key=lambda a: a['footprint_radius_m'] + float(a['size_m'][2]), reverse=True)
        position_rng = _rng(seed, 't14_visible_metric_v2')
        bounds = np.asarray(table_bounds_xy, float)
        best = None
        failures = []
        for restart in range(restarts):
            focus = np.array([camera.width * (0.5 + position_rng.uniform(-0.12, 0.12)), camera.height * (0.4 + position_rng.uniform(-0.08, 0.08))])
            placed = []
            boxes = []
            failed = False
            for spec in specs:
                radius = spec['footprint_radius_m']
                margin = radius + config.clearance_m
                (lo, hi) = (bounds[:2] + config.clearance_m, bounds[2:] - config.clearance_m)
                if np.any(lo >= hi):
                    failed = True
                    break
                centers = np.c_[position_rng.uniform(lo, hi, (config.max_placement_attempts, 2)), np.full(config.max_placement_attempts, tabletop_z)]
                yaws = position_rng.uniform(-180, 180, len(centers))
                (projected, depth) = camera.boxes(centers, spec['size_m'], yaws)
                valid = (depth > 0.03) & (projected[:, 0] >= 12) & (projected[:, 1] >= 12) & (projected[:, 2] <= camera.width - 12) & (projected[:, 3] <= camera.height - 12)
                width = projected[:, 2] - projected[:, 0]
                height = projected[:, 3] - projected[:, 1]
                areas = width * height
                valid &= (np.minimum(width, height) >= 18) & (np.maximum(width, height) >= 45)
                if len(targets):
                    valid &= ~np.any(_overlap(projected, targets) > 0, axis=1)
                angle = np.deg2rad(yaws)
                half = np.asarray(spec['size_m'][:2]) / 2
                aabb_half = np.column_stack([np.abs(np.cos(angle)) * half[0] + np.abs(np.sin(angle)) * half[1], np.abs(np.sin(angle)) * half[0] + np.abs(np.cos(angle)) * half[1]])
                if min_visual_coverage is not None:
                    conservative_size = np.c_[2 * aabb_half, np.full(len(centers), spec['size_m'][2])]
                    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0.0, 1.0)])
                    pixels = camera.project(centers[:, None, :] + corners[None, :, :] * conservative_size[:, None, :])
                    valid &= (pixels[:, :, 2].min(1) > 0.03) & (pixels[:, :, 0].min(1) >= 12) & (pixels[:, :, 1].min(1) >= 12) & (pixels[:, :, 0].max(1) <= camera.width - 12) & (pixels[:, :, 1].max(1) <= camera.height - 12)
                valid &= np.all(centers[:, :2] - aabb_half >= bounds[:2] + config.clearance_m, axis=1) & np.all(centers[:, :2] + aabb_half <= bounds[2:] - config.clearance_m, axis=1)
                for box in protected_regions:
                    gap = np.maximum(np.maximum(np.asarray(box[:2]) - (centers[:, :2] + aabb_half), centers[:, :2] - aabb_half - np.asarray(box[2:])), 0.0)
                    valid &= np.linalg.norm(gap, axis=1) > config.clearance_m
                possible = np.flatnonzero(valid)
                if len(possible):
                    clear = workspace.candidate_clearance(centers[possible], spec['size_m'], radius, yaws[possible])
                    valid[possible] &= clear >= config.clearance_m + WORKSPACE_PADDING_M
                for other in placed:
                    old_angle = np.deg2rad(other['yaw_deg'])
                    old_half = np.asarray(other['size_m'][:2]) / 2
                    axes = np.stack([np.column_stack([np.cos(angle), np.sin(angle)]), np.column_stack([-np.sin(angle), np.cos(angle)]), np.tile([np.cos(old_angle), np.sin(old_angle)], (len(angle), 1)), np.tile([-np.sin(old_angle), np.cos(old_angle)], (len(angle), 1))], axis=1)
                    candidate_u = np.column_stack([np.cos(angle), np.sin(angle)])
                    candidate_v = np.column_stack([-np.sin(angle), np.cos(angle)])
                    extent = half[0] * np.abs((axes * candidate_u[:, None, :]).sum(2)) + half[1] * np.abs((axes * candidate_v[:, None, :]).sum(2))
                    extent += old_half[0] * np.abs(axes @ np.array([np.cos(old_angle), np.sin(old_angle)])) + old_half[1] * np.abs(axes @ np.array([-np.sin(old_angle), np.cos(old_angle)]))
                    distance = np.abs((axes * (centers[:, :2] - other['position_xyz_m'][:2])[:, None, :]).sum(2))
                    valid &= np.any(distance - extent > config.clearance_m, axis=1)
                if boxes:
                    overlaps = _overlap(projected, np.asarray(boxes))
                    other_areas = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes])
                    valid &= np.all(overlaps <= 0.3 * np.minimum(areas[:, None], other_areas[None, :]), axis=1)
                indices = np.flatnonzero(valid)
                if not len(indices):
                    failures.append(dict(asset=spec['asset']['id'], placed=len(placed), frame_candidates=int(np.count_nonzero((depth > 0.03) & (projected[:, 0] >= 12) & (projected[:, 1] >= 12) & (projected[:, 2] <= camera.width - 12) & (projected[:, 3] <= camera.height - 12)))))
                    if min_visual_coverage is not None:
                        continue
                    failed = True
                    break
                center = (projected[:, :2] + projected[:, 2:]) / 2
                scores = areas * 0.002 - np.linalg.norm(center - focus, axis=1) * 0.025
                if boxes:
                    old = np.asarray(boxes)
                    dx = np.maximum(np.maximum(old[None, :, 0] - projected[:, None, 2], projected[:, None, 0] - old[None, :, 2]), 0)
                    dy = np.maximum(np.maximum(old[None, :, 1] - projected[:, None, 3], projected[:, None, 1] - old[None, :, 3]), 0)
                    gap = np.hypot(dx, dy).min(1)
                    scores -= np.abs(gap - 15) * 0.1
                chosen = int(indices[np.argmax(scores[indices])])
                placed.append(dict(spec, position_xyz_m=centers[chosen].tolist(), yaw_deg=float(yaws[chosen]), head_bbox_px=projected[chosen].tolist()))
                boxes.append(projected[chosen].tolist())
                if min_visual_coverage is not None:
                    mask = np.zeros((camera.height, camera.width), bool)
                    for b in boxes:
                        mask[int(b[1]):int(np.ceil(b[3])), int(b[0]):int(np.ceil(b[2]))] = True
                    if mask.mean() >= max(0.25, min_visual_coverage):
                        break
            if failed or not placed:
                continue
            occupied = np.zeros((camera.height, camera.width), bool)
            for b in boxes:
                occupied[int(b[1]):int(np.ceil(b[3])), int(b[0]):int(np.ceil(b[2]))] = True
            coverage = float(occupied.mean())
            if min_visual_coverage is not None and coverage < min_visual_coverage:
                continue
            center = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes])
            spread = float(np.linalg.norm(center - center.mean(0), axis=1).mean())
            score = coverage - spread * 5e-05
            if best is None or score > best[0]:
                best = (score, placed, coverage, restart)
        if best is None:
            requirement = f'{count}-object' if min_visual_coverage is None else f'visual coverage >= {min_visual_coverage:.0%}'
            raise ValueError(f'No fully visible {requirement} metric layout outside the arm workspace; {failures[-4:]}')
        base = sample_hard_scene(seed, episode_index=episode_index, batch_seed=batch_seed, table_bounds_xy=table_bounds_xy, tabletop_z=tabletop_z, protected_regions=protected_regions, light_paths=light_paths, config=replace(config, distractor_count=(0, 0)))
        base.update(config=asdict(config), distractors=best[1], catalog={k: catalog[k] for k in ('path', 'sha256', 'schema_version')}, placement_policy=POLICY, visual_layout=dict(head_camera=camera.record(), frame_margin_px=12, all_objects_fully_in_head_frame=True, task_boxes_px=targets.tolist(), projected_bbox_union_fraction=best[2], packing_restart=best[3], source_metric_sizes_preserved=True, workspace_height_aware=True, footprint_test='oriented_bbox_4cm_v1'), swept_workspace=dict(model='reference_3d_capsules_v2', point_count=len(workspace.points), sampling_error_m=workspace.error_m, link_radius_m=LINK_RADIUS_M, additional_padding_m=WORKSPACE_PADDING_M))
        if min_visual_coverage is not None:
            base['visual_layout'].update(quantity_policy='adaptive_visual_coverage_v1', minimum_coverage_fraction=min_visual_coverage)
        base.pop('plan_sha256', None)
        base['plan_sha256'] = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
        return base
    return sample
