"""Broad clutter objects; geometry guides candidates, real RGB admits them."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import replace, asdict
import json
import numpy as np
from .rectangle_packing import sample_rectangular_scene as sample_scene
from .interface import LIMITS, require_family_diversity, digest
from .mesh_projection import silhouette_pixels
from core.common.distractor_assets import load_distractor_catalog

def sample_density_scene(seed, *, task_bounds, camera, config, **kwargs):
    catalog = load_distractor_catalog(config.catalog_path)
    best_pixels = 0
    count = int(np.random.default_rng(seed).integers(LIMITS.min_count, LIMITS.max_count + 1))
    fixed = replace(config, distractor_count=(count, count))
    rejections = []
    for variant in range(256):
        if variant % 16 == 0:
            print(f'[ICL038 PACK] variant={variant} best_mesh_pixels={best_pixels}', flush=True)
        clutter_seed = int((seed + variant * 1000033) % 2 ** 32)
        try:
            options = {**kwargs, 'config': fixed, 'verified_catalog': catalog, 'task_image_margin': 0.005, 'require_both_image_halves': False, 'minimum_projection_cells': 6}
            plan = sample_scene(clutter_seed, task_bounds=task_bounds, camera=camera, **options)
            require_family_diversity(plan['distractors'])
            area = sum((float(np.prod(np.asarray(row['normalized_image_bounds'])[2:] - np.asarray(row['normalized_image_bounds'])[:2])) for row in plan['head_view_validation']['distractors']))
            if area < 0.1:
                rejections.append('projected candidate area too small')
                continue
            pixels = silhouette_pixels(plan['distractors'], camera)
            best_pixels = max(best_pixels, pixels)
            if pixels < 18500:
                rejections.append('source mesh silhouette guide below18500pixels')
                continue
            plan['source_mesh_silhouette_pixels_guide_only'] = pixels
            plan.update(task_seed=int(seed), clutter_seed=clutter_seed, clutter_density_candidate_variant=variant, projected_bbox_area_for_selection_only=area, config=_public_loads(json.dumps(asdict(config))))
            plan.pop('plan_sha256', None)
            plan['plan_sha256'] = digest(plan)
            return plan
        except ValueError as exc:
            rejections.append(str(exc)[:200])
    raise ValueError('No dense clutter candidate fits the current large task: ' + str(rejections[-3:]))
