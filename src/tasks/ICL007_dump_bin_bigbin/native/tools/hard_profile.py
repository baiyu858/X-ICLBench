"""Apply the shared native-table Hard scene to the ICL007 human reference."""
from pathlib import Path
import json
import math

import numpy as np

import shared_runtime.hard_scene as shared
from shared_runtime.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M
from shared_runtime.task_hard import (
    digest, head_rectangle, item_bounds, overlap_fraction, require_in_frame,
    sample_scene, scene_placement,
)
from scene_layout import ROOT

CATALOG = Path(shared.__file__).parent / 'assets/distractors/unified/catalog.json'
TRAIN = ('starfruit', 'mandarin', 'peach', 'pear', 'mango', 'pumpkin', 'onion',
         'potato', 'green_long_pepper', 'button_green', 'wood_block', 'strawberry',
         'lemon', 'xylophone', 'pink_clip')
EVAL = ('mandarin', 'peach', 'mango', 'pumpkin', 'onion', 'strawberry',
        'potato', 'xylophone', 'green_long_pepper', 'calculator', 'toy_car',
        'gamepad', 'mouse', 'rubiks_cube', 'scissors')


def align_clutter(plan, evidence, task_bounds, camera):
    """Move shared clutter toward distinct observed positions when there is clearance."""
    scale = np.array([.72, .88])
    origin_y = scene_origin_y()
    anchors = [np.asarray(row['xy_m']) * scale + [0., origin_y]
               for row in evidence['observations']]
    regions = [np.asarray(box) for box in plan['placement']['protected_regions']]
    table = np.asarray(plan['placement']['table_bounds_xy'])
    clearance = plan['config']['clearance_m']
    targets = [head_rectangle(*bound, camera) for bound in task_bounds]
    items = plan['distractors']
    available = set(range(len(anchors)))
    for item in items:
        xy = np.asarray(item['position_xyz_m'][:2])
        radius = item['footprint_radius_m']
        margin = radius + clearance
        others = [other for other in items if other is not item]
        projections = [head_rectangle(*item_bounds(other), camera) for other in others]
        for index in sorted(available, key=lambda i: math.dist(xy, anchors[i])):
            anchor = anchors[index]
            for fraction in (1., .8, .6):
                center = xy + fraction * (anchor - xy)
                if (np.any(center < table[:2] + margin) or np.any(center > table[2:] - margin)
                        or any(math.dist(center, np.clip(center, box[:2], box[2:])) <= margin
                               for box in regions)
                        or any(math.dist(center, other['position_xyz_m'][:2])
                               <= margin + other['footprint_radius_m'] for other in others)):
                    continue
                position = [*center.tolist(), item['position_xyz_m'][2]]
                candidate = {**item, 'position_xyz_m': position}
                rect = head_rectangle(*item_bounds(candidate), camera)
                try:
                    require_in_frame(rect, item['asset']['id'])
                except ValueError:
                    continue
                if (any(overlap_fraction(rect, target) > .12 for target in targets)
                        or any(overlap_fraction(rect, other) > .20 for other in projections)):
                    continue
                item.update(position_xyz_m=position, human_clutter_observation=index,
                            human_clutter_offset_m=math.dist(center, anchor))
                available.remove(index)
                break
            if 'human_clutter_observation' in item:
                break
    plan['human_clutter_reference'] = evidence
    plan['head_view_validation']['distractors'] = [
        dict(id=item['asset']['id'], normalized_image_bounds=head_rectangle(*item_bounds(item), camera).tolist())
        for item in items]
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = digest(plan)
    return plan


def scene_origin_y():
    from shared_runtime.camera_profile import (
        OFFICIAL_CAMERA_BACK_M, OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG,
        OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M,
    )

    return (OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M
            * math.tan(math.radians(OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG))
            - OFFICIAL_CAMERA_BACK_M)


def apply_profile(env, output, scene, *, clutter_retry=0):
    reference = scene['human_reference']
    index = reference['episode_index']
    placement, bounds, _ = scene_placement(env)
    if abs(placement['tabletop_z'] - OFFICIAL_TABLETOP_HEIGHT_M) > .002:
        raise ValueError(f'Unexpected native tabletop height: {placement["tabletop_z"]}')
    split = 'train' if index < 50 else 'eval'
    cfg = shared.HardSceneConfig(
        table_styles=(reference['table_style'],), distractor_count=(9, 11),
        distractor_asset_ids=TRAIN if split == 'train' else EVAL,
        clutter_split=split, distractor_scale=(.65, .85), clearance_m=.022,
        catalog_path=str(CATALOG))
    camera = env._official_scene_profile.camera
    seed = scene['seed'] + 1000 * clutter_retry
    evidence = json.loads((ROOT / 'layouts/human_hard_clutter.json').read_text())[scene['session_id']]

    def sampler(s, **kwargs):
        plan = sample_scene(s, task_bounds=bounds, camera=camera, **kwargs)
        return align_clutter(plan, evidence, bounds, camera)

    plan = shared.apply_hard_scene(
        env, output, seed, episode_index=index, batch_seed=71000, config=cfg,
        scene_sampler=sampler,
        preserve_failed_layer=True, **placement)
    scene.update(hard_scene=plan, dataset_split='hard', hard_episode_index=index,
                 hard_clutter_seed=seed)
