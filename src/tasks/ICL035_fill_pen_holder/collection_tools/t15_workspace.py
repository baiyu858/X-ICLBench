"""Bounded, explicit workspace translations of frozen human T15 scenes."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import math
MAX_SHIFT_M = 0.18

def adapt_scene(original, variant):
    if isinstance(variant, bool) or variant not in range(4):
        raise ValueError('Workspace variant must be 0..3')
    scene = copy.deepcopy(original)
    objects = [o for group in scene['Rigid'].values() for o in group]
    if len(objects) != 2 or {o['label'] for o in objects} != {'target0', 'pen_holder'}:
        raise ValueError('Expected one pen and one holder')
    dy = (-0.08, -0.12, -0.16, -0.12)[variant]
    dy = max(dy, -0.3 - min((o['default_pos'][1] for o in objects)))
    dx = 0.0
    if variant == 3:
        center = sum((o['default_pos'][0] for o in objects)) / 2
        target = 0.14 if center >= 0 else -0.14
        dx = max(-0.08, min(0.08, target - center))
    distance = math.hypot(dx, dy)
    if distance > MAX_SHIFT_M:
        dx *= MAX_SHIFT_M / distance
        dy *= MAX_SHIFT_M / distance
    changes = []
    for obj in objects:
        before = list(obj['default_pos'])
        after = [before[0] + dx, before[1] + dy, before[2]]
        if not (-0.6 <= after[0] <= 0.6 and -0.3 <= after[1] <= 0.4):
            raise ValueError('Adjusted object center outside allowed tabletop work area')
        obj['default_pos'] = after
        changes.append(dict(label=obj['label'], before_m=before, after_m=after, xy_displacement_m=math.hypot(dx, dy)))
    return (scene, dict(mode='human_workspace_translation_v1', variant=variant, translation_xy_m=[dx, dy], maximum_allowed_shift_m=MAX_SHIFT_M, rigid_pair_translation=True, original_pose_orientation_and_scale_preserved=True, original_layout_preserved=True, planning_verified=False, physical_success=False, changes=changes))
