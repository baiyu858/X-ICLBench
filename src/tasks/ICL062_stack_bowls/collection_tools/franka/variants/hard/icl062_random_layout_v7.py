"""Reproducible XY-only variants around immutable original ICL062 layouts."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random

POLICY = 'x5_clean_bounded_random_xy_v7'
REPAIR_IDS = {1, 24, 42, 44, 49}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def radius_for(ordinal):
    if ordinal < 1:
        raise ValueError('Variant ordinal must be positive')
    return .010 if ordinal <= 8 else .015 if ordinal <= 16 else .020


def bowls(layout):
    result = {o['label']: o for o in layout['Rigid']['bowl']}
    if set(result) != {'bowl0', 'bowl1', 'bowl2'}:
        raise ValueError('Expected the same three task bowls')
    return result


def variant(base, episode_id, ordinal, base_path, base_sha256):
    if episode_id not in REPAIR_IDS:
        raise ValueError('Only the five authorized repairs may change layout')
    radius = radius_for(ordinal)
    seed = int(hashlib.sha256(f'{POLICY}:{base_sha256}:{episode_id}:{ordinal}'.encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    original = bowls(base)
    for _ in range(256):
        result = copy.deepcopy(base)
        changed = bowls(result)
        offsets = {}
        for name, obj in changed.items():
            theta = rng.uniform(-math.pi, math.pi)
            distance = radius * math.sqrt(rng.uniform(.1225, 1.))
            dx, dy = distance * math.cos(theta), distance * math.sin(theta)
            obj['default_pos'][:2] = [original[name]['default_pos'][0] + dx,
                                      original[name]['default_pos'][1] + dy]
            obj['xlim'] = [obj['default_pos'][0]] * 2
            obj['ylim'] = [obj['default_pos'][1]] * 2
            offsets[name] = [dx, dy]
        names = sorted(original)
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        # Preserve the original clearances to within 5 mm; do not start bowls
        # overlapping just to search a different IK branch.
        if any(math.dist(changed[a]['default_pos'][:2], changed[b]['default_pos'][:2]) <
               max(.135, math.dist(original[a]['default_pos'][:2], original[b]['default_pos'][:2]) - .005)
               for a, b in pairs):
            continue
        meta = dict(policy=POLICY, original_x5_exact=False, episode_id=episode_id,
                    ordinal=ordinal, seed=seed, radius_m=radius,
                    original_layout=str(base_path), original_layout_sha256=base_sha256,
                    offsets_xy_m=offsets, changes='bowl XY only; original Z, rotation, scale and models preserved')
        result.setdefault('icl062_layout', {}).update(source_correspondence=POLICY,
                                                       layout_variant=meta)
        return result
    raise ValueError('No nonoverlapping bounded XY sample found')


def verify_variant(layout):
    meta = layout.get('icl062_layout', {}).get('layout_variant', {})
    if meta.get('policy') != POLICY or meta.get('episode_id') not in REPAIR_IDS:
        raise ValueError('Missing authorized bounded-variant provenance')
    path = Path(meta['original_layout'])
    if digest(path) != meta['original_layout_sha256']:
        raise ValueError('Original layout was modified')
    base = json.loads(path.read_text())
    expected = variant(base, meta['episode_id'], meta['ordinal'], path, meta['original_layout_sha256'])
    actual_bowls, expected_bowls = bowls(layout), bowls(expected)
    if meta != expected['icl062_layout']['layout_variant']:
        raise ValueError('Variant seed, radius or offsets differ from immutable provenance')
    for name, obj in actual_bowls.items():
        for key in ('category', 'category_idx', 'scale', 'default_ori', 'default_pos'):
            if obj.get(key) != expected_bowls[name].get(key):
                raise ValueError(f'{name}: unexpected change in {key}')
    return meta
