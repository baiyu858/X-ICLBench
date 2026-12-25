"""Balanced front/back clutter using the shared sampler's assets and appearances."""
import hashlib
import json
import numpy as np

VERSION = 'icl030_clutter_half_source_final'


def object_box(item):
    lo, hi = np.asarray(item['low_m'][:2]), np.asarray(item['high_m'][:2])
    w, _, _, z = item['quaternion_wxyz']
    rotation = np.array([[1-2*z*z, -2*w*z], [2*w*z, 1-2*z*z]])
    corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    points = corners @ rotation.T + np.asarray(item['position_m'][:2])
    return np.r_[points.min(axis=0), points.max(axis=0)].tolist()


def placement_for_manifest(manifest):
    # Keep bases and the front console clear, rather than banning the whole front half.
    regions = [[-.70, -.60, -.35, -.42], [.35, -.60, .70, -.42],
               [-.20, -.60, .20, -.54]]
    containers = []
    for item in manifest['objects']:
        box = np.asarray(object_box(item))
        if item['role'] == 'container':
            containers.append(box)
        padding = .012 if item['role'] == 'container' else .018
        regions.append((box + [-padding, -padding, padding, padding]).tolist())
    if len(containers) != 3:
        raise ValueError('Expected three native containers')
    return dict(table_bounds_xy=[-.69, -.59, .69, .49], tabletop_z=.765,
                protected_regions=regions), dict(
                    front_edge_y=min(b[1] for b in containers)-.02,
                    back_edge_y=max(b[3] for b in containers)+.02)


def distribution(plan, edges):
    front, back, visible = [], [], []
    for item in plan['distractors']:
        x, y = item['position_xyz_m'][:2]
        radius = item['footprint_radius_m']
        name = item['asset']['id']
        if y + radius <= edges['front_edge_y'] + 1e-9:
            front.append(name)
            if y >= -.23 and abs(x) <= .40:
                visible.append(name)
        if y - radius >= edges['back_edge_y'] - 1e-9:
            back.append(name)
    total=len(plan['distractors'])
    required_front=(total+1)//2
    return dict(policy_version=VERSION, **edges, total_count=total,required_front_count=required_front,
                minimum_front_fraction=.5,front_fraction=len(front)/total if total else 0.,front_count=len(front),
                back_count=len(back), front_visible_count=len(visible),
                front_asset_ids=front, back_asset_ids=back,
                front_visible_asset_ids=visible,
                passed=(total>0 and len(front)>=required_front and len(back)>=1 and len(visible)>=2
                        and len(front)+len(back)==total))


def balanced_sampler(edges):
    def sample(seed, **kwargs):
        from shared_runtime.hard_scene import sample_hard_scene
        plan = sample_hard_scene(seed, **kwargs)
        items = plan['distractors']
        bounds = np.asarray(kwargs['table_bounds_xy'])
        regions = np.asarray(kwargs['protected_regions'])
        clearance = kwargs['config'].clearance_m
        digest = hashlib.sha256(f'{VERSION}:{seed}'.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:16], 'little'))
        radii = np.array([x['footprint_radius_m'] for x in items])
        # Try several allocations; counts and the shared selected asset set never shrink.
        for restart in range(120):
            minimum_front=(len(items)+1)//2
            count_front=int(rng.integers(minimum_front,len(items)))
            # Size-aware randomized allocation leaves room around the task objects.
            weights = rng.uniform(.75, 1.25, len(items)) * radii
            front = set(np.argsort(weights)[:count_front].tolist())
            visible = sorted(front, key=lambda i: radii[i])[:2]
            order = sorted(visible, key=lambda i: -radii[i])
            order += sorted(front-set(visible), key=lambda i: -radii[i])
            order += sorted(set(range(len(items)))-front, key=lambda i: -radii[i])
            placed = []
            positions = {}
            visible_front = 0
            for index in order:
                radius = radii[index]
                margin = radius + clearance
                low, high = bounds[:2]+margin, bounds[2:]-margin
                if index in front:
                    high[1] = min(high[1], edges['front_edge_y']-radius)
                    if index in visible:
                        low[1] = max(low[1], -.23)
                        low[0] = max(low[0], -.40)
                        high[0] = min(high[0], .40)
                else:
                    low[1] = max(low[1], edges['back_edge_y']+radius)
                if np.any(low >= high):
                    break
                # Vectorized candidate generation keeps offline seed preflight inexpensive.
                candidates = rng.uniform(low, high, (1600, 2))
                nearest = np.clip(candidates[:, None, :], regions[None, :, :2], regions[None, :, 2:])
                valid = (np.linalg.norm(candidates[:, None, :]-nearest, axis=2) > margin).all(axis=1)
                for center, other_radius in placed:
                    valid &= np.linalg.norm(candidates-center, axis=1) > radius+other_radius+clearance
                indices = np.flatnonzero(valid)
                if not len(indices):
                    break
                center = candidates[indices[0]]
                positions[index] = center
                placed.append((center, radius))
                if index in front and center[1] >= -.23 and abs(center[0]) <= .40:
                    visible_front += 1
            else:
                for index, item in enumerate(items):
                    item['position_xyz_m'] = [*positions[index].tolist(), float(kwargs['tabletop_z'])]
                plan['placement']['distribution'] = distribution(plan, edges)
                plan['placement']['policy_version'] = VERSION
                plan['placement']['allocation_restart'] = restart
                if not plan['placement']['distribution']['passed']:
                    raise RuntimeError('Balanced clutter distribution validation failed')
                plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
                return plan
        raise ValueError('Cannot fit clutter on both sides with task/base clearances; reject seed')
    return sample
