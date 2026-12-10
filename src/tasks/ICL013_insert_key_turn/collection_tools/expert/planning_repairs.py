"""Geometry-aware presentation screening and balanced grasp-pair search."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import padlock_insertion_goal

def presentation_clearance(point, rotation, key_relative, key_bbox, table_z, margin=0.035, max_height=0.45):
    """Raise a lock only as much as its associated key wrist/turn requires.

    Bounds the object height; does not relax the native table/mesh checks.
    """
    point = np.asarray(point, float).copy()
    q = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
    (inserted, key_r) = padlock_insertion_goal(point, q, key_bbox)
    (rel_p, rel_r) = key_relative
    wrists = []
    for degrees in (0, 15, 30, 45, 60, 65, 75, 85):
        r = key_r @ Rotation.from_euler('z', -degrees, degrees=True).as_matrix() @ rel_r.T
        wrists.append(inserted - r @ rel_p)
    wrists.append(inserted + key_r[:, 2] * 0.08 - key_r @ rel_r.T @ rel_p)
    lift = max(0.0, table_z + margin - min((p[2] for p in wrists)))
    point[2] += lift
    if point[2] > table_z + max_height:
        raise RuntimeError('Presentation requires lock above bounded workspace height')
    return (point, lift)

def diverse_pairs(pairs):
    """Cover both key and lock wrists before repeating the cheapest family."""
    remaining = list(pairs)
    ordered = []
    keys = set()
    locks = set()
    while remaining:
        index = min(range(len(remaining)), key=lambda i: (-(int(remaining[i][1].get('name', id(remaining[i][1])) not in keys) + int(remaining[i][2].get('name', id(remaining[i][2])) not in locks)), remaining[i][0]))
        pair = remaining.pop(index)
        ordered.append(pair)
        keys.add(pair[1].get('name', id(pair[1])))
        locks.add(pair[2].get('name', id(pair[2])))
    return ordered

def physical_self_collision_config(robot_cfg):
    """Remove native negative padding for moving links in this task only."""
    import copy
    result = copy.deepcopy(robot_cfg)
    buffer = result['robot_cfg']['kinematics'].setdefault('self_collision_buffer', {})
    changes = {}
    for link in ('link1', 'link2', 'link3', 'link4', 'link5', 'link6'):
        old = float(buffer.get(link, 0.0))
        if old < 0:
            buffer[link] = 0.0
            changes[link] = dict(before_m=old, after_m=0.0)
    return (result, changes)

def preflight_failure_key(index, current, position, rotation, phase, carried, scene, measured_joints, grips, attachments, step, predicted=None):
    import json

    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    return json.dumps([index, current, position, rotation, phase, carried, scene, measured_joints, grips, attachments, step, predicted], default=encode, sort_keys=True, separators=(',', ':'))

def lock_presentation_tilts(choices, key_position):
    """Offer sideways keyhole presentations; yaw is derived AFTER tilting."""
    extra = []
    for index in (0, 1, 6):
        if index >= len(choices):
            continue
        source = choices[index]
        p = np.asarray(source['position'])
        direction = np.asarray(key_position)[:2] - p[:2]
        for degrees in (-90.0, 90.0, -60.0, 60.0, -30.0, 30.0):
            r = source['rotation'] @ Rotation.from_euler('x', degrees, degrees=True).as_matrix()
            outward = -r[:2, 1]
            if np.linalg.norm(direction) > 1e-06 and np.linalg.norm(outward) > 1e-06:
                delta = np.arctan2(direction[1], direction[0]) - np.arctan2(outward[1], outward[0])
                r = Rotation.from_euler('z', delta).as_matrix() @ r
            extra.append(dict(name=source['name'] + f'_tilt_{degrees}', position=p.copy(), rotation=r))
    return choices[:1] + extra + choices[1:]

def balanced_presentations(choices):
    """Deduplicate AFTER yaw/tilt generation and interleave spatial families.

    Return the whole ordering: the caller applies its solve limit after final
    clearance adjustment, which can merge otherwise different presentations.
    """
    from collections import deque
    groups = {name: deque() for name in ('measured', 'translation', 'own_workspace', 'tilt')}
    seen = set()
    for choice in choices:
        identity = tuple(np.round(np.r_[choice['position'], np.asarray(choice['rotation']).ravel()], 7))
        if identity in seen:
            continue
        seen.add(identity)
        name = choice['name']
        family = 'tilt' if '_tilt_' in name else 'own_workspace' if name.startswith('own_workspace') else 'translation' if name.startswith('workspace_') else 'measured'
        groups[family].append(choice)
    sources = {}
    for choice in groups['tilt']:
        source = choice['name'].rsplit('_tilt_', 1)[0]
        sources.setdefault(source, deque()).append(choice)
    groups['tilt'] = deque()
    while any(sources.values()):
        for values in sources.values():
            if values:
                groups['tilt'].append(values.popleft())
    result = []
    while any(groups.values()):
        for values in groups.values():
            if values:
                result.append(values.popleft())
    return result

def reserve_completion_budget(env):
    """A validated prealignment earns the remaining assignment budget.

    The total deadline never moves; avoid timing out a progressing insertion
    merely because the exploration slice was divided among six grasp pairs.
    """
    parent = getattr(env, 'preflight_pair_parent_deadline', None)
    if parent is not None:
        global_deadline = getattr(env, 'planning_global_deadline', parent)
        completion = getattr(env, 'planning_completion_deadline', parent)
        env.planning_deadline = min(parent, completion, global_deadline)
        env.planning_budget_scope = 'completion'
        env.result.setdefault('completion_budget_promotions', 0)
        env.result['completion_budget_promotions'] += 1

@contextmanager
def completion_budget(env):
    """Borrow only the current assignment slice and restore it on all exits."""
    deadline = getattr(env, 'planning_deadline', None)
    scope = getattr(env, 'planning_budget_scope', None)
    reserve_completion_budget(env)
    try:
        yield
    finally:
        env.planning_deadline = deadline
        env.planning_budget_scope = scope

def oriented_proxy(frame, dimensions, base):
    """Conservative cuboid in its object's frame, expressed in arm base."""
    from core.common.curobo_planning import quaternion
    frame = np.asarray(frame)
    dims = np.asarray(dimensions)
    points = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * dims
    world = points @ frame[:3, :3].T + frame[:3, 3]
    model = dict(dims=dims.tolist(), pose=(base[:3, :3].T @ (frame[:3, 3] - base[:3, 3])).tolist() + quaternion(base[:3, :3].T @ frame[:3, :3]))
    return (model, world.min(0), world.max(0))

def validate_released_geometry(world_meshes, components, position, rotation):
    """Check every link/knot against each actual released-lock collider.

    A compound lock's open spaces remain open; the native table, other-arm
    and self checks stay active. No held-object collision is bypassed.
    """
    from .planning_geometry import convex_penetration
    components = [np.asarray(c) @ np.asarray(rotation).T + position for c in components]
    for (link, world) in world_meshes.items():
        (low, high) = (world.min(1), world.max(1))
        for collider in components:
            hits = np.all(high >= collider.min(0), axis=1) & np.all(low <= collider.max(0), axis=1)
            for knot in np.flatnonzero(hits):
                depth = convex_penetration(world[knot], collider)
                if depth > 0.0005:
                    raise RuntimeError(f'Release retreat: {link} intersects native lock collider at knot{knot}, interior radius {depth:.6f}m')
