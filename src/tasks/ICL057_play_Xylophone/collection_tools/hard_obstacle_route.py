"""Conservative hard-clutter proxies for native planning and held-tool checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from core.common.curobo_planning import quaternion

def add_reference_proxies(model, proxies, records, base):
    for (number, record) in enumerate(records):
        (low, high) = np.asarray(record['world_bounds_m'], float)
        if not np.isfinite([low, high]).all() or np.any(high <= low):
            raise RuntimeError('Invalid reference clutter bounds: ' + record['name'])
        key = 'reference_clutter_' + str(number)
        center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
        model.setdefault('cuboid', {})[key] = dict(dims=(high - low).tolist(), pose=center.tolist() + quaternion(base[:3, :3].T))
        proxies[key] = dict(object='reference_clutter/' + record['name'], prim_path=record['prim_path'], world_low_m=low.tolist(), world_high_m=high.tolist(), carried=False)
    return model

def finger_boxes(records):
    return [('reference_clutter/' + r['name'], np.mean(np.asarray(r['world_bounds_m']), axis=0), np.eye(3), np.diff(np.asarray(r['world_bounds_m']), axis=0)[0]) for r in records]

def oriented_box_overlaps_aabb(center, rotation, half_extents, low, high, clearance=0.003):
    """15-axis SAT on a full enclosing tool OBB and expanded obstacle AABB."""
    other = (low + high) / 2
    other_half = (high - low) / 2 + clearance
    delta = center - other
    axes = list(np.eye(3)) + list(rotation.T)
    axes += [np.cross(a, b) for a in np.eye(3) for b in rotation.T]
    for axis in axes:
        length = np.linalg.norm(axis)
        if length < 1e-10:
            continue
        axis = axis / length
        radius = float(np.abs(rotation.T @ axis) @ half_extents + np.abs(axis) @ other_half)
        if abs(float(axis @ delta)) > radius + 1e-10:
            return False
    return True

def check_held_clutter(path, fk, relative, object_to_tool, vertices, records, phase, clearance=0.003):
    if not records:
        return dict(phase=phase, obstacles=0, samples=0, passed=True)
    path = np.asarray(path)
    samples = 0
    vertices = np.asarray(vertices)
    local_center = (vertices.min(0) + vertices.max(0)) / 2
    half_extents = (vertices.max(0) - vertices.min(0)) / 2
    for (i, start) in enumerate(path):
        end = path[min(i + 1, len(path) - 1)]
        count = max(1, int(np.ceil(np.max(np.abs(end - start)) / 0.01)))
        for fraction in np.linspace(0.0, 1.0, count + 1):
            pose = fk(start + (end - start) * fraction)
            head = pose[:3, 3] + pose[:3, :3] @ relative
            orientation = pose[:3, :3] @ object_to_tool
            world = vertices @ orientation.T + head
            (low, high) = (world.min(0), world.max(0))
            samples += 1
            for record in records:
                (a, b) = np.asarray(record['world_bounds_m'])
                if np.all(high + clearance > a) and np.all(low - clearance < b) and oriented_box_overlaps_aabb(head + orientation @ local_center, orientation, half_extents, a, b, clearance):
                    raise RuntimeError(f"{phase}: held mallet overlaps reference clutter {record['name']}")
    return dict(phase=phase, obstacles=len(records), samples=samples, clearance_m=clearance, method='sampled full-collider enclosing OBB vs expanded obstacle AABB; 15-axis SAT', passed=True)
