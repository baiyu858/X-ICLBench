"""Fail-closed, conservative visible-geometry clearance for ICL057.

Disjoint containing AABBs certify no intersection at the measured pose. This
does not certify unsampled robot motion. Table contact is intentional.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from itertools import combinations
import numpy as np
CLEARANCE_M = 0.01
CLUTTER_FRAME_OVERHANG = 0.05

def clearance_issues(clutter, fixtures, clearance=CLEARANCE_M):
    issues = []
    pairs = [(a, b, x, y) for ((a, x), (b, y)) in combinations(clutter.items(), 2)]
    pairs += [(a, b, x, y) for (a, x) in clutter.items() for (b, y) in fixtures.items()]
    for (a, b, x, y) in pairs:
        (x, y) = (np.asarray(x), np.asarray(y))
        overlap = np.minimum(x[1], y[1]) - np.maximum(x[0], y[0])
        distance = float(np.linalg.norm(np.maximum(0, -overlap)))
        if np.all(overlap > 1e-06) or distance < clearance - 1e-06:
            issues.append(dict(a=a, b=b, distance_m=distance, kind='overlapping_visible_AABBs' if np.all(overlap > 1e-06) else 'insufficient_clearance'))
    return issues

def scene_fixtures(env):
    from core.common.task_hard import rendered_bounds
    from core.common.native_x5 import robot_root
    from pxr import Usd, UsdGeom
    stage = env.scene_manager.stage
    fixtures = {}
    for kind in ('rigid', 'geometry', 'dynamic', 'articulation', 'fluid'):
        for (key, obj) in env.scene_manager.get_objects(env_ids=[0], object_type=kind).items():
            label = str(obj.instance_config.get('label', key))
            fixtures[label] = np.asarray(rendered_bounds(stage, obj.prim_path)).tolist()
    for (index, key) in enumerate(env.robot_manager.robot_key):
        root = robot_root(key, stage)
        for prim in stage.GetPrimAtPath(root).GetChildren():
            path = str(prim.GetPath())
            if not any((p.IsA(UsdGeom.Gprim) for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))):
                continue
            try:
                fixtures[f'robot{index}/{prim.GetName()}'] = np.asarray(rendered_bounds(stage, path)).tolist()
            except ValueError as exc:
                if 'Missing visible geometry' not in str(exc):
                    raise
    return fixtures

def validate_scene(env, records):
    from core.common.task_hard import rendered_bounds, head_rectangle, require_in_frame
    fixtures = scene_fixtures(env)
    clutter = {o.get('name', o.get('asset', {}).get('id')): np.asarray(rendered_bounds(env.scene_manager.stage, o['prim_path'])).tolist() for o in records}
    issues = clearance_issues(clutter, fixtures)
    issues += initial_fixture_issues(fixtures)
    for (name, bounds) in clutter.items():
        rect = head_rectangle(*np.asarray(bounds))
        require_in_frame(rect, name, margin=-CLUTTER_FRAME_OVERHANG)
        if np.any(rect[:2] >= 1.0) or np.any(rect[2:] <= 0.0):
            raise ValueError(f'Clutter entirely outside main camera: {name}')
    if issues:
        raise ValueError('ICL057 layout clearance rejected: ' + repr(issues))
    return dict(status='passed', method='actual_visible_geometry_disjoint_AABBs', minimum_clearance_m=CLEARANCE_M, maximum_clutter_frame_overhang=CLUTTER_FRAME_OVERHANG, clutter=clutter, fixtures=fixtures, scope='measured initial pose; runtime motion guarded separately')

def initial_fixture_issues(fixtures):
    if 'mallet' in fixtures and 'xylophone' in fixtures:
        return clearance_issues({'mallet': fixtures['mallet']}, {'xylophone': fixtures['xylophone']}, clearance=0.0)
    return []
