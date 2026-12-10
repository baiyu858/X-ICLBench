"""Exact-pose geometry prefilter; native route planning remains mandatory."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .grasp_geometry import candidate_grasps

def audited_candidates(env, position, rotation, label):
    position = np.asarray(position)
    rotation = np.asarray(rotation)
    tip = float(np.min(np.asarray(env.key_bbox)[:, 2]))
    key = (label, tuple(position.ravel()), tuple(rotation.ravel()), float(env.table_top_z), tip)
    cache = getattr(env, '_grasp_geometry_cache', {})
    if key in cache:
        env.result['grasp_geometry_cache_hits'] = env.result.get('grasp_geometry_cache_hits', 0) + 1
        return cache[key]
    safe = []
    reports = {}
    rejected = []
    for candidate in candidate_grasps(position, rotation, label):
        (name, pinch, tool, width) = candidate
        grasp = pinch - tool @ np.array([0.151, 0.0, -0.000244])
        contact = max(0.0, (width - 0.0008) / 2)
        checks = []
        for distance in (0.08, 0.04, 0.0):
            for grip in (0.044,) if distance else (0.044, contact):
                check = env.gripper_geometry.audit(grasp - tool[:, 0] * distance, tool, position, rotation, label, table_z=env.table_top_z, key_tip_z=tip, grips=(grip,))
                checks.append(check)
                if not check['passed']:
                    break
            if not checks[-1]['passed']:
                break
        bad = next((c for c in checks if not c['passed']), None)
        if bad:
            rejected.append(dict(name=name, feasible=False, reason=bad['reason'], geometry_validation=bad))
        else:
            safe.append(candidate)
            reports[name] = dict(passed=True, minimum_blade_clearance_m=min((c['minimum_blade_clearance_m'] for c in checks if c['minimum_blade_clearance_m'] is not None), default=None))
    value = (safe, reports, rejected)
    cache[key] = value
    env._grasp_geometry_cache = cache
    env.result.setdefault('grasp_geometry_prefilter', []).append(dict(object=label, total=len(safe) + len(rejected), safe=len(safe), rejected=len(rejected), pose_key_policy='exact measured position/rotation/table/key hull; no arm-dependent route caching'))
    return value
