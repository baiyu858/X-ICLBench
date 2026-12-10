"""Known successful goals are hints; every segment is re-solved in the live scene."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import copy, json, time, hashlib
import numpy as np

def try_reference_plan(metadata, backend):
    cfg = metadata.get('motion_repair_v49')
    if not cfg or backend is None:
        return None
    from t02_planning import highest_tier_indices, _check_object_clearance, solve_full_route_with_optional_detours, fatal_planner_error
    reference_file = Path(cfg['reference_plan_path'])
    layout_file = Path(cfg['reference_layout_path'])
    reference = _public_loads(reference_file.read_text())
    source = _public_loads(layout_file.read_text())
    layout = _public_loads(Path(metadata.get('hard_layout_file') or metadata['source_hard_layout_file']).read_text())
    for role in ('target', 'fixture'):
        current = next((x for x in layout['objects'] if x['role'] == role))
        expected = next((x for x in source['objects'] if x['role'] == role))
        if current['asset_path'] != expected['asset_path'] or any((not np.allclose(current[k], expected[k], atol=1e-08, rtol=0) for k in ('position_m', 'quaternion_wxyz', 'scale_xyz'))):
            raise ValueError('Reference task geometry/pose mismatch: ' + role)
    geometry = metadata['geometry_override']
    candidate = copy.deepcopy(reference['plans'][0])
    indices = highest_tier_indices(geometry)
    if candidate['hook'] not in indices:
        raise ValueError('Reference hook is not on current highest tier')
    for key in ('endpoint_joints_rad', 'continuous_paths', 'full_route_screened', 'nominal_segment_cache_hits', 'planner_backend'):
        candidate.pop(key, None)
    old_deadline = getattr(backend, 'preflight_deadline', None)
    started = time.monotonic()
    backend.preflight_deadline = started + 180.0
    try:
        _check_object_clearance(candidate, geometry['mugs'][str(candidate['category_idx'])], metadata['objects']['cup_holder'], candidate['waypoints'][:2])
        solve_full_route_with_optional_detours(backend, candidate, allow_staged=False)
    except (RuntimeError, ValueError) as exc:
        if fatal_planner_error(exc):
            raise
        backend.env.result['reference_candidate_rejection'] = str(exc)[:600]
        print('[T02 V49 REFERENCE REJECTED] ' + str(exc)[:500], flush=True)
        return None
    finally:
        backend.preflight_deadline = old_deadline
    result = copy.deepcopy(reference)
    result.update(status='planned', plans=[candidate], source_layout=metadata['source_layout'], seed=metadata.get('seed'), diagnostics=[], highest_tier_search=[], alternate_highest_tier_plans=[], physical_execution='not_run', curobo_full_route_preplanned=True, target_hook_index=candidate['hook'], highest_tier_hook_indices=sorted(indices), layout_resampled=False, total_search_elapsed_s=time.monotonic() - started, reference_plan_revalidated_in_current_scene=True, reference_plan_sha256=hashlib.sha256(reference_file.read_bytes()).hexdigest(), reference_episode=cfg['reference_episode'])
    backend.env.result['reference_plan_revalidated_in_current_scene'] = True
    print('[T02 V49 REFERENCE] all nominal segments passed current-scene replanning', flush=True)
    return result
