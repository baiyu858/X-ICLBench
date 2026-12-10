"""Task completion and planner evidence shared by workers and revalidation."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
PLACEMENT_CONTRACT = 'physical_two_finger_pinch_eight_ordered_downward_contacts_tabletop_release_v2'

def finish_passed(result):
    if result.get('success_contract') == PLACEMENT_CONTRACT:
        placement = result.get('mallet_placement', {})
        return bool(placement.get('passed') and placement.get('released'))
    return bool(result.get('home_return', {}).get('passed'))

def planner_evidence(all_calls, result):
    calls = [c for c in all_calls if not c.get('phase', '').startswith('route_probe_')]
    last = {c['phase']: c for c in calls}
    kinds = sorted({c.get('plan_type', 'pose') for c in last.values()})
    expected = ['pose'] if result.get('success_contract') == PLACEMENT_CONTRACT else ['joint', 'pose']
    passed = bool(last) and all((c['status'] == 'Success' for c in last.values())) and (kinds == expected)
    if result.get('bounded_repair_policy') and result.get('native_joint_retargets'):
        passed = bool(last) and all((c['status'] == 'Success' for c in last.values())) and ('pose' in kinds) and (set(kinds) <= {'pose', 'joint'})
    if result.get('success_contract') == PLACEMENT_CONTRACT:
        required = {'approach_mallet', 'grasp_mallet', 'lift_mallet', 'place_mallet_above', 'place_mallet_lower', 'release_retreat'}
        for key in result.get('semantics', {}).get('keys', []):
            required.update((f"{prefix}_{key['key']}" for prefix in ('approach_key', 'strike', 'lift_after')))
        passed = passed and required <= set(last)
    return dict(passed=passed, calls=len(calls), types=kinds, planning_search_calls=len(all_calls) - len(calls), recovered_failed_calls=sum((c['status'] != 'Success' for c in calls)))
