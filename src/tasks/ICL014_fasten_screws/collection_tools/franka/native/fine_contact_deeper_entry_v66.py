"""clean043: retain contact feedback and remove repeated shallow-entry strokes."""
from pathlib import Path
import types
import hotload

base = hotload.load('fine_deeper_entry_base_v66', Path(__file__).resolve().parent / 'scoped_fine_contact_feedback_v54.py')
LAYOUT = '3d97b09ae2bbb74c6b1b65a7b34ec92da51c206ae9158b276f35dcd20b4f8694'


def build_route(original, entry_depth_m=.005, entry_xy_m=.003):
    assert .0035 in original.__code__.co_consts
    assert original.__code__.co_consts.count(.003) == 1
    constants = tuple(entry_depth_m if value == .0035 else
                      entry_xy_m if value == .003 else value for value in original.__code__.co_consts)
    return types.FunctionType(original.__code__.replace(co_consts=constants), original.__globals__, original.__name__, original.__defaults__, original.__closure__)


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    pickup = base.base.continuation.base
    original_route = pickup._run_source_route
    sentinel = object()
    previous = c.__dict__.get('entry_depth_override_m', sentinel)
    entry_depth_m = getattr(c, 'source_entry_target_v114_m', .005)
    assert entry_depth_m in (.005, .0075)
    entry_xy_m = getattr(c, 'source_entry_xy_v116_m', .003)
    assert entry_xy_m in (.003, .004)
    route = build_route(original_route, entry_depth_m, entry_xy_m)
    pickup._run_source_route = route
    c.entry_depth_override_m = {i: entry_depth_m for i in range(3)}
    c.report['fine_contact_deeper_entry_v66'] = {
        'prior_entry_target_m': .0035, 'entry_target_m': entry_depth_m,
        'intermediate_entry_xy_m': entry_xy_m,
        'prior_qualification_frames': 3600,
        'prior_measured_entry_depths_m': [.003079054929437164, .0029921856073393815, .00315699012236359],
        'reason': 'The fine-feedback qualification reached its clock cap after repeated shallow entry strokes; engage further with the robot before rotation',
        'first_pair_fifteen_degree_feedback_retained': True,
        'all_grasp_contact_and_source_handoff_holds_retained': True,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'formal_frame_cap': 2400, 'qualification_frame_cap': 3600,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        pickup._run_source_route = original_route
        if previous is sentinel:
            c.__dict__.pop('entry_depth_override_m', None)
        else:
            c.entry_depth_override_m = previous
