"""clean051 peers: retain the pickup clearance and reduce shallow entry cycles."""
from pathlib import Path
import hotload

base = hotload.load('clearance_deeper_base_v72', Path(__file__).resolve().parent / 'receiver_descent_clearance_v67.py')
deeper = hotload.load('clearance_deeper_route_v72', Path(__file__).resolve().parent / 'fine_contact_deeper_entry_v66.py')


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    pickup = base.base.continuation.base
    original = pickup._run_source_route
    sentinel = object()
    previous = c.__dict__.get('entry_depth_override_m', sentinel)
    pickup._run_source_route = deeper.build_route(original)
    c.entry_depth_override_m = {i: .005 for i in range(3)}
    c.report['clearance_deeper_entry_v72'] = {
        'prior_entry_target_m': .0035, 'entry_target_m': .005,
        'prior_qualification_frames': 3047, 'prior_retimed_frames': 2671,
        'prior_measured_entry_depths_m': [.002771231036777455, .0027961167633848705, .0029232078150426277],
        'prior_rotation_strokes_per_pair': [5, 1, 10],
        'reason': 'The verified pickup repair completes all pairs but shallow entry leaves repeated winding cycles beyond the formal clock limit',
        'authorized_nut1_twenty_mm_clearance_retained': True,
        'all_grasp_contact_source_handoff_and_final_stability_holds_retained': True,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'qualification_frame_cap': 3600, 'formal_frame_cap': 2400,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        pickup._run_source_route = original
        if previous is sentinel:
            c.__dict__.pop('entry_depth_override_m', None)
        else:
            c.entry_depth_override_m = previous
