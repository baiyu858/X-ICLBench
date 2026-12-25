"""clean034: retain the source staging and observe nut0 before an open reset."""
from pathlib import Path
import hotload

base = hotload.load('first_pair_contract_base_v62', Path(__file__).resolve().parent / 'source_contract_depth_route_v40.py')
feedback = hotload.load('first_pair_retained_reference_v62', Path(__file__).resolve().parent / 'adaptive_segment_feedback_strategy_v20.py')
fine = hotload.load('first_pair_fine_reference_v62', Path(__file__).resolve().parent / 'scoped_fine_contact_feedback_v54.py')
LAYOUT = 'baf9c5b94ae0323c9e62591e4fdc149ad9e8f453ca7684912899fbab46cd23d7'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    original = base.finish_pair
    helix = feedback.helix
    prior_integrated = helix._integrated_finish
    sentinel = object()
    prior_cap = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600
    helix._integrated_finish = fine.build_finish(feedback)

    def finish(control, i, tool):
        return (helix.finish_pair if i == 0 else original)(control, i, tool)

    base.finish_pair = finish
    c.report['first_pair_retained_feedback_v62'] = {
        'pair_index': 0, 'maximum_feedback_segment_deg': 15,
        'prior_second_stroke_depth_m': .0024170657602194945,
        'prior_reset_xy_m': .004172402434051037,
        'prior_reset_axis_deg': 9.993255766878589,
        'reason': 'The long stroke remained shallow, then the unloaded reverse reset displaced nut0 before regrasp',
        'retain_load_bearing_entry_before_opening': True,
        'other_pair_finish_functions_unchanged': True,
        'source_handoffs_initial_state_and_physics_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        base.finish_pair = original
        helix._integrated_finish = prior_integrated
        if prior_cap is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = prior_cap
