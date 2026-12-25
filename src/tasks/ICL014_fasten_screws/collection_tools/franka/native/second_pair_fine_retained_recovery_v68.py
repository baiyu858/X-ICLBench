"""clean048: measure the second pair during its observed losing first stroke."""
from pathlib import Path
import hotload

base = hotload.load('second_pair_retained_base_v68', Path(__file__).resolve().parent / 'last_pair_retained_transfer_v57.py')
feedback = hotload.load('second_pair_feedback_reference_v68', Path(__file__).resolve().parent / 'adaptive_segment_feedback_strategy_v20.py')
fine = hotload.load('second_pair_fine_reference_v68', Path(__file__).resolve().parent / 'scoped_fine_contact_feedback_v54.py')


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    adaptive = base.base.timeout.adaptive
    original = adaptive._hex_face_finish
    measured_finish = fine.build_finish(feedback)

    def finish(control, i, tool):
        return (measured_finish if i == 1 else original)(control, i, tool)

    adaptive._hex_face_finish = finish
    c.report['second_pair_fine_retained_recovery_v68'] = {
        'pair_index': 1, 'maximum_feedback_segment_deg': 15,
        'prior_first_stroke_degrees': 135,
        'prior_before_stroke_depth_m': .0035209217655820524,
        'prior_after_stroke_depth_m': -.002149230607458641,
        'prior_after_stroke_xy_m': .004328105133026838,
        'reason': 'Nut1 lost engagement inside its first long stroke; observe, recenter and retain entry before an open reset',
        'first_pair_finish_and_third_pair_retention_unchanged': True,
        'five_mm_entry_target_and_source_handoffs_retained': True,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        adaptive._hex_face_finish = original
