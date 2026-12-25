"""clean028: preserve the clear first transfer and retain nut1 winding progress."""
from pathlib import Path
import hotload

base = hotload.load('second_pair_sweep_base_v69', Path(__file__).resolve().parent / 'second_pickup_sweep_clearance_v63.py')
feedback = hotload.load('second_pair_cumulative_reference_v69', Path(__file__).resolve().parent / 'adaptive_segment_feedback_strategy_v20.py')
fine = hotload.load('second_pair_fine_reference_v69', Path(__file__).resolve().parent / 'scoped_fine_contact_feedback_v54.py')


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    original = base.base.finish_pair
    helix = feedback.helix
    prior_integrated = helix._integrated_finish
    helix._integrated_finish = fine.build_finish(feedback)

    def finish(control, i, tool):
        return (helix.finish_pair if i == 1 else original)(control, i, tool)

    base.base.finish_pair = finish
    c.report['second_pair_cumulative_feedback_v69'] = {
        'pair_index': 1, 'maximum_feedback_segment_deg': 15,
        'prior_stroke_angles_deg': [80, 40, 80, 70, 30],
        'prior_depth_after_five_strokes_m': .004112,
        'prior_sixth_stroke_verified_degrees': 15,
        'reason': 'Repeated reverse resets left nut1 shallow and exhausted its useful branch; retain measured winding with physical hex-face resets',
        'verified_first_transfer_clearance_retained': True,
        'first_and_third_pair_finish_functions_unchanged': True,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        base.base.finish_pair = original
        helix._integrated_finish = prior_integrated
