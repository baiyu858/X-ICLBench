"""clean019: observe nut0 before opening; retain the receiver and release repairs."""
from pathlib import Path
import hotload

base = hotload.load('receiver_first_pair_base_v59', Path(__file__).resolve().parent / 'receiver_retained_transfer_v51.py')


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    margin = base.base
    causal = margin.base
    original_run = margin.run

    def margin_with_feedback(control, start_index=0):
        adaptive = causal.feedback.adaptive
        original = adaptive._hex_face_finish
        deeper = margin.deeper_finish(original)

        def finish(control, i, tool):
            return (causal.feedback._segment_finish if i == 0 else deeper if i == 1 else original)(control, i, tool)

        adaptive._hex_face_finish = finish
        try:
            return causal.run(control, start_index=start_index)
        finally:
            adaptive._hex_face_finish = original

    margin.run = margin_with_feedback
    c.report['receiver_transfer_first_pair_feedback_v59'] = {
        'segmented_feedback_pair_index': 0,
        'prior_first_pair_depth_before_open_m': .0014998787741439257,
        'prior_first_pair_axis_before_open_deg': 10.289551093780513,
        'reason': 'First long stroke lost load bearing engagement before open reset; measure and recover entry before opening',
        'retained_pair1_receiver_grasp_m': .010, 'retained_pair1_transfer_velocity_rad_s': 1.2,
        'retained_pair1_finish_depth_before_release_m': .0088,
        'retained_pair1_feed_target_m': .009,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        margin.run = original_run
