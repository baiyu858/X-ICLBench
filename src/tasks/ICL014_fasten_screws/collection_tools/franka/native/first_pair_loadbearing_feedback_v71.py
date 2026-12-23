"""clean032: restore measured load-bearing contact before opening nut0."""
from pathlib import Path
import hotload

base = hotload.load('first_pair_timeout_base_v71', Path(__file__).resolve().parent / 'registered_timeout_hex_strategy_v39.py')
feedback = hotload.load('first_pair_feedback_reference_v71', Path(__file__).resolve().parent / 'adaptive_segment_feedback_strategy_v20.py')
fine = hotload.load('first_pair_fine_reference_v71', Path(__file__).resolve().parent / 'scoped_fine_contact_feedback_v54.py')
LAYOUT = 'b5d53770cb9d8d5fb8355bd896b03207dad7528128eda78ff3535cd523d3b723'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    original = base.adaptive._hex_face_finish
    measured = fine.build_finish(feedback)
    sentinel = object()
    prior_cap = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600

    def finish(control, i, tool):
        return (measured if i == 0 else original)(control, i, tool)

    base.adaptive._hex_face_finish = finish
    c.report['first_pair_loadbearing_feedback_v71'] = {
        'pair_index': 0, 'maximum_feedback_segment_deg': 15,
        'prior_entry_depth_m': .002726892591057739,
        'prior_first_stroke_depth_before_open_m': .00010229238061310042,
        'prior_reset_xy_m': .010867872275412083,
        'prior_reset_axis_deg': 53.37700821726238,
        'reason': 'Nut0 lost engagement inside its first long stroke and toppled when opened; measure within the stroke and recover load-bearing entry before resetting',
        'other_pair_finish_and_source_handoffs_unchanged': True,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        base.adaptive._hex_face_finish = original
        if prior_cap is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = prior_cap
