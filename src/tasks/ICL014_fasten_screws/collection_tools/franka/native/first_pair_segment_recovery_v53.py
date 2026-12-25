"""clean007: observe and centre nut0 between rotations before any open reset."""
from pathlib import Path
import json
import hotload

base = hotload.load('first_pair_segment_causal_base_v53', Path(__file__).resolve().parent / 'registered_causal_recovery_v44.py')
LAYOUT = '969d2adf11683af03b99abdb22a232dcd0122c7c7d0c9169de180c47076d8495'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    record = json.loads((c.TASK / 'reports/registered_causal_layouts_v44.json').read_text())['layouts'][LAYOUT]
    assert record['source_delivery'] == 'clean/episode007' and record['mode'] == 'cumulative_hex'
    adaptive = base.feedback.adaptive
    original = adaptive._hex_face_finish

    def finish(control, i, tool):
        return (base.feedback._segment_finish if i == 0 else original)(control, i, tool)

    adaptive._hex_face_finish = finish
    c.report['first_pair_segment_recovery_v53'] = {
        'pair_index': 0, 'prior_failure_frame': 682,
        'prior_before_reset_xy_m': .0036168182268738747,
        'prior_before_reset_axis_deg': 9.15817556260895,
        'prior_after_reset_axis_deg': 179.99997374038747,
        'reason': 'Long stroke accumulated lateral and angular error before open reset; measure and centre between segments',
        'other_pair_policies_unchanged': True, 'source_initial_state_and_physics_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        adaptive._hex_face_finish = original
