"""clean058: retain nut0 feedback and observe nut1 within its long stroke."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode058'
    route = hotload.load('second_pair_feedback_base_v106', Path(c.TASK) / 'code/first_two_measured_feed_route_v96.py')
    c.report['second_pair_feedback_v106'] = {
        'changed_pair': 1, 'prior_failure_frame': 1498,
        'feedback_angle_deg': 15, 'measured_forward_lead_m_per_turn': .003,
        'second_finish_depth_m': .0091,
        'first_pair_feedback_third_finish_source_handoffs_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    return route.run(c, start_index=start_index, second_finish_depth_m=.0091)
