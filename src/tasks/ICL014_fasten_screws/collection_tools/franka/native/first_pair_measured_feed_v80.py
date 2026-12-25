"""clean032: keep v71 feedback while preventing cumulative target lift."""
from pathlib import Path
import hotload

HERE = Path(__file__).resolve().parent
base = hotload.load('first_pair_feedback_base_v80', HERE / 'first_pair_loadbearing_feedback_v71.py')
feed = hotload.load('first_pair_feed_helper_v80', HERE / 'second_pair_measured_feed_v75.py')

def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    original = base.fine.build_finish
    base.fine.build_finish = lambda feedback: feed.build_finish(original, feedback)
    c.report['first_pair_measured_feed_v80'] = {'prior_stalled_depth_m': .00709, 'prior_strokes': 13, 'measured_feed_no_upward_cumulative_target': True, 'same_lead_m_per_turn': .003, 'v71_feedback_source_route_physics_and_final_contract_unchanged': True, 'maximum_causal_attempts': 1}
    try:
        return base.run(c, start_index=start_index)
    finally:
        base.fine.build_finish = original
