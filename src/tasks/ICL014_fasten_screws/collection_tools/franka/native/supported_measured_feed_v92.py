"""clean043: advance from measured nut0 depth rather than an old helix anchor."""
from pathlib import Path
import hotload

HERE = Path(__file__).resolve().parent
base = hotload.load('supported_measured_base_v92', HERE / 'supported_bolt_pose_v88.py')
feed = hotload.load('supported_measured_helper_v92', HERE / 'second_pair_measured_feed_v75.py')


def fine_module():
    module = base
    while Path(module.__file__).name != 'scoped_fine_contact_feedback_v54.py':
        module = module.base
    return module


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode043'
    fine = fine_module()
    original = fine.build_finish
    fine.build_finish = lambda feedback: feed.build_finish(original, feedback)
    c.report['supported_measured_feed_v92'] = {
        'changed_pair': 0, 'thread_lead_m_per_turn': .003,
        'prior_accepted_qualification_frames': 3580, 'prior_formal_plan_frames': 3190,
        'prior_first_pair_grasp_to_release_frames': 1298,
        'prior_first_pair_fifteen_degree_segments': 108,
        'first_command_descent_m': .00005513787200539568,
        'minimum_measured_descent_for_fifteen_degrees_m': .000125,
        'measured_forward_feed_helper': 'second_pair_measured_feed_v75.py',
        'reason': 'The old cumulative target advances less than the3mm per turn lead from the actual nut, requiring repeated shallow cycles',
        'source_layout_supported_regrasp_release_margin_other_pairs_unchanged': True,
        'final_physical_contract_and_frame_caps_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        fine.build_finish = original
