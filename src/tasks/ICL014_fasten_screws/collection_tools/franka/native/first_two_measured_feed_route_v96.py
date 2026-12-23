"""041: use the proven measured forward feed on its two long-stroke nuts."""
from pathlib import Path
import hotload
import types

HERE = Path(__file__).resolve().parent


def run(c, start_index=0, second_finish_depth_m=.0083, entry_depth_m=.0035):
    assert c.effective['delivery_relative'] in ('clean/episode041', 'hard/episode041', 'clean/episode058')
    policy = hotload.load('two_feed_route_base_v96', HERE / 'source_contract_depth_route_v40.py')
    feedback = hotload.load('two_feed_feedback_v96', HERE / 'adaptive_segment_feedback_strategy_v20.py')
    fine = hotload.load('two_feed_fine_v96', HERE / 'scoped_fine_contact_feedback_v54.py')
    feed = hotload.load('two_feed_helper_v96', HERE / 'second_pair_measured_feed_v75.py')
    measured = feed.build_finish(fine.build_finish, feedback)
    assert second_finish_depth_m in (.0083, .0091)
    scope = dict(measured.__globals__)
    scope['_finished'] = lambda metric: (metric['depth_m'] >= second_finish_depth_m
                                          and metric['xy_m'] < .003 and metric['axis_deg'] < 15)
    second = types.FunctionType(measured.__code__, scope, measured.__name__,
                                 measured.__defaults__, measured.__closure__)
    original = policy.finish_pair
    helix = feedback.helix
    old_integrated = helix._integrated_finish
    helix._integrated_finish = measured
    sentinel = object()
    previous_cap = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600
    assert entry_depth_m in (.0035, .006)
    pickup = policy.base
    original_route = pickup._run_source_route
    previous_entry = c.__dict__.get('entry_depth_override_m', sentinel)
    if entry_depth_m != .0035:
        assert .0035 in original_route.__code__.co_consts
        constants = tuple(entry_depth_m if isinstance(v, float) and v == .0035 else v
                          for v in original_route.__code__.co_consts)
        pickup._run_source_route = types.FunctionType(original_route.__code__.replace(co_consts=constants),
                                                       original_route.__globals__, original_route.__name__,
                                                       original_route.__defaults__, original_route.__closure__)
        c.entry_depth_override_m = {i: entry_depth_m for i in range(3)}

    def finish(control, i, tool):
        if i not in (0, 1):
            return original(control, i, tool)
        saved = helix._integrated_finish
        helix._integrated_finish = second if i == 1 else measured
        try:
            return helix.finish_pair(control, i, tool)
        finally:
            helix._integrated_finish = saved

    policy.finish_pair = finish
    c.report['first_two_measured_feed_v96'] = {
        'changed_from_v94_pair': 1, 'measured_feedback_pairs': [0, 1],
        'prior_accepted_qualification_frames': 3220, 'prior_formal_plan_frames': 2825,
        'prior_second_pair_whole_rotation_strokes': 9,
        'feedback_angle_deg': 15, 'measured_forward_feed_lead_m_per_turn': .003,
        'restore_load_bearing_entry_before_open': True,
        'second_pair_finish_depth_m': second_finish_depth_m,
        'entry_depth_m': entry_depth_m,
        'first_pair_third_pair_source_handoffs_and_final_contract_unchanged': True,
        'formal_frame_cap': 2400, 'diagnostic_frame_cap': 3600,
        'maximum_causal_attempts': 1,
    }
    try:
        return policy.run(c, start_index=start_index)
    finally:
        policy.finish_pair = original
        helix._integrated_finish = old_integrated
        pickup._run_source_route = original_route
        if previous_entry is sentinel:
            c.__dict__.pop('entry_depth_override_m', None)
        else:
            c.entry_depth_override_m = previous_entry
        if previous_cap is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = previous_cap
