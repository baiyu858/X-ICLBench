"""clean044: observe the third nut inside each short forward feed segment."""
from pathlib import Path
import types
import hotload

HERE = Path(__file__).resolve().parent


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode044'
    clock = hotload.load('third_measured_clock_v97', HERE / 'scoped_clock_recovery_v78.py')
    feedback = hotload.load('third_measured_feedback_v97', HERE / 'adaptive_segment_feedback_strategy_v20.py')
    fine = hotload.load('third_measured_fine_v97', HERE / 'scoped_fine_contact_feedback_v54.py')
    feed = hotload.load('third_measured_helper_v97', HERE / 'second_pair_measured_feed_v75.py')
    finish = feed.build_finish(fine.build_finish, feedback)
    namespace = dict(finish.__globals__)
    namespace['_finished'] = lambda metric: (metric['depth_m'] >= .0097
                                              and metric['xy_m'] < .003
                                              and metric['axis_deg'] < 15)
    finish = types.FunctionType(finish.__code__, namespace, finish.__name__,
                                finish.__defaults__, finish.__closure__)
    adaptive = clock.base.adaptive
    original = adaptive._hex_face_finish

    def scoped_finish(control, i, tool):
        return (finish if i == 2 else original)(control, i, tool)

    adaptive._hex_face_finish = scoped_finish
    c.report['third_measured_feed_v97'] = {
        'changed_pair': 2, 'prior_failure_frame': 2488,
        'prior_lost_alignment_xy_m': .0053356545977294445,
        'feedback_angle_deg': 15, 'measured_forward_feed_lead_m_per_turn': .003,
        'finish_depth_m': .0097, 'final_depth_requirement_m': .008,
        'source_route_first_two_finishes_native_collision_checks_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return clock.run(c, start_index=start_index)
    finally:
        adaptive._hex_face_finish = original
