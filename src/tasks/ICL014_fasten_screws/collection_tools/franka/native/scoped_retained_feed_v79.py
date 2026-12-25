"""Diagnosed long-stroke failures: fine measured feed on the affected pair."""
from pathlib import Path
import hotload

HERE = Path(__file__).resolve().parent
feedback = hotload.load('scoped_retained_feedback_v79', HERE / 'adaptive_segment_feedback_strategy_v20.py')
fine = hotload.load('scoped_retained_fine_v79', HERE / 'scoped_fine_contact_feedback_v54.py')
feed = hotload.load('scoped_retained_feed_helper_v79', HERE / 'second_pair_measured_feed_v75.py')
SOURCES = {
    'clean/episode036': ('registered_cumulative_hex_strategy_v36.py', 0),
    'hard/episode036': ('registered_cumulative_hex_strategy_v36.py', 0),
    'clean/episode038': ('source_contract_depth_route_v40.py', 1),
    'clean/episode041': ('source_contract_depth_route_v40.py', 0),
    'hard/episode041': ('source_contract_depth_route_v40.py', 0),
    'clean/episode058': ('source_contract_depth_route_v40.py', 0),
    'hard/episode072': ('registered_causal_recovery_v44.py', 1),
}

def run(c, start_index=0):
    rel = c.effective['delivery_relative']
    filename, pair = SOURCES[rel]
    policy = hotload.load('scoped_retained_base_v79_' + filename, HERE / filename)
    sentinel = object()
    previous_cap = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600
    measured = feed.build_finish(fine.build_finish, feedback)
    # Retain the exact original finish for every unaffected pair. The v40
    # route needs the measured helix wrapper only around its changed pair.
    if filename == 'source_contract_depth_route_v40.py':
        original = policy.finish_pair
        helix = feedback.helix
        old_integrated = helix._integrated_finish
        helix._integrated_finish = measured
        def finish(control, i, tool):
            return (helix.finish_pair if i == pair else original)(control, i, tool)
        policy.finish_pair = finish
        def restore():
            policy.finish_pair = original
            helix._integrated_finish = old_integrated
    elif filename == 'registered_cumulative_hex_strategy_v36.py':
        adaptive = policy.adaptive
        original = adaptive._hex_face_finish
        def finish(control, i, tool):
            return (measured if i == pair else original)(control, i, tool)
        adaptive._hex_face_finish = finish
        def restore():
            adaptive._hex_face_finish = original
    else:
        adaptive = policy.feedback.adaptive
        original = adaptive._hex_face_finish
        def finish(control, i, tool):
            return (measured if i == pair else original)(control, i, tool)
        adaptive._hex_face_finish = finish
        def restore():
            adaptive._hex_face_finish = original
    c.report['scoped_retained_feed_v79'] = {'changed_pair': pair, 'base_policy': filename, 'feedback_angle_deg': 15, 'measured_forward_feed_lead_m_per_turn': .003, 'restore_load_bearing_entry_before_open': True, 'physical_hex_reset': True, 'other_pair_finish_and_source_route_unchanged': True, 'formal_frame_cap': 2400, 'diagnostic_frame_cap': 3600, 'maximum_causal_attempts': 1}
    try:
        return policy.run(c, start_index=start_index)
    finally:
        restore()
        if previous_cap is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = previous_cap
