"""clean007: retain the nut0 repair and allow for measured nut1 release rebound."""
from pathlib import Path
import types
import hotload

base = hotload.load('first_pair_feedback_margin_base_v61', Path(__file__).resolve().parent / 'first_pair_segment_recovery_v53.py')


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    adaptive = base.base.feedback.adaptive
    original = adaptive._hex_face_finish
    constants = tuple(.0088 if value == .0083 else .009 if value == .0085 else value for value in original.__code__.co_consts)
    deeper = types.FunctionType(original.__code__.replace(co_consts=constants), original.__globals__, original.__name__, original.__defaults__, original.__closure__)

    def finish(control, i, tool):
        return (deeper if i == 1 else original)(control, i, tool)

    adaptive._hex_face_finish = finish
    c.report['first_pair_feedback_release_margin_v61'] = {
        'retained_segmented_feedback_pair_index': 0, 'release_margin_pair_index': 1,
        'prior_pair1_held_depth_m': .008349051502611005,
        'prior_pair1_released_depth_m': .00797391065001829,
        'pair1_finish_before_release_m': .0088, 'pair1_feed_target_m': .009,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        adaptive._hex_face_finish = original
