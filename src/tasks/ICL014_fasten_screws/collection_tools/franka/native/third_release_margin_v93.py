"""clean044: add measured release margin only to its third nut."""
from pathlib import Path
import types
import hotload

base = hotload.load('third_release_clock_v93', Path(__file__).resolve().parent / 'scoped_clock_recovery_v78.py')


def build_finish(original):
    assert .0083 in original.__code__.co_consts and .0085 in original.__code__.co_consts
    replacements = {.0083: .0097, .0085: .0099}
    constants = tuple(replacements.get(value, value) if isinstance(value, float) else value
                      for value in original.__code__.co_consts)
    return types.FunctionType(original.__code__.replace(co_consts=constants), original.__globals__,
                              original.__name__, original.__defaults__, original.__closure__)


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode044'
    adaptive = base.base.adaptive
    original = adaptive._hex_face_finish
    deeper = build_finish(original)

    def finish(control, i, tool):
        return (deeper if i == 2 else original)(control, i, tool)

    adaptive._hex_face_finish = finish
    c.report['third_release_margin_v93'] = {
        'changed_pair': 2, 'prior_held_depth_m': .00854, 'prior_released_depth_m': .00733,
        'prior_finish_depth_m': .0083, 'finish_depth_m': .0097,
        'stroke_target_m': .0099, 'final_depth_requirement_m': .008,
        'source_physics_contact_route_other_pair_finishes_unchanged': True,
        'qualification_frame_cap': 3600, 'formal_frame_cap': 2400,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        adaptive._hex_face_finish = original
