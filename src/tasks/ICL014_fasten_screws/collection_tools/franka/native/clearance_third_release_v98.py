"""clean062: retain the audited pickup shift and add third-pair release margin."""
from pathlib import Path
import types
import hotload

HERE = Path(__file__).resolve().parent


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode062'
    identity = hotload.load('clearance_third_identity_v98', HERE / 'layout_identity.py')
    assert identity.adjustments_valid(c.effective)
    edits = c.effective['authorized_pose_adjustments']
    assert len(edits) == 1 and edits[0]['label'] == 'nut1'
    before, after = edits[0]['before'], edits[0]['after']
    assert before[0] == after[0] and before[2] == after[2] and abs(after[1] - before[1] - .015) < 1e-10
    policy = hotload.load('clearance_third_base_v98', HERE / 'registered_causal_recovery_v44.py')
    adaptive = policy.feedback.adaptive
    original = adaptive._hex_face_finish
    assert .0083 in original.__code__.co_consts and .0085 in original.__code__.co_consts
    constants = tuple(.0091 if isinstance(v, float) and v == .0083 else
                      .0093 if isinstance(v, float) and v == .0085 else v
                      for v in original.__code__.co_consts)
    deeper = types.FunctionType(original.__code__.replace(co_consts=constants), original.__globals__,
                                 original.__name__, original.__defaults__, original.__closure__)

    def finish(control, i, tool):
        return (deeper if i == 2 else original)(control, i, tool)

    adaptive._hex_face_finish = finish
    c.report['clearance_third_release_v98'] = {
        'changed_pair': 2, 'finish_depth_m': .0091, 'stroke_target_m': .0093,
        'prior_released_depth_m': .007767636330484162, 'final_depth_requirement_m': .008,
        'audited_nut1_y_shift_m': .015,
        'first_two_finishes_source_physics_collision_checks_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return policy.run(c, start_index=start_index)
    finally:
        adaptive._hex_face_finish = original
