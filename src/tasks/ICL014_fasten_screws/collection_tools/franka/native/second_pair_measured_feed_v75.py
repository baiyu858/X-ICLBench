"""clean048: prevent the second pair's forward target from lifting its nut."""
from pathlib import Path
import types
import numpy as np
import hotload

base = hotload.load('second_pair_feed_base_v75', Path(__file__).resolve().parent / 'second_pair_fine_retained_recovery_v68.py')


def measured_goal(original, state, start, angle):
    goal = original(state, start, angle)
    # Keep the same3mm/turn screw lead and depth floor, but a physically
    # deeper nut must not be pulled back to a shallower cumulative target.
    goal[2] = max(state['floor_z'], min(goal[2], float(start[2]) - .003 * float(angle) / (2 * np.pi)))
    return goal


def build_finish(original_builder, feedback):
    finish = original_builder(feedback)
    scope = dict(finish.__globals__)
    original_helix = scope['helix']
    proxy = types.SimpleNamespace(helix_goal=lambda state, start, angle: measured_goal(original_helix.helix_goal, state, start, angle))
    scope['helix'] = proxy
    return types.FunctionType(finish.__code__, scope, finish.__name__, finish.__defaults__, finish.__closure__)


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.base.LAYOUT
    original = base.fine.build_finish
    base.fine.build_finish = lambda feedback: build_finish(original, feedback)
    c.report['second_pair_measured_feed_v75'] = {
        'pair_index': 1, 'thread_lead_m_per_turn': .003,
        'prior_stalled_depth_m': .007589,
        'prior_commanded_nut_z_m': .8202818820392523,
        'prior_measured_nut_z_m': .8186655044555664,
        'reason': 'The measured nut had seated below its cumulative target; repeated forward segments commanded it upward and increased the open-reset grasp offset',
        'forward_target_uses_measured_position_and_retains_original_depth_floor': True,
        'fifteen_degree_feedback_source_handoffs_and_third_pair_retention_retained': True,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        base.fine.build_finish = original
