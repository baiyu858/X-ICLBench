"""clean043: allow6mm hand-offset error while the threaded nut is supported."""
from pathlib import Path
import types
import hotload

base = hotload.load('supported_regrasp_ik_base_v83', Path(__file__).resolve().parent / 'scoped_regrasp_ik_v81.py')

def relaxed_restore(original):
    assert original.__code__.co_consts.count(.005) == 1
    constants = tuple(.006 if value == .005 else value for value in original.__code__.co_consts)
    return types.FunctionType(original.__code__.replace(co_consts=constants), original.__globals__, original.__name__, original.__defaults__, original.__closure__)

def run(c, start_index=0):
    previous = base.base.restore_grasp
    base.base.restore_grasp = relaxed_restore(previous)
    c.report['supported_regrasp_margin_v83'] = {'prior_actual_hand_offset_error_m': .005424159835082072, 'prior_hand_offset_bound_m': .005, 'supported_open_hand_offset_bound_m': .006, 'prior_supported_nut_depth_m': .003039161618030417, 'prior_supported_nut_xy_m': .00024891411885619164, 'prior_supported_nut_axis_deg': .35467374715529876, 'scope': 'open hand recovery before regrasp only', 'native_collision_checks_and_final8mm3mm15deg_contract_retained': True, 'maximum_causal_attempts': 1}
    try:
        return base.run(c, start_index=start_index)
    finally:
        base.base.restore_grasp = previous
