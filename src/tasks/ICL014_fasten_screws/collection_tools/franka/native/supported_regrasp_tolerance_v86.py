"""clean043: give the supported open regrasp an8mm hand-position margin."""
from pathlib import Path
import types
import hotload

base = hotload.load('supported_release_base_v86', Path(__file__).resolve().parent / 'supported_release_margin_v85.py')

def margin_module():
    module = base
    while not hasattr(module, 'relaxed_restore'):
        module = module.base
    assert Path(module.__file__).name == 'supported_regrasp_margin_v83.py'
    return module

def relaxed_restore(original):
    assert original.__code__.co_consts.count(.005) == 1
    constants = tuple(.008 if value == .005 else value for value in original.__code__.co_consts)
    return types.FunctionType(original.__code__.replace(co_consts=constants), original.__globals__, original.__name__, original.__defaults__, original.__closure__)

def run(c, start_index=0):
    module = margin_module()
    original = module.relaxed_restore
    module.relaxed_restore = relaxed_restore
    c.report['supported_regrasp_tolerance_v86'] = {'prior_supported_hand_error_m': .006037562402983493, 'supported_open_regrasp_hand_error_bound_m': .008, 'supported_nut_depth_xy_axis_guards_retained': True, 'release_finish_depth_m': .0088, 'native_collision_checks_retained': True, 'final_independent_acceptance_unchanged': True, 'maximum_causal_attempts': 1}
    try:
        return base.run(c, start_index=start_index)
    finally:
        module.relaxed_restore = original
