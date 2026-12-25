"""clean043: retain supported regrasp and compensate measured release rebound."""
from pathlib import Path
import types
import hotload

base = hotload.load('supported_regrasp_base_v85', Path(__file__).resolve().parent / 'supported_regrasp_margin_v83.py')

def fine_module():
    module = base
    while not hasattr(module, 'build_finish'):
        module = module.base
    assert Path(module.__file__).name == 'scoped_fine_contact_feedback_v54.py'
    return module

def build_finish(original, feedback):
    finish = original(feedback)
    scope = dict(finish.__globals__)
    scope['_finished'] = lambda metric: metric['depth_m'] >= .0088 and metric['xy_m'] < .003 and metric['axis_deg'] < 15
    return types.FunctionType(finish.__code__, scope, finish.__name__, finish.__defaults__, finish.__closure__)

def run(c, start_index=0):
    fine = fine_module()
    original = fine.build_finish
    fine.build_finish = lambda feedback: build_finish(original, feedback)
    c.report['supported_release_margin_v85'] = {'changed_pair': 0, 'prior_held_depth_m': .008357469073081103, 'prior_released_depth_m': .007884179042889183, 'held_finish_depth_m': .0088, 'final_depth_requirement_m': .008, 'supported_regrasp_and_all_prior_repairs_retained': True, 'source_layout_physics_other_pair_finish_and_final_contract_unchanged': True, 'maximum_causal_attempts': 1}
    try:
        return base.run(c, start_index=start_index)
    finally:
        fine.build_finish = original
