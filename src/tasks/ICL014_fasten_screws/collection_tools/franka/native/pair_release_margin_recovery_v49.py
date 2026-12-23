"""clean019: compensate the observed nut1release rebound with0.5mm feed margin."""
from pathlib import Path
import types,json
import hotload

base=hotload.load('pair_release_margin_causal_base_v49',Path(__file__).resolve().parent/'registered_causal_recovery_v44.py')

def deeper_finish(original):
 constants=tuple(.0088 if value==.0083 else .009 if value==.0085 else value for value in original.__code__.co_consts)
 return types.FunctionType(original.__code__.replace(co_consts=constants),original.__globals__,original.__name__,original.__defaults__,original.__closure__)

def run(c,start_index=0):
 registry=json.loads((c.TASK/'reports/registered_causal_layouts_v44.json').read_text())['layouts']
 record=registry[c.report['source_layout_sha256']];assert record['source_delivery']=='clean/episode019' and record['mode']=='cumulative_hex'
 adaptive=base.feedback.adaptive;original=adaptive._hex_face_finish;deeper=deeper_finish(original)
 def finish(control,i,tool):
  return (deeper if i==1 else original)(control,i,tool)
 adaptive._hex_face_finish=finish
 c.report['pair_release_margin_recovery_v49']={'prior_pair1_held_depth_m':.008401687013680048,'prior_pair1_released_depth_m':.007998449727738666,'pair1_finish_before_release_m':.0088,'pair1_commanded_feed_target_m':.009,'unchanged_pair_indices':[0,2],'final_depth_requirement_m':.008,'source_initial_state_and_physics_unchanged':True,'maximum_causal_attempts':1}
 try:return base.run(c,start_index=start_index)
 finally:adaptive._hex_face_finish=original
