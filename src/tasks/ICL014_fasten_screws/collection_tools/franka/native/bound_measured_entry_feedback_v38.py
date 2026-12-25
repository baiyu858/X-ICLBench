"""clean015: bind the measured seating route to the intended feedback finish."""
from pathlib import Path
import types
import hotload

feedback=hotload.load('bound_entry_feedback_reference_v38',Path(__file__).resolve().parent/'adaptive_segment_feedback_strategy_v20.py')
continuation=hotload.load('bound_entry_continuation_v38',Path(__file__).resolve().parent/'native_envelope_continuation_v25.py')
LAYOUT='4b8e4df6d30fa6b72a86307abae348590f758d583655c7b71a37070e8459df38'

def build_route():
 source=feedback.seating._run_with_measured_seating
 scope=dict(source.__globals__);scope['finish_pair']=feedback.helix.finish_pair
 return types.FunctionType(source.__code__,scope,source.__name__,source.__defaults__,source.__closure__)

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==LAYOUT
 helix=feedback.helix;pickup=continuation.base;route=build_route()
 assert route.__globals__['finish_pair'] is helix.finish_pair
 prior_finish=helix._integrated_finish;prior_continuation=helix.continuation;prior_run=pickup.run
 sentinel=object();prior_entry=c.__dict__.get('entry_depth_override_m',sentinel)
 helix._integrated_finish=feedback._segment_finish;helix.continuation=continuation;pickup.run=route
 c.entry_depth_override_m={i:.005 for i in range(3)}
 c.report['bound_measured_entry_recovery_v38']={'prior_failure':'v35 seating.finish_pair referenced an old base module; its original reverse-reset finish ran instead of segmented feedback','seating_route_finish_binding':'integrated_helix.finish_pair','integrated_finish_binding':'adaptive_segment_feedback._segment_finish','binding_identity_asserted':True,'entry_target_m':.005,'source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:
  helix._integrated_finish=prior_finish;helix.continuation=prior_continuation;pickup.run=prior_run
  if prior_entry is sentinel:c.__dict__.pop('entry_depth_override_m',None)
  else:c.entry_depth_override_m=prior_entry
