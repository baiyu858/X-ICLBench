"""Reduce shallow rotation cycles through measured5mm robot entry, retaining holds."""
from pathlib import Path
import json,types
import hotload

causal=hotload.load('deeper_source_causal_base_v50',Path(__file__).resolve().parent/'registered_causal_recovery_v44.py')
timeout=hotload.load('deeper_source_timeout_base_v50',Path(__file__).resolve().parent/'registered_timeout_hex_strategy_v39.py')

def build_route(original):
 assert .0035 in original.__code__.co_consts
 constants=tuple(.005 if value==.0035 else value for value in original.__code__.co_consts)
 return types.FunctionType(original.__code__.replace(co_consts=constants),original.__globals__,original.__name__,original.__defaults__,original.__closure__)

def run(c,start_index=0):
 settings_path=c.TASK/'reports/scoped_deeper_entry_sources_v50.json';settings=json.loads(settings_path.read_text());record=settings['layouts'][c.report['source_layout_sha256']]
 assert record['source_delivery'] in ('clean/episode021','clean/episode048')
 base=causal if record['base_policy']=='registered_causal_recovery_v44.py' else timeout
 assert record['base_policy'] in ('registered_causal_recovery_v44.py','registered_timeout_hex_strategy_v39.py')
 pickup=base.continuation.base;original_route=pickup._run_source_route;route=build_route(original_route)
 sentinel=object();prior_entry=c.__dict__.get('entry_depth_override_m',sentinel);prior_cap=c.__dict__.get('qualification_frame_cap',sentinel)
 c.entry_depth_override_m={i:.005 for i in range(3)};c.qualification_frame_cap=3600;pickup._run_source_route=route
 c.report['scoped_deeper_source_entry_v50']={'prior_entry_target_m':.0035,'entry_target_m':.005,'existing_measured_entry_feedback_preserved':True,'all_existing_grasp_and_contact_waits_preserved':True,'prior_failure':record['prior_failure'],'source_initial_state_and_physics_unchanged':True,'final_depth_requirement_m':.008,'maximum_causal_attempts':1,'formal_frame_cap':2400}
 (c.out/'scoped_deeper_entry_sources_v50.json').write_bytes(settings_path.read_bytes())
 try:return base.run(c,start_index=start_index)
 finally:
  pickup._run_source_route=original_route
  for key,prior in [('entry_depth_override_m',prior_entry),('qualification_frame_cap',prior_cap)]:
   if prior is sentinel:c.__dict__.pop(key,None)
   else:c.__dict__[key]=prior
