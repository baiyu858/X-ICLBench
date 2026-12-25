"""Separate media-free qualification budget from the mandatory80s video cap."""
import hashlib,json
import hotload

def run(c,start_index=0):
 config=c.TASK/'reports/diagnostic_budget_sources_v43.json';raw=config.read_bytes();settings=json.loads(raw)
 rel=c.effective['delivery_relative'];entry=settings['sources'][rel]
 assert entry['source_layout_sha256']==c.report['source_layout_sha256']
 assert entry['policy'] in ('registered_timeout_hex_strategy_v39.py','bound_measured_entry_feedback_v38.py','compact_source_wait_strategy_v41.py')
 sentinel=object();prior=c.__dict__.get('qualification_frame_cap',sentinel)
 c.qualification_frame_cap=3600
 c.report['diagnostic_budget_recovery_v43']={'source_settings_sha256':hashlib.sha256(raw).hexdigest(),'diagnostic_only_frame_cap':3600,'formal_capture_frame_cap':2400,'base_policy':entry['policy'],'formal_capture_still_requires_physical_acceptance':True,'source_initial_state_and_physics_unchanged':True,'maximum_causal_attempts':1}
 (c.out/'diagnostic_budget_sources_v43.json').write_bytes(raw)
 policy=hotload.load('diagnostic_budget_base_policy_v43',c.TASK/'code'/entry['policy'])
 try:return policy.run(c,start_index=start_index)
 finally:
  if prior is sentinel:c.__dict__.pop('qualification_frame_cap',None)
  else:c.qualification_frame_cap=prior
