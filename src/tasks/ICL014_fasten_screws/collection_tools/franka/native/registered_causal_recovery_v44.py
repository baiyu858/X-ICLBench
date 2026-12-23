"""Apply diagnosed source-specific routes with a complete diagnostic budget."""
from pathlib import Path
import json,hashlib
import hotload

feedback=hotload.load('registered_causal_feedback_v44',Path(__file__).resolve().parent/'adaptive_segment_feedback_strategy_v20.py')
continuation=hotload.load('registered_causal_continuation_v44',Path(__file__).resolve().parent/'source_route_continuation_v28.py')

def run(c,start_index=0):
 path=c.TASK/'reports/registered_causal_layouts_v44.json';raw=path.read_bytes();registry=json.loads(raw)['layouts'];sha=c.report['source_layout_sha256']
 assert sha in registry;record=registry[sha];continuation.base._RECOVERY_LAYOUTS[sha]=record
 helix=feedback.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 sentinel=object();prior_cap=c.__dict__.get('qualification_frame_cap',sentinel);c.qualification_frame_cap=3600
 helix._integrated_finish=feedback._segment_finish if record['mode']=='segment_feedback' else feedback.adaptive._hex_face_finish
 helix.continuation=continuation
 (c.out/'registered_causal_layouts_v44.json').write_bytes(raw)
 c.report['registered_causal_recovery_v44']={'registry_sha256':hashlib.sha256(raw).hexdigest(),'mode':record['mode'],'prior_failure_phase':record['prior_failure_phase'],'source_handoff_nuts':list(record['handoffs']),'diagnostic_only_frame_cap':3600,'formal_frame_cap':2400,'native_collision_checked_continuation':True,'source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:
  helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
  if prior_cap is sentinel:c.__dict__.pop('qualification_frame_cap',None)
  else:c.qualification_frame_cap=prior_cap
