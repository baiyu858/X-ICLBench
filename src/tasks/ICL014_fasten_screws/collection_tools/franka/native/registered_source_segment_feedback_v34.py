"""Registered source staging plus measured contact feedback before reset."""
from pathlib import Path
import hotload

feedback=hotload.load('registered_route_segment_reference_v34',Path(__file__).resolve().parent/'adaptive_segment_feedback_strategy_v20.py')
continuation=hotload.load('registered_route_segment_continuation_v34',Path(__file__).resolve().parent/'source_route_continuation_v28.py')

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256') in continuation.base._RECOVERY_LAYOUTS
 helix=feedback.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=feedback._segment_finish;helix.continuation=continuation
 c.report['registered_route_segment_recovery_v34']={'reason':'Prior nut1 stroke lost load-bearing depth before an open-gripper hex reset','maximum_unloaded_segment_degrees':30,'restore_entry_before_opening':True,'source_staged_nuts':list(continuation.base._RECOVERY_LAYOUTS[c.report['source_layout_sha256']]['handoffs']),'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
