"""clean049: retain source staging and restore load-bearing entry before resets."""
from pathlib import Path
import hotload

feedback=hotload.load('source_route_segment_reference_v32',Path(__file__).resolve().parent/'adaptive_segment_feedback_strategy_v20.py')
continuation=hotload.load('source_route_segment_continuation_v32',Path(__file__).resolve().parent/'source_route_continuation_v28.py')
LAYOUT='e1df91f26931e199f05d15f48c7b1fff181bbf21b10d2f8dd46eeac85fe7c683'

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==LAYOUT
 helix=feedback.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=feedback._segment_finish;helix.continuation=continuation
 c.report['source_route_segment_recovery_v32']={'reason':'Prior nut1 stroke lost load-bearing depth before an open-gripper hex reset','maximum_unloaded_segment_degrees':30,'restore_entry_before_opening':True,'source_staged_nuts':[2],'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
