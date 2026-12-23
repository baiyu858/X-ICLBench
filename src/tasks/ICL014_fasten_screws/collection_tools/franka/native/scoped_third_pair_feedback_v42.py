"""clean025: retain its successful pairs; keep nut2 supported before opening."""
from pathlib import Path
import hotload

feedback=hotload.load('scoped_third_segment_reference_v42',Path(__file__).resolve().parent/'adaptive_segment_feedback_strategy_v20.py')
continuation=hotload.load('scoped_third_continuation_v42',Path(__file__).resolve().parent/'native_envelope_continuation_v25.py')
legacy=hotload.load('scoped_third_prior_finish_v42',Path(__file__).resolve().parent/'wrist_range_strategy_v4.py')
LAYOUT='1bcbbc668246d3e7a2ddc4c3c63747c806286b2b7eb1ec96527b5b37d180158d'

def finish(c,i,tool):
 if i==2:return feedback._segment_finish(c,i,tool)
 return legacy.finish_pair(c,i,tool)

def run(c,start_index=0):
 assert c.report['source_layout_sha256']==LAYOUT
 helix=feedback.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=finish;helix.continuation=continuation
 c.report['scoped_third_pair_recovery_v42']={'prior_failure':'Nut2 entry3.9mm fell to0.38mm after a long stroke; opening then tipped it62degrees','unchanged_prior_pair_finish_indices':[0,1],'segment_feedback_pair_index':2,'retain_load_bearing_entry_before_opening':True,'source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
