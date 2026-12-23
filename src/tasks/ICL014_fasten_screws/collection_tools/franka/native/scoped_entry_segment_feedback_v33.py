"""Scoped feedback recovery for old first-pair contact-alignment failures."""
from pathlib import Path
import hotload

feedback=hotload.load('entry_segment_reference_v33',Path(__file__).resolve().parent/'adaptive_segment_feedback_strategy_v20.py')
continuation=hotload.load('entry_segment_continuation_v33',Path(__file__).resolve().parent/'native_envelope_continuation_v25.py')
LAYOUTS=('d0dcf6d11ddb14cd18b559e07d15b453006178733154402ad66157b0b9d2c566', '4b8e4df6d30fa6b72a86307abae348590f758d583655c7b71a37070e8459df38')

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256') in LAYOUTS
 helix=feedback.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=feedback._segment_finish;helix.continuation=continuation
 c.report['entry_segment_recovery_v33']={'maximum_unloaded_segment_degrees':30,'restore_load_bearing_entry_before_opening':True,'intervention':'Measured short contact feedback replaces a long open-loop stroke that lost alignment','source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
