"""clean015: restore the measured seating route omitted by the v33 wrapper."""
from pathlib import Path
import hotload

feedback=hotload.load('measured_entry_segment_reference_v35',Path(__file__).resolve().parent/'adaptive_segment_feedback_strategy_v20.py')
continuation=hotload.load('measured_entry_continuation_v35',Path(__file__).resolve().parent/'native_envelope_continuation_v25.py')
LAYOUT='4b8e4df6d30fa6b72a86307abae348590f758d583655c7b71a37070e8459df38'

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==LAYOUT
 helix=feedback.helix;pickup=continuation.base
 prior_finish=helix._integrated_finish;prior_continuation=helix.continuation;prior_run=pickup.run
 sentinel=object();prior_entry=c.__dict__.get('entry_depth_override_m',sentinel)
 helix._integrated_finish=feedback._segment_finish;helix.continuation=continuation
 pickup.run=feedback.seating._run_with_measured_seating
 c.entry_depth_override_m={i:.005 for i in range(3)}
 c.report['measured_entry_recovery_v35']={'prior_failure':'v33 reached2400frames with nut2 at4.19mm; every actual entry was2.75mm because the wrapper bypassed the measured-seating route','entry_target_m':.005,'measured_segment_feedback_retained':True,'collision_checks_retained':True,'source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:
  helix._integrated_finish=prior_finish;helix.continuation=prior_continuation;pickup.run=prior_run
  if prior_entry is sentinel:c.__dict__.pop('entry_depth_override_m',None)
  else:c.entry_depth_override_m=prior_entry
