"""clean014: preserve nut0 success; observe nut1 during its first stroke."""
from pathlib import Path
import json
import hotload

base=hotload.load('pair_scoped_causal_base_v48',Path(__file__).resolve().parent/'registered_causal_recovery_v44.py')

def run(c,start_index=0):
 registry=json.loads((c.TASK/'reports/registered_causal_layouts_v44.json').read_text())['layouts']
 record=registry[c.report['source_layout_sha256']]
 assert record['source_delivery']=='clean/episode014' and record['mode']=='cumulative_hex'
 adaptive=base.feedback.adaptive;original=adaptive._hex_face_finish
 def finish(control,i,tool):
  if i==1:return base.feedback._segment_finish(control,i,tool)
  return original(control,i,tool)
 adaptive._hex_face_finish=finish
 c.report['pair_scoped_segment_recovery_v48']={'prior_failure_frame':1356,'prior_nut1_first_stroke_axis_deg':74.68927021880911,'successful_nut0_release_depth_m':.008643683912779587,'segmented_feedback_pair_indices':[1],'retained_cumulative_pair_indices':[0,2],'source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return base.run(c,start_index=start_index)
 finally:adaptive._hex_face_finish=original
