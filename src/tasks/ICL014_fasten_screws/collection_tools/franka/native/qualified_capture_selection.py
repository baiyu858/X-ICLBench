"""Choose exact qualified targets only with full, unretimed schedule proof."""
from pathlib import Path
import json
import hotload

def select(task,rel,requested):
 task=Path(task);config=task/'runtime/prefer_exact_qualified_capture.json'
 if not config.is_file() or requested in ('replay_policy.py','exact_qualified_replay'):return requested,None
 settings=json.loads(config.read_text())
 if requested not in settings['qualified_policies']:return requested,None
 plan_path=task/'inputs/franka'/rel/'replay_plan.json'
 if not plan_path.is_file():return requested,None
 plan=json.loads(plan_path.read_text());result=json.loads((Path(plan['baseline'])/'result.json').read_text())
 if not result.get('accepted') or result.get('qualification_policy')!=requested:return requested,None
 if result['frames']>2400:
  assert requested in ('diagnostic_budget_recovery_v43.py','registered_causal_recovery_v44.py','scoped_contact_branch_recovery_v47.py','pair_scoped_segment_recovery_v48.py','pair_release_margin_recovery_v49.py','scoped_deeper_source_entry_v50.py','receiver_retained_transfer_v51.py','folded_elbow_layout_recovery_v52.py','first_pair_segment_recovery_v53.py','scoped_fine_contact_feedback_v54.py','last_pair_cumulative_recovery_v55.py','third_pair_path_envelope_v56.py','last_pair_retained_transfer_v57.py','receiver_transfer_first_pair_feedback_v59.py','folded_elbow_fine_finish_v60.py','first_pair_feedback_release_margin_v61.py','first_pair_retained_feedback_v62.py','second_pickup_sweep_clearance_v63.py','receiver_cartesian_carry_v64.py','last_pair_fine_contact_recovery_v65.py','fine_contact_deeper_entry_v66.py','receiver_descent_clearance_v67.py','second_pair_fine_retained_recovery_v68.py','second_pair_cumulative_feedback_v69.py','third_pickup_clearance_v70.py','first_pair_loadbearing_feedback_v71.py','clearance_deeper_entry_v72.py','measured_regrasp_height_v74.py','second_pair_measured_feed_v75.py','scoped_clock_recovery_v78.py','scoped_retained_feed_v79.py','first_pair_measured_feed_v80.py','scoped_regrasp_ik_v81.py','scoped_pickup_clearance_v82.py','supported_regrasp_margin_v83.py','supported_release_margin_v85.py','supported_regrasp_tolerance_v86.py','supported_bolt_pose_v88.py','supported_home_wait_v89.py','frozen_supported_qualification_v91.py','supported_measured_feed_v92.py','third_release_margin_v93.py','open_handoff_branch_v94.py','open_pickup_orientation_v95.py','first_two_measured_feed_v96.py','third_measured_feed_v97.py','clearance_third_release_v98.py','frozen_two_pair_prefix_v99.py','second_feed_release_v100.py','measured_entry_v101.py','third_deeper_purchase_v104.py','second_pair_feedback_v106.py','frozen_entry_feedback_v107.py','frozen_third_entry_v109.py','two_live_finishes_v112.py','supported_deeper_entry_v114.py','supported_entry_envelope_v116.py','supported_regrasp_settle_v117.py','frozen_supported_entry_v118.py'),'Long diagnostics require explicit scoped recovery policy'
  validate_retimed=hotload.load('retimed_qualification_validation',task/'code/retimed_qualification_validation.py').validate
  proof=validate_retimed(plan,json.loads((plan_path.parent/'effective_scene.json').read_text()))
  return 'replay_policy.py',{'requested_policy':requested,'selected_policy':'replay_policy.py','basis':'Shorten qualified robot motion within the verified joint-speed envelope; physically recapture at30FPS and independently accept','proof':proof}
 validate=hotload.load('exact_replay_validation',task/'code/exact_replay_validation.py').validate
 proof=validate(plan,json.loads((plan_path.parent/'effective_scene.json').read_text()))
 return 'exact_qualified_replay',{'requested_policy':requested,'selected_policy':'exact_qualified_replay','basis':'Reuse the complete accepted action schedule; avoid a different stochastic live replan','proof':proof}
