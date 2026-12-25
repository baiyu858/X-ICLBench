"""clean072: improve finger purchase and entry while retaining its good prefix."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode072'
    task = Path(c.TASK)
    route = hotload.load('third_deeper_purchase_base_v104', task / 'code/third_live_feedback_v102.py')
    c.report['third_deeper_purchase_v104'] = {
        'changed_pair': 2, 'robot_grasp_offset_before_m': .002,
        'robot_grasp_offset_after_m': -.002, 'entry_depth_before_m': .0035,
        'entry_depth_after_m': .006, 'prior_measured_turns_for_two_commanded_turns': .8125,
        'prior_first_open_reset_recenter_error_m': .00903,
        'first_two_targets_and_timing_source_scene_contacts_and_final_contract_unchanged': True,
        'robot_joint_and_gripper_actuation_only': True, 'maximum_causal_attempts': 1,
    }
    return route.run(c, start_index=start_index,
                     reference_plan=task / 'reports/qualified_reference_revisions/v104_072_before_purchase/replay_plan.json',
                     pickup_offset_m=-.002, entry_depth_m=.006)
