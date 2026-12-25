"""clean043: reduce repeated shallow contact cycles through deeper robot entry."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode043'
    policy = hotload.load('supported_deeper_entry_base_v114', Path(c.TASK) / 'code/supported_measured_feed_v92.py')
    sentinel = object()
    previous = c.__dict__.get('source_entry_target_v114_m', sentinel)
    c.report['supported_deeper_entry_v114'] = {
        'prior_entry_target_m': .005, 'entry_target_m': .0075,
        'prior_qualification_frames': 3600,
        'prior_first_two_released_depths_m': [.01467, .00902],
        'reason': 'First nut uses many shallow cycles and third nut is unfinished at qualification clock cap',
        'robot_joint_gripper_actuation_only': True,
        'source_layout_supported_regrasp_native_collisions_drives_final_contract_and_clock_caps_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        c.source_entry_target_v114_m = .0075
        return policy.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('source_entry_target_v114_m', None)
        else:
            c.source_entry_target_v114_m = previous
