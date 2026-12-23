"""041: reduce repeated shallow rotations through a6mm physical entry goal."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    route = hotload.load('measured_entry_route_base_v101', Path(__file__).resolve().parent / 'first_two_measured_feed_route_v96.py')
    c.report['measured_entry_v101'] = {
        'prior_accepted_qualification_frames': 3433, 'prior_formal_plan_frames': 3032,
        'prior_entry_target_m': .0035, 'entry_target_m': .006,
        'second_pair_finish_depth_m': .0091,
        'robot_actuation_only': True, 'native_thread_meshes_drives_and_friction_unchanged': True,
        'source_layout_handoffs_feedback_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    return route.run(c, start_index=start_index, second_finish_depth_m=.0091, entry_depth_m=.006)
