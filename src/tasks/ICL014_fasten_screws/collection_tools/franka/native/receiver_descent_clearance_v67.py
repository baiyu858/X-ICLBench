"""clean051 peers: move the second pickup clear of the base safety envelope."""
from pathlib import Path
import hotload

base = hotload.load('receiver_descent_causal_base_v67', Path(__file__).resolve().parent / 'registered_causal_recovery_v44.py')
LAYOUT = '62b20bc5c999526144084a9b2d2b6bda89fd98f394cbd385aba5620bdcf557c8'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    identity = hotload.load('layout_identity', c.TASK / 'code/layout_identity.py')
    assert identity.adjustments_valid(c.effective)
    edits = c.effective['authorized_pose_adjustments']
    assert len(edits) == 1 and edits[0]['label'] == 'nut1'
    before, after = edits[0]['before'], edits[0]['after']
    assert before[0] == after[0] and before[2] == after[2] and abs(after[1] - before[1] - .020) < 1e-10
    c.report['receiver_descent_clearance_v67'] = {
        'adjusted_object': 'nut1', 'planar_shift_m': [0, .020, 0],
        'reason': 'The second pickup descent entered the planner hand/base safety envelope; preserve native collision checks and move the pickup locally',
        'prior_failed_goal_approx_buffered_self_clearance_m': -.005782488976785002,
        'candidate_full_descent_approx_buffered_self_clearance_m': .006701535780936366,
        'source_original_layout_preserved': True,
        'effective_layout_adjustment_audited': True,
        'original_motion_finish_and_collision_checks_retained': True,
        'physical_validation_still_required': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    return base.run(c, start_index=start_index)
