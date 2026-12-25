"""clean031 peers: move the third pickup clear of the base safety envelope."""
from pathlib import Path
import hotload

base = hotload.load('third_pickup_causal_base_v70', Path(__file__).resolve().parent / 'registered_causal_recovery_v44.py')
LAYOUT = '3a5f1245efb41ab99b9777167b96ca88af908cc2e3211e35d358a7bd9b852590'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    identity = hotload.load('layout_identity', c.TASK / 'code/layout_identity.py')
    assert identity.adjustments_valid(c.effective)
    edits = {item['label']: item for item in c.effective['authorized_pose_adjustments']}
    assert set(edits) == {'nut1', 'nut2'}
    for label, axis in [('nut1', 0), ('nut2', 1)]:
        before, after = edits[label]['before'], edits[label]['after']
        assert all(before[i] == after[i] for i in range(3) if i != axis)
        assert abs(after[axis] - before[axis] - .015) < 1e-10
    c.report['third_pickup_clearance_v70'] = {
        'adjusted_object': 'nut2', 'planar_shift_m': [0, .015, 0],
        'retained_previous_nut1_shift_m': [.015, 0, 0],
        'prior_failure_phase': 'nut2_descend', 'prior_failure_frame': 1544,
        'prior_failed_goal_approx_buffered_self_clearance_m': -.005674115223579898,
        'candidate_descent_approx_buffered_self_clearance_m': .005667770932499705,
        'reason': 'The third pickup descent entered the planner hand/base safety envelope; move the pickup locally and retain native collision checks',
        'source_original_layout_preserved': True,
        'original_motion_finish_and_collision_checks_retained': True,
        'physical_validation_still_required': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    return base.run(c, start_index=start_index)
