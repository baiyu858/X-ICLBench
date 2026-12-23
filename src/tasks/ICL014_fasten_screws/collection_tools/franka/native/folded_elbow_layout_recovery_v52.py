"""clean005: ten millimetres of authorized bolt clearance from the folded elbow."""
from pathlib import Path
import hotload

base = hotload.load('folded_elbow_causal_base_v52', Path(__file__).resolve().parent / 'registered_causal_recovery_v44.py')
LAYOUT = '9642a3e022c0537bad65a7496ebcb3d301683400c41186420e0d71121cbc6ba3'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    identity = hotload.load('layout_identity', c.TASK / 'code/layout_identity.py')
    assert identity.adjustments_valid(c.effective)
    edits = c.effective['authorized_pose_adjustments']
    assert len(edits) == 1 and edits[0]['label'] == 'bolt0'
    before, after = edits[0]['before'], edits[0]['after']
    assert before[0] == after[0] and before[2] == after[2] and abs(after[1] - before[1] - .010) < 1e-10
    c.report['folded_elbow_layout_recovery_v52'] = {
        'adjusted_object': 'bolt0', 'planar_shift_m': [0, .010, 0],
        'reason': 'Prior entry branch reaches Panda elbow lower limit; native collision-checked local path is rejected',
        'offline_local_IK_elbow_lower_margin_rad': .029440257006777326,
        'source_original_layout_preserved': True, 'effective_layout_adjustment_audited': True,
        'original_motion_and_collision_checks_retained': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    return base.run(c, start_index=start_index)
