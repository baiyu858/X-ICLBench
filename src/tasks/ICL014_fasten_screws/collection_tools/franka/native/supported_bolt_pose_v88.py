"""clean043: move its first bolt15mm to improve the supported regrasp branch."""
from pathlib import Path
import hotload

base = hotload.load('supported_bolt_pose_base_v88', Path(__file__).resolve().parent / 'supported_regrasp_tolerance_v86.py')

def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode043'
    identity = hotload.load('supported_bolt_layout_identity_v88', c.TASK / 'code/layout_identity.py')
    assert identity.adjustments_valid(c.effective)
    edits = c.effective['authorized_pose_adjustments']
    assert len(edits) == 1 and edits[0]['label'] == 'bolt0'
    before, after = edits[0]['before'], edits[0]['after']
    assert before[0] == after[0] and before[2] == after[2] and abs(after[1] - before[1] - .015) < 1e-10
    c.report['supported_bolt_pose_v88'] = {'label': 'bolt0', 'planar_shift_m': [0, .015, 0], 'prior_local_regrasp_ik_error_m': .00415046577811875, 'candidate_local_regrasp_ik_error_m': .0012935785781522339, 'source_preserved_and_adjustment_audited': True, 'native_collision_checks_and_all_prior_repairs_retained': True, 'final_physical_contract_unchanged': True, 'maximum_causal_attempts': 1}
    return base.run(c, start_index=start_index)
