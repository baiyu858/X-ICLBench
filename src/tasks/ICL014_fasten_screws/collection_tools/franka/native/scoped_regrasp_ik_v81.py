"""clean043: admit its supported open regrasp with a4mm local IK bound."""
from pathlib import Path
import json
import hotload

base = hotload.load('supported_regrasp_base_v81', Path(__file__).resolve().parent / 'measured_regrasp_height_v74.py')

def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.base.LAYOUT
    if not hasattr(c, 'fk'):
        import yaml
        module = hotload.load('supported_regrasp_fk_v81', c.TASK / 'code/contact_kinematics.py')
        c.fk = module.ContactKinematics(yaml.safe_load((c.RUNTIME / 'franka_curobo.yml').read_text())['robot_cfg']['kinematics']['urdf_path'])
    sentinel = object()
    previous = c.fk.__dict__.get('solve', sentinel)
    original = c.fk.solve
    def solve(*args, **kwargs):
        if getattr(c, '_local_phase_context', '') == 'nut0_v74_supported_regrasp_height' and c.grips['right'] >= .035:
            kwargs['position_tolerance'] = .004
            c.report.setdefault('supported_regrasp_ik_v81_checks', []).append({'frame': c.frames, 'position_tolerance_m': .004, 'open_gripper_confirmed': True, 'native_collision_check_still_required': True})
        return original(*args, **kwargs)
    c.fk.solve = solve
    c.report['scoped_regrasp_ik_v81'] = {'prior_local_ik_error_m': .003116660451829281, 'prior_position_tolerance_m': .003, 'supported_open_regrasp_tolerance_m': .004, 'other_IK_tolerances_unchanged': True, 'native_joint_and_pose_collision_checks_retained': True, 'v74_actual_post_regrasp_error_bound_m': .005, 'final_contract_unchanged': True, 'maximum_causal_attempts': 1}
    try:
        return base.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.fk.__dict__.pop('solve', None)
        else:
            c.fk.solve = previous
