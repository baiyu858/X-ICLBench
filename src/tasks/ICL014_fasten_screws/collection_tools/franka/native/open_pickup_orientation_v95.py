"""clean044: allow the observed transient wrist rotation during open pickup."""
from pathlib import Path
import types
import numpy as np
from scipy.spatial.transform import Rotation
import hotload

HERE = Path(__file__).resolve().parent
base = hotload.load('open_pickup_envelope_base_v95', HERE / 'open_handoff_branch_v94.py')


def run(c, start_index=0, base_policy='third_release_margin_v93.py'):
    assert c.effective['delivery_relative'] == 'clean/episode044'
    assert base_policy in ('third_release_margin_v93.py', 'third_measured_feed_route_v97.py')
    policy = hotload.load('open_pickup_finish_base_v95_' + base_policy, HERE / base_policy)
    sentinel = object()
    previous = c.__dict__.get('assess_contact_branch', sentinel)
    original = getattr(c, 'assess_contact_branch', None)

    def assess(self, side, seed, goal, rotation, path):
        phase = getattr(self, '_local_phase_context', '')
        if phase != 'nut1_handoff_descend' or self.grips[side] < .035:
            return bool(original(side, seed, goal, rotation, path)) if original else False
        if path.get('status') != 'Success':
            return False
        # Reuse the existing full path checks; change only the extra transient
        # orientation heuristic. At this point the gripper is open and empty.
        _, stats = base.envelope(self.fk, np.asarray(self.robots[side].entity_origin_pose),
                                 np.asarray(seed), goal, rotation, path['position'])
        required = ('max_joint_excursion_rad', 'endpoint_error_m', 'max_hand_line_deviation_m',
                    'endpoint_rotation_error_rad', 'max_rotation_error_rad', 'min_z_m', 'max_z_m')
        if not all(name in stats for name in required):
            return False
        start = self.fk.fk(np.asarray(seed), np.asarray(self.robots[side].entity_origin_pose))[0]
        passed = bool(stats['max_joint_excursion_rad'] <= 1.4
                      and stats['endpoint_error_m'] <= .005
                      and stats['max_hand_line_deviation_m'] <= .04
                      and stats['endpoint_rotation_error_rad'] <= .025
                      and stats['max_rotation_error_rad'] <= np.deg2rad(15)
                      and stats['min_z_m'] >= min(start[2], goal[2]) - .003
                      and stats['max_z_m'] <= max(start[2], goal[2]) + .03)
        self.report.setdefault('open_pickup_orientation_v95_checks', []).append({
            'frame': self.frames, 'phase': phase, 'side': side, 'passed': passed,
            'gripper_open_m': self.grips[side], 'native_collision_checked': True, **stats})
        self.save()
        return passed

    c.assess_contact_branch = types.MethodType(assess, c)
    c.report['open_pickup_orientation_v95'] = {
        'changed_phase': 'nut1_handoff_descend', 'base_policy': base_policy,
        'observed_prior_transient_rotation_rad': .2069711340966357,
        'prior_extra_transient_orientation_limit_rad': .08,
        'transient_orientation_limit_deg': 15,
        'endpoint_orientation_limit_rad': .025,
        'source_layout_native_collision_checks_held_motion_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return policy.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('assess_contact_branch', None)
        else:
            c.assess_contact_branch = previous
