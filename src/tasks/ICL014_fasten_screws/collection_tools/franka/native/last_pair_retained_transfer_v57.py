"""clean048: retain nut2 during its observed slipping receiver transfer."""
from pathlib import Path
import types
import numpy as np
import hotload

base = hotload.load('last_pair_retained_deeper_base_v57', Path(__file__).resolve().parent / 'scoped_deeper_source_entry_v50.py')
LAYOUT = '91b63db059f93c12820ec98ca674856adf7f31c93d5056623d3329d1cca29f18'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    original_tick, original_path = c.tick, c.run_path
    sentinel = object()
    previous = {name: c.__dict__.get(name, sentinel) for name in ('tick', 'run_path')}
    c.report['last_pair_retained_transfer_v57'] = {
        'pair_index': 2, 'receiver': 'right', 'grasp_target_m': .010,
        'transfer_joint_velocity_limit_rad_s': 1.2,
        'prior_nut_axis_after_transfer_deg': 64.48853896560763,
        'prior_command_hand_max_orientation_departure_deg': 5.1151715361386065,
        'reason': 'Nut tilted relative to the hand during transfer; improve grip retention and reduce transfer acceleration',
        'other_pair_policies_unchanged': True, 'source_initial_state_and_physics_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }

    def tick(self, phase, n=1):
        if phase == 'nut2_grasp':
            assert self.grips['right'] < .035
            self.grips['right'] = .010
        return original_tick(phase, n)

    def run_path(self, side, path, phase, duration=None, settle=True):
        if phase != 'nut2_transfer':
            return original_path(side, path, phase, duration, settle=settle)
        assert side == 'right' and self.grips[side] == .010
        hp, hr = self.hand(side)
        relative = hr.T @ (self.pose('nut2')[0] - hp)
        old_limits = self.joint_velocity_limits.copy()
        self.joint_velocity_limits = np.minimum(old_limits, 1.2)
        try:
            result = original_path(side, path, phase, duration, settle=settle)
        finally:
            self.joint_velocity_limits = old_limits
        hp, hr = self.hand(side)
        shift = float(np.linalg.norm(hr.T @ (self.pose('nut2')[0] - hp) - relative))
        metric = self.metric(2)
        self.report.setdefault('last_pair_transfer_retention_checks_v57', []).append({
            'frame': self.frames, 'relative_shift_m': shift, 'nut_axis_deg': metric['axis_deg'],
            'grasp_target_m': self.grips[side],
        })
        self.save()
        if shift > .012 or metric['axis_deg'] > 15:
            raise RuntimeError('Nut slipped before insertion nut2 during retained transfer: ' + str((shift, metric['axis_deg'])))
        return result

    c.tick, c.run_path = types.MethodType(tick, c), types.MethodType(run_path, c)
    try:
        return base.run(c, start_index=start_index)
    finally:
        for name, prior in previous.items():
            if prior is sentinel:
                c.__dict__.pop(name, None)
            else:
                setattr(c, name, prior)
