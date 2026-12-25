"""clean019: retain the receiver grasp during its measured failing transfer."""
from pathlib import Path
import types
import numpy as np
import hotload

base = hotload.load('receiver_transfer_margin_base_v51', Path(__file__).resolve().parent / 'pair_release_margin_recovery_v49.py')
LAYOUT = '194c4abe914f5c77487b8b057ba67985000eeaba858ebd6708abae10e4c24f3d'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    original_tick, original_path = c.tick, c.run_path
    sentinel = object()
    previous = {name: c.__dict__.get(name, sentinel) for name in ('tick', 'run_path')}
    c.report['receiver_retained_transfer_v51'] = {
        'pair_index': 1, 'receiver': 'right', 'grasp_target_m': .010,
        'transfer_joint_velocity_limit_rad_s': 1.2,
        'reason': 'v49 donor handoff and receiver lift passed; nut fell to the table during receiver transfer',
        'other_pair_policies_unchanged': True, 'source_initial_state_and_physics_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }

    def tick(self, phase, n=1):
        if phase == 'nut1_grasp':
            assert self.grips['right'] < .035
            self.grips['right'] = .010
        return original_tick(phase, n)

    def run_path(self, side, path, phase, duration=None, settle=True):
        if phase != 'nut1_transfer':
            return original_path(side, path, phase, duration, settle=settle)
        assert side == 'right' and self.grips[side] == .010
        hp, hr = self.hand(side)
        relative = hr.T @ (self.pose('nut1')[0] - hp)
        old_limits = self.joint_velocity_limits.copy()
        self.joint_velocity_limits = np.minimum(old_limits, 1.2)
        try:
            result = original_path(side, path, phase, duration, settle=settle)
        finally:
            self.joint_velocity_limits = old_limits
        hp, hr = self.hand(side)
        shift = float(np.linalg.norm(hr.T @ (self.pose('nut1')[0] - hp) - relative))
        self.report.setdefault('receiver_transfer_retention_checks', []).append({
            'nut': 'nut1', 'frame': self.frames, 'relative_shift_m': shift,
            'grasp_target_m': self.grips[side], 'maximum_relative_shift_m': .012,
        })
        self.save()
        if shift > .012:
            raise RuntimeError('Nut slipped before insertion nut1 during receiver transfer: ' + str(shift))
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
