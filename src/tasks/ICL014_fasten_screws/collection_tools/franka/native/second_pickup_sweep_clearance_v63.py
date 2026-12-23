"""clean028: keep the first transfer above the waiting second nut."""
from pathlib import Path
import types
import numpy as np
import hotload

base = hotload.load('second_pickup_sweep_base_v63', Path(__file__).resolve().parent / 'wrist_range_strategy_v4.py')
LAYOUT = '6325b7bc93da796731519142d969f4c0cd70796b9c6d1d4c56dbd8d890ec35ba'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    sentinel = object()
    prior = c.__dict__.get('move', sentinel)
    original = c.move
    cap = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600

    def move(self, side, position, rotation, phase, tcp=True, duration=None):
        if phase != 'nut0_transfer':
            return original(side, position, rotation, phase, tcp=tcp, duration=duration)
        assert side == 'right' and not tcp
        goal = np.asarray(position)
        before = self.pose('nut1')[0].copy()
        start = self.hand(side)[0].copy()
        # Native collision checks and measured-state local IK run at every
        # waypoint. Cartesian continuation prevents the free-space joint
        # interpolation from dipping the fingers into the waiting nut.
        self.line_hand(side, goal, rotation, phase, speed=.25)
        error = float(np.linalg.norm(self.hand(side)[0] - goal))
        if error > .02:
            self.tick(phase + '_tracking_feedback', 4)
            error = float(np.linalg.norm(self.hand(side)[0] - goal))
        self.report.setdefault('move_tracking', []).append({'phase': phase, 'position_error_m': error, 'frame': self.frames})
        self.report['second_pickup_cartesian_transfer_v63'] = {
            'start_hand_m': start.tolist(), 'goal_hand_m': goal.tolist(),
            'unpicked_nut1_before_m': before.tolist(),
            'unpicked_nut1_after_m': self.pose('nut1')[0].tolist(),
            'unpicked_nut1_displacement_m': float(np.linalg.norm(self.pose('nut1')[0] - before)),
            'native_collision_checks_retained': True,
        }
        self.save()
        if error > .035:
            raise RuntimeError('Tracking error ' + phase + ': ' + str(error))

    c.move = types.MethodType(move, c)
    c.report['second_pickup_sweep_clearance_v63'] = {
        'changed_phase': 'nut0_transfer', 'cartesian_speed_m_s': .25,
        'prior_nut1_displacement_before_pickup_m': .09930093068243932,
        'prior_qualification_nut1_displacement_m': .11711717457061502,
        'reason': 'The original joint transfer dipped a finger into nut1; a frozen later pickup then missed its changed resting position',
        'other_moves_grasps_and_finish_functions_unchanged': True,
        'source_initial_state_and_physics_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        if prior is sentinel:
            c.__dict__.pop('move', None)
        else:
            c.move = prior
        if cap is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = cap
