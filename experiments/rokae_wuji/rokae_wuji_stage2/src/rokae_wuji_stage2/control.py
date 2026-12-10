"""Separate arm/hand motion budgets, smooth setpoints, and measured-state guard."""
import math
import numpy as np


class QuinticTrajectory:
    def __init__(self, start, goal, velocity, acceleration, dt, minimum_duration=1.5):
        self.start = np.asarray(start, dtype=float).copy()
        self.delta = np.asarray(goal, dtype=float)-self.start
        velocity, acceleration = np.asarray(velocity), np.asarray(acceleration)
        if not np.isfinite(self.delta).all() or np.any(velocity <= 0) or np.any(acceleration <= 0):
            raise ValueError('Invalid finite trajectory or motion budgets')
        # Exact extrema of the minimum-jerk quintic; 5% planning margin.
        duration = max(minimum_duration, float(np.max(1.875*np.abs(self.delta)/velocity))*1.05,
                       float(np.sqrt(np.max(5.773502692*np.abs(self.delta)/acceleration)))*1.05)
        self.steps = math.ceil(duration/dt)
        self.duration = self.steps*dt
        self.dt = dt

    def sample(self, index):
        u = min(max(index/self.steps, 0.), 1.)
        s = 10*u**3-15*u**4+6*u**5
        ds = (30*u**2-60*u**3+30*u**4)/self.duration
        dds = (60*u-180*u**2+120*u**3)/self.duration**2
        return self.start+s*self.delta, ds*self.delta, dds*self.delta


def hand_preset(home_canonical, limits_canonical, ratio, margin=.02):
    """Safe test-only aperture from official home and limits; not grasp planning."""
    home = np.asarray(home_canonical, dtype=float)
    limits = np.asarray(limits_canonical, dtype=float)
    if home.shape != (20,) or not 0 <= ratio <= .30:
        raise ValueError('Hand requires 20D home and test ratio in [0,.30]')
    lo, hi = limits[:, 0]+margin, limits[:, 1]-margin
    target = home.copy()
    for finger in range(5):
        for joint in range(4):
            i = finger*4+joint
            if finger > 0 and joint == 1:
                # Small legal spread, separately from flexion. All four
                # non-thumb abduction joints also receive smooth test motion.
                target[i] = home[i]+[-.02, -.007, .007, .02][finger-1]*(ratio/.22)
            else:
                target[i] = home[i]+ratio*(hi[i]-home[i])
    return np.clip(target, lo, hi)


class MotionSafety:
    def __init__(self, config, limits, arm_indices, hand_indices, initial_q, initial_v):
        self.cfg, self.dt = config, config['dt']
        self.limits = limits
        self.arm_indices, self.hand_indices = arm_indices, hand_indices
        self.last_v = np.array(initial_v, copy=True)
        self.last_cmd = np.array(initial_q, copy=True)
        self.last_cmd_v = np.zeros_like(self.last_cmd)
        self.velocity_bound = np.zeros_like(self.last_cmd)
        self.acceleration_bound = np.zeros_like(self.last_cmd)
        self.rate_bound = np.zeros_like(self.last_cmd)
        self.profile_v = np.zeros_like(self.last_cmd)
        self.profile_a = np.zeros_like(self.last_cmd)
        self.position_margin = np.zeros_like(self.last_cmd)
        self.stats = {s: {g: {'max_actual_velocity_rad_s': 0., 'max_actual_acceleration_rad_s2': 0.,
                             'max_target_rate_rad_s': 0., 'max_target_acceleration_rad_s2': 0.,
                             'max_tracking_error_rad': 0.} for g in ('arm', 'hand')} for s in ('left', 'right')}
        self.violations = []
        for sidx, side in enumerate(('left', 'right')):
            for group, indices in [('arm', arm_indices[side]), ('hand', hand_indices[side])]:
                c = config[group]
                for attr, key in [('velocity_bound', 'velocity_limit_rad_s'), ('acceleration_bound', 'acceleration_limit_rad_s2'),
                                  ('rate_bound', 'target_rate_limit_rad_s'), ('profile_v', 'profile_velocity_rad_s'),
                                  ('profile_a', 'profile_acceleration_rad_s2'), ('position_margin', 'position_margin_rad')]:
                    getattr(self, attr)[sidx, indices] = c[key]
        self.profile_v = np.minimum(self.profile_v, self.rate_bound)

    def _require(self, condition, message):
        if not condition:
            self.violations.append(message)
            raise RuntimeError('MOTION_SAFETY: '+message)

    def validate_command(self, command):
        q = np.asarray(command)
        self._require(q.shape == self.last_cmd.shape and np.isfinite(q).all(), 'nonfinite_or_wrong_shape_command')
        self._require(bool(np.all(q >= self.limits[..., 0]+self.position_margin-1e-7) and
                           np.all(q <= self.limits[..., 1]-self.position_margin+1e-7)), 'command_position_limit')
        v = (q-self.last_cmd)/self.dt
        a = (v-self.last_cmd_v)/self.dt
        self._require(bool(np.all(np.abs(v) <= self.rate_bound+1e-6)), 'command_target_rate_limit')
        self._require(bool(np.all(np.abs(v) <= self.velocity_bound+1e-6)), 'command_velocity_limit')
        self._require(bool(np.all(np.abs(a) <= self.acceleration_bound+1e-5)), 'command_acceleration_limit')
        self.last_cmd, self.last_cmd_v = q.copy(), v.copy()
        return v, a

    def observe(self, q, v, command, command_v, command_a):
        self._require(bool(np.isfinite(q).all() and np.isfinite(v).all()), 'nonfinite_actual_joint_state')
        a = (v-self.last_v)/self.dt
        self.last_v = v.copy()
        self._require(bool(np.all(q >= self.limits[..., 0]-self.cfg['acceptance']['joint_limit_violation_rad']) and
                           np.all(q <= self.limits[..., 1]+self.cfg['acceptance']['joint_limit_violation_rad'])), 'actual_position_limit')
        self._require(bool(np.all(np.abs(v) <= self.velocity_bound+1e-6)), 'actual_velocity_limit')
        self._require(bool(np.all(np.abs(a) <= self.acceleration_bound+1e-5)), 'actual_acceleration_limit')
        self._require(bool(np.max(np.abs(q-command)) <= self.cfg['acceptance']['maximum_joint_tracking_error_rad']), 'joint_tracking_diverged')
        for sidx, side in enumerate(('left', 'right')):
            for group, indices in [('arm', self.arm_indices[side]), ('hand', self.hand_indices[side])]:
                stats = self.stats[side][group]
                for key, value in [('max_actual_velocity_rad_s', v), ('max_actual_acceleration_rad_s2', a),
                                   ('max_target_rate_rad_s', command_v), ('max_target_acceleration_rad_s2', command_a),
                                   ('max_tracking_error_rad', q-command)]:
                    stats[key] = max(stats[key], float(np.max(np.abs(value[sidx, indices]))))
        return a
