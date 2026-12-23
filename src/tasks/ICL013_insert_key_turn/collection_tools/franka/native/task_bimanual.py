"""Measured lift and continuous rigid grasp evidence; no commanded-pose success."""
import numpy as np

CHECKS = frozenset(('lock_lifted', 'key_lifted', 'separate_hands', 'held_during_operation'))


class TaskBimanualState:
    def __init__(self, slot_max_angle_deg=10.):
        self.slot_max_angle_deg = float(slot_max_angle_deg)
        if not 10. <= self.slot_max_angle_deg <= 20.: raise ValueError('Slot rotation tolerance outside audited10–20degree range')
        self.lifted = dict(slot=False, key=False)
        self.arms = {}
        self.ready_s = 0.
        self.started = False
        self.completed = False
        self.violated = False
        self.current = {}
        self.events = []

    def update(self, dt, observations, *, time_s):
        if not np.isfinite(dt) or dt <= 0: raise ValueError('Positive finite dt required')
        self.current = observations
        held = {}
        for label in ('slot','key'):
            obs = observations.get(label,{})
            valid = (obs.get('arm') in (0,1) and obs.get('registered') is True and
                np.isfinite([obs.get('position_drift_m',np.inf), obs.get('angle_drift_deg',np.inf),
                             obs.get('clearance_m',-np.inf)]).all() and
                obs.get('gripper_closed') is True and obs['position_drift_m'] <= .008 and
                obs['angle_drift_deg'] <= (self.slot_max_angle_deg if label=='slot' else 10.) and obs['clearance_m'] >= .005 and
                obs.get('reserved_segment_clear',True) is True)
            held[label] = bool(valid)
            if valid and not self.lifted[label]:
                self.lifted[label] = True
                self.arms[label] = obs['arm']
                self.events.append(dict(event=label+'_lifted', arm=obs['arm'], time_s=time_s))
        separate = (set(self.arms)=={'slot','key'} and self.arms['slot'] != self.arms['key'] and
                    all(observations.get(k,{}).get('arm')==v for k,v in self.arms.items()))
        both = all(held.values()) and separate
        self.ready_s = self.ready_s+dt if both else 0.
        if self.started and not both: self.violated = True
        return both and self.ready_s >= .1 and not self.violated

    def begin_operation(self, time_s):
        if self.ready_s < .1 or self.violated:
            raise RuntimeError('Both objects must be lifted and held by separate closed grippers for 100 ms')
        self.started = True
        self.events.append(dict(event='bimanual_operation_started',time_s=time_s))

    def end_operation(self, time_s):
        if not self.started or self.violated:
            raise RuntimeError('Bimanual operation was not completed while both objects were held')
        self.started = False
        self.completed = True
        self.events.append(dict(event='bimanual_operation_completed',time_s=time_s))

    def report(self):
        return dict(success_checks=dict(lock_lifted=self.lifted['slot'], key_lifted=self.lifted['key'],
                    separate_hands=set(self.arms)=={'slot','key'} and self.arms['slot'] != self.arms['key'],
                    held_during_operation=(self.started or self.completed) and not self.violated),
                    observations=self.current, events=list(self.events), violated=self.violated,
                    held_pose_thresholds=dict(position_drift_m=.008,slot_angle_deg=self.slot_max_angle_deg,key_angle_deg=10.),
                    evidence='measured lift, closed gripper and stable object-to-link6 transform; no contact-force sensing')


def make_bimanual_state(policy):
    return TaskBimanualState(policy.get('held_pose_tolerances',{}).get('slot_angle_drift_deg',10.))
