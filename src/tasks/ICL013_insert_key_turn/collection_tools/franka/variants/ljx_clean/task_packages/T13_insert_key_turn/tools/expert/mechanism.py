"""Ordered padlock contract, independent of Isaac; radians and metres throughout.

Clockwise means viewed from the key handle looking into the keyhole, i.e.
negative rotation about hole-frame +Z (body -Y). No handoff is required.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from .geometry import quaternion_matrix_wxyz, PADLOCK_HOLE_POSITION, PADLOCK_HOLE_ROTATION

VERSION = 't13_insert_key_turn_bimanual_v4'
INSTRUCTION = 'Pick up and hold the padlock in one hand. With the other hand, take the upright key from its transparent grooved stand, align and insert it into the bottom keyhole, then turn clockwise to unlock and open the shackle while holding both objects.'

@dataclass(frozen=True)
class Thresholds:
    insertion_depth_m: float = .025
    maximum_depth_m: float = .043
    radial_error_m: float = .004
    axis_error_deg: float = 7.
    entry_angle_deg: float = 12.
    insertion_dwell_s: float = .10
    turn_deg: float = 60.
    maximum_step_deg: float = 20.
    core_tracking_error_deg: float = 10.
    shackle_open_m: float = .018
    open_dwell_s: float = .10


def relative_key_measurement(key_position, key_quaternion, lock_position, lock_quaternion,
                             key_tip_z=-.0528):
    """Measure in the moving bottom keyhole frame, never relative to world-up."""
    body_rotation = quaternion_matrix_wxyz(lock_quaternion)
    hole_position = np.asarray(lock_position) + body_rotation @ PADLOCK_HOLE_POSITION
    rotation = body_rotation @ PADLOCK_HOLE_ROTATION
    key_rotation = rotation.T @ quaternion_matrix_wxyz(key_quaternion)
    tip = rotation.T @ (np.asarray(key_position)-hole_position)
    tip += key_rotation @ np.array([0., 0., key_tip_z])
    return dict(depth_m=float(-tip[2]), radial_error_m=float(np.linalg.norm(tip[:2])),
                axis_error_deg=float(np.degrees(np.arccos(np.clip(key_rotation[2, 2], -1., 1.)))),
                key_angle_rad=float(np.arctan2(key_rotation[1, 0], key_rotation[0, 0])))


class PadlockState:
    def __init__(self, thresholds=None):
        self.thresholds = thresholds or Thresholds()
        self.inserted = self.unlocked = self.opened = False
        self.engaged = False
        self.turn_rad = self.core_turn_rad = 0.
        self.dwell = self.open_dwell = 0.
        self.previous_angle = None
        self.time = 0.
        self.events = []
        self.last = {}

    def update(self, *, dt, depth_m, radial_error_m, axis_error_deg, key_angle_rad,
               core_angle_rad, shackle_open_m):
        values = (dt, depth_m, radial_error_m, axis_error_deg, key_angle_rad, core_angle_rad, shackle_open_m)
        if not all(math.isfinite(v) for v in values) or dt <= 0:
            raise ValueError('Measurements must be finite and dt positive')
        t = self.thresholds
        self.time += dt
        aligned = (t.insertion_depth_m <= depth_m <= t.maximum_depth_m and
                   0 <= radial_error_m <= t.radial_error_m and 0 <= axis_error_deg <= t.axis_error_deg)
        entry_angle = math.atan2(math.sin(key_angle_rad), math.cos(key_angle_rad))
        if not self.unlocked:
            if not aligned:
                # Withdrawing before unlock loses engagement and all partial progress.
                self.engaged = self.inserted = False
                self.dwell = self.turn_rad = self.core_turn_rad = 0.
                self.previous_angle = None
            elif not self.engaged:
                # An already-turned key cannot establish an insertion reference.
                if abs(math.degrees(entry_angle)) <= t.entry_angle_deg and abs(math.degrees(core_angle_rad)) <= t.entry_angle_deg:
                    self.dwell += dt
                    if self.dwell >= t.insertion_dwell_s:
                        self.engaged = self.inserted = True
                        self.previous_angle = key_angle_rad
                        self.events.append(dict(event='inserted', time_s=self.time))
                else:
                    self.dwell = 0.
            else:
                delta = math.atan2(math.sin(key_angle_rad-self.previous_angle), math.cos(key_angle_rad-self.previous_angle))
                self.previous_angle = key_angle_rad
                if abs(math.degrees(delta)) > t.maximum_step_deg:
                    self.engaged = self.inserted = False
                    self.dwell = self.turn_rad = self.core_turn_rad = 0.
                    self.previous_angle = None
                else:
                    self.turn_rad -= delta
                    self.core_turn_rad = -core_angle_rad
                    if (math.degrees(self.turn_rad) >= t.turn_deg and
                        math.degrees(self.core_turn_rad) >= t.turn_deg and
                        abs(math.degrees(self.turn_rad-self.core_turn_rad)) <= t.core_tracking_error_deg):
                        self.unlocked = True
                        self.events.append(dict(event='unlocked', time_s=self.time))
        if self.unlocked:
            self.open_dwell = self.open_dwell + dt if shackle_open_m >= t.shackle_open_m else 0.
            if self.open_dwell >= t.open_dwell_s and not self.opened:
                self.opened = True
                self.events.append(dict(event='shackle_open', time_s=self.time))
        self.last = dict(depth_m=depth_m, radial_error_m=radial_error_m, axis_error_deg=axis_error_deg,
                         key_angle_rad=key_angle_rad, core_angle_rad=core_angle_rad, shackle_open_m=shackle_open_m)
        return self.report()

    def report(self):
        checks = dict(inserted_before_turn=self.inserted, clockwise_turn=self.unlocked,
                      core_unlocked=self.unlocked, shackle_open=self.opened)
        return dict(contract_version=VERSION, success_contract_version=VERSION,
                    success=all(checks.values()), success_checks=checks,
                    mechanism_state=dict(engaged=self.engaged, clockwise_turn_deg=math.degrees(self.turn_rad),
                                         core_clockwise_turn_deg=math.degrees(self.core_turn_rad),
                                         unlocked=self.unlocked, opened=self.opened, **self.last),
                    mechanism_events=list(self.events), thresholds=asdict(self.thresholds))
