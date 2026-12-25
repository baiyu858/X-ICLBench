"""User-authorized V9 motion and physical acceptance tolerances (SI units).

Hardware, collision geometry, frozen provenance and storage validation are
deliberately separate from task-performance tolerances.
"""
VERSION = 'relaxed_motion_and_nesting_v9_20261115'
ENTRY_POSITION_M = .010
CONTACT_POSITION_M = .010
OTHER_POSITION_M = .020
JOINT_ERROR_RAD = .060
ENTRY_ANGLE_DEG = 3.
CONSECUTIVE_SAMPLES = 2
SETTLE_TIMEOUT_S = 3.
PLAN_XY_M = .010
PLAN_ANGLE_DEG = 4.
PLAN_Z_REVERSE_STEP_M = .001
PLAN_Z_REVERSE_TOTAL_M = .005
PLAN_ENDPOINT_M = .010
MEASURED_XY_M = .015
MEASURED_ANGLE_DEG = 8.
DEPARTURE_XY_M = .015
MEASURED_Z_REVERSE_STEP_M = .003
MEASURED_Z_REVERSE_TOTAL_M = .010
MIN_LIFT_M = .025
PREPLACE_MIN_HEIGHT_M = .050
STACK_XY_M = .025
NEST_PITCH_MIN_M = .008
NEST_PITCH_MAX_M = .065
UPRIGHT_DEG = 20.
SUPPORT_ERROR_M = .015
DRIFT_M = .015
LINEAR_SPEED_MPS = .040
ANGULAR_SPEED_RADPS = .50
GRIPPER_OPEN_FRACTION = .70
HOME_JOINT_RAD = .060


def as_dict():
    return {'version': VERSION, **{k: v for k, v in globals().items()
                                  if k.isupper() and k != 'VERSION'}}


def tracking_limits(phase):
    precise = phase in ('approach', 'carry')
    strict = phase in ('grasp', 'lift', 'place', 'retreat')
    return dict(position_m=ENTRY_POSITION_M if precise else CONTACT_POSITION_M if strict else OTHER_POSITION_M,
                joint_rad=JOINT_ERROR_RAD, orientation_deg=ENTRY_ANGLE_DEG if precise else None)


def tracking_passed(phase, position_m, joint_rad, orientation_deg):
    limits = tracking_limits(phase)
    return (position_m <= limits['position_m'] and joint_rad <= limits['joint_rad']
            and (limits['orientation_deg'] is None or orientation_deg <= limits['orientation_deg']))


def nesting_pair_passed(xy_m, pitch_m):
    return xy_m <= STACK_XY_M and NEST_PITCH_MIN_M <= pitch_m <= NEST_PITCH_MAX_M
