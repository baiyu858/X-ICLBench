"""Task-local transit speedup without discarding native collision-checked knots."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import numpy as np
from core.common.curobo_planning import resample_path

def smooth_arclength_path(path, steps):
    path = np.asarray(path, float)
    if len(path) < 2:
        return np.repeat(path, max(1, steps), axis=0)
    distance = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(path, axis=0)), axis=1))]
    if distance[-1] < 1e-10:
        return np.repeat(path[:1], max(2, steps + 1), axis=0)
    progress = np.linspace(0.0, 1.0, max(2, steps + 1))
    eased = progress ** 3 * (10.0 - 15.0 * progress + 6.0 * progress ** 2)
    query = eased * distance[-1]
    return np.column_stack([np.interp(query, distance, path[:, j]) for j in range(6)])

def motion_path(env, path, seconds, phase, carried=None, kine=None):
    from core.common.fast30 import enabled, retime_path
    if enabled(env.args):
        contact = phase.startswith(('grasp_', 'trial_lift', 'insert_key', 'turn_key', 'set_down_open_lock_contact'))
        duration = max(0.12, seconds * (0.7 if contact else 0.32))
        velocity_limit = 1.5 if contact else 2.2 if carried is not None else 3.6
        acceleration_limit = 28.0 if contact else 32.0 if carried is not None else 90.0
        retimed = retime_path(path, duration, env.physics_dt, carrying=carried is not None, contact=contact, velocity_limit=velocity_limit, acceleration_limit=acceleration_limit)
        env.result.setdefault('motion_timing', []).append(dict(phase=phase, requested_seconds=float(seconds), actual_seconds=(len(retimed) - 1) * env.physics_dt, native_knots=len(path), executed_knots=len(retimed), execution_profile='fast30', carried_object=carried, velocity_limit_rad_s=velocity_limit, acceleration_limit_rad_s2=acceleration_limit))
        return retimed
    scale = float(getattr(env.args, 'motion_time_scale', 0.6))
    if not 0.4 <= scale <= 1.0:
        raise ValueError('motion_time_scale must be in [0.4, 1]')
    protected = phase.startswith(('trial_lift', 'grasp_', 'turn_key', 'insert_key', 'retreat_after_release', 'carry_open_lock', 'orient_open_lock', 'set_down_open_lock', 'recover_open_lock'))
    original_knots = len(path)
    transit_scale = scale * 0.8 if phase == 'return_to_origin' else scale
    duration = seconds if protected else max(0.25, seconds * transit_scale)
    steps = max(1, int(math.ceil(duration / env.physics_dt)))
    velocity_limit = 1.2 if carried is not None else 1.4 if phase.startswith(('retreat_after_release', 'return_to_origin')) else 2.8
    if carried is not None:
        velocity_limit = min(velocity_limit, 0.75)
    acceleration_limit = 12.0 if carried is not None else 120.0
    for attempt in range(16):
        retimed = resample_path(path, steps)
        padded = np.vstack([retimed[0], retimed, retimed[-1]])
        velocity = np.diff(padded, axis=0) / env.physics_dt
        acceleration = np.diff(velocity, axis=0) / env.physics_dt
        peak_v = float(np.max(np.abs(velocity), initial=0.0))
        peak_a = float(np.max(np.abs(acceleration), initial=0.0))
        if peak_v <= velocity_limit + 1e-06 and peak_a <= acceleration_limit + 1e-06:
            break
        factor = max(1.05, peak_v / velocity_limit, math.sqrt(peak_a / acceleration_limit))
        steps = int(math.ceil(max(steps, len(retimed) - 1) * factor))
    else:
        raise RuntimeError('Native path could not be retimed within held-object motion limits')
    env.result.setdefault('motion_timing', []).append(dict(phase=phase, requested_seconds=float(seconds), minimum_seconds=float(duration), actual_seconds=(len(retimed) - 1) * env.physics_dt, native_knots=len(path), executed_knots=len(retimed), original_native_knots=original_knots, carried_object=carried, peak_joint_velocity_rad_s=peak_v, peak_joint_acceleration_rad_s2=peak_a, velocity_limit_rad_s=velocity_limit, acceleration_limit_rad_s2=acceleration_limit))
    return retimed
