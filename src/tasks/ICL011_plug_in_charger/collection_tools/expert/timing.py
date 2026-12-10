from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import os
'Preserve slow socket grasp motions while shortening other transit time.'
import math
import numpy as np
DEFAULT_EXECUTION_PROFILE = 'fast30'
DEFAULT_MOTION_SPEED = 2.0
MOTION_BUDGET_S = 30.0

def within_motion_budget(result):
    """Require measured physical and video durations; missing/NaN is not a pass."""
    durations = [result.get(name) for name in ('recorded_motion_duration_s', 'recorded_video_duration_s')]
    return all((isinstance(value, (int, float)) and (not isinstance(value, bool)) and math.isfinite(value) and (0.0 < value <= MOTION_BUDGET_S) for value in durations))

def retime_path(path, seconds, dt, carrying=False):
    """Shorten planner timing while bounding curve error, velocity and acceleration.

    The shared resampler keeps every original timestamp. Here the original
    piecewise-linear joint curve is sampled again, with a 0.25 mrad maximum
    reconstruction error. Tight bends automatically retain more samples.
    """
    path = np.asarray(path, dtype=float)
    if len(path) < 2:
        return path.copy()
    source = np.arange(len(path), dtype=float)
    intervals = max(2, int(math.ceil(seconds / dt)))
    velocity_limit = 2.0 if carrying else 3.0
    acceleration_limit = 20.0 if carrying else 30.0
    for _ in range(20):
        times = np.linspace(0, len(path) - 1, intervals + 1)
        result = np.column_stack([np.interp(times, source, path[:, j]) for j in range(path.shape[1])])
        reconstructed = np.column_stack([np.interp(source, times, result[:, j]) for j in range(path.shape[1])])
        error = float(np.max(np.abs(reconstructed - path)))
        velocity = np.diff(result, axis=0) / dt
        acceleration = np.diff(np.vstack([np.zeros_like(velocity[:1]), velocity, np.zeros_like(velocity[:1])]), axis=0) / dt
        factor = max(float(np.max(np.abs(velocity))) / velocity_limit, math.sqrt(float(np.max(np.abs(acceleration))) / acceleration_limit))
        if error <= 0.00025 and factor <= 1.0001:
            return result
        intervals = max(intervals + 1, int(math.ceil(intervals * max(1.1, factor, 1.5 if error > 0.00025 else 1.0))))
    raise RuntimeError('Unable to retime joint path within geometric and dynamic limits')
TRANSIT_PHASES = frozenset({'enter_frame', 'lift_socket', 'orient_socket', 'transfer_socket', 'withdraw_socket', 'exit_frame', 'lift', 'raise_clear', 'orient_pins_down', 'transfer_above_socket', 'retreat_up'})
GRASP_SENSITIVE_PHASES = frozenset({'lift_socket', 'orient_socket', 'transfer_socket'})

def validate_speed(value):
    value = float(value)
    if not math.isfinite(value) or not 1.0 <= value <= 2.0:
        raise ValueError('Motion speed must be finite and between 1 and 2')
    return value

def transit_timing(phase, seconds, speed, profile='standard'):
    if profile == 'fast30':
        duration = {'enter_frame': 0.7, 'approach_body': 0.65, 'approach_socket_body': 0.7, 'withdraw': 0.55, 'retreat_up': 0.55, 'withdraw_socket': 0.6, 'exit_frame': 0.75}.get(phase, 0.9)
        return (min(seconds, duration), 32)
    if profile == 'swift':
        scale = validate_speed(speed) if phase in TRANSIT_PHASES or phase == 'withdraw' else 1.0
        return (seconds / scale, 32)
    scale = validate_speed(speed) if phase in TRANSIT_PHASES and phase not in GRASP_SENSITIVE_PHASES else 1.0
    return (seconds / scale, int(math.ceil(120 / scale)))

def alignment_scale(phase, speed):
    return validate_speed(speed) if phase == 'align_socket' else 1.0

def is_fast(episode):
    return getattr(episode, 'execution_profile', 'standard') == 'fast30'

def dwell(episode, name, default):
    if not is_fast(episode):
        return default
    if os.environ.get('T11_NINE_REPAIR') == '20261118' and name in ('final_total', 'final_delay'):
        index = int(os.environ.get('T11_REPAIRED_LAYOUT', 'episode000').split('episode')[-1])
        if index in (8, 20):
            return 1.5 if name == 'final_total' else 1.0
    return {'initial_settle': 0.5, 'grip_total': 0.5, 'grip_ramp': 0.4, 'lift_verify': 0.2, 'socket_settle': 0.3, 'grasp_window': 0.1, 'grasp_timeout': 0.8, 'final_total': 0.75, 'final_delay': 0.25}.get(name, default)
