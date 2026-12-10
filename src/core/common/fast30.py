"""Real-time trajectory retiming and a strict recorded-motion acceptance budget."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import numpy as np
PROFILE = 'fast30'
LIMIT_SECONDS = 30.0
EXECUTION_LIMIT_SECONDS = 29.8

class MotionBudgetExceeded(RuntimeError):
    pass

def enabled(args):
    return getattr(args, 'execution_profile', None) == PROFILE

def check_next_step(episode):
    if not enabled(episode.args) or getattr(episode, 'recorder', None) is None:
        return
    start = episode.result.get('video_start_step', episode.step_count)
    elapsed = (episode.step_count + 1 - start) * episode.physics_dt
    if elapsed > EXECUTION_LIMIT_SECONDS + 1e-09:
        raise MotionBudgetExceeded('fast30: recorded physical execution would exceed the 29.8 second budget')

def finalize(result, episode):
    result['execution_profile'] = PROFILE
    dt = float(episode.physics_dt)
    start = int(result.get('video_start_step', 0))
    seconds = max(0, episode.step_count - start) * dt
    video_seconds = episode.frame_count / 30.0
    result.update(motion_budget_s=LIMIT_SECONDS, video_fps=30, recorded_motion_duration_s=seconds, recorded_video_duration_s=video_seconds, within_motion_budget=episode.frame_count > 0 and max(seconds, video_seconds) <= LIMIT_SECONDS + 1e-09)
    if not result['within_motion_budget']:
        result['success'] = False
        result.setdefault('failure_reasons', []).append('fast30: missing recording or physical/video duration exceeds 30 seconds')

def validate_budget(result):
    """Recompute the budget; never trust a saved success/within-budget flag alone."""
    if result.get('execution_profile') != PROFILE:
        raise ValueError('Remaining episodes require the fast30 execution profile')
    dt = float(result.get('physics_dt_s', 0))
    frames = result.get('video_frames', 0)
    fps = result.get('video_fps')
    start = result.get('video_start_step')
    steps = result.get('steps_completed')
    if not isinstance(frames, int) or not 1 <= frames <= 900 or fps != 30 or (not math.isclose(dt, 0.004, abs_tol=1e-12)) or (not isinstance(start, int)) or (not isinstance(steps, int)) or (steps < start):
        raise ValueError('fast30: invalid 250 Hz physics / 30 FPS recording metadata')
    physical = (steps - start) * dt
    values = [physical, frames / fps, result.get('recorded_motion_duration_s'), result.get('recorded_video_duration_s')]
    if any((not isinstance(v, (int, float)) or not math.isfinite(v) or (not 0 <= v <= 30.0 + 1e-09) for v in values)):
        raise ValueError('fast30: physical execution and every video must be <=30 seconds')
    if not math.isclose(values[0], values[2], abs_tol=1e-09) or not math.isclose(values[1], values[3], abs_tol=1e-09):
        raise ValueError('fast30: duration metadata disagrees with the recorded clock')
    return dict(physical_seconds=physical, video_seconds=frames / fps, max_frames=900)

def retime_path(path, seconds, dt, *, carrying=False, contact=False, velocity_limit=None, acceleration_limit=None):
    """Resample time while bounding error to the collision-checked joint curve.

    Native physics/FPS and endpoint positions stay fixed. This executes fewer
    real motor steps instead of changing playback speed or retaining a slow
    planner's original number of samples as an implicit duration floor.
    """
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 6 or (not len(path)) or (not np.isfinite(path).all()):
        raise ValueError('fast30 requires a finite native six-joint path')
    if not math.isfinite(seconds) or seconds <= 0 or dt <= 0:
        raise ValueError('Invalid motion duration or physics step')
    if len(path) == 1:
        return np.repeat(path, max(2, math.ceil(seconds / dt) + 1), axis=0)
    velocity_limit = float(velocity_limit if velocity_limit is not None else 1.2 if contact else 1.8 if carrying else 3.0)
    acceleration_limit = float(acceleration_limit if acceleration_limit is not None else 16.0 if contact else 24.0 if carrying else 60.0)
    if not all((math.isfinite(v) and v > 0 for v in (velocity_limit, acceleration_limit))):
        raise ValueError('Invalid commanded motor velocity/acceleration limit')
    source = np.arange(len(path), dtype=float)
    intervals = max(2, math.ceil(seconds / dt))
    for _ in range(30):
        times = np.linspace(0, len(path) - 1, intervals + 1)
        out = np.column_stack([np.interp(times, source, path[:, j]) for j in range(6)])
        reconstruction = np.column_stack([np.interp(source, times, out[:, j]) for j in range(6)])
        error = float(np.max(np.abs(reconstruction - path)))
        velocity = np.diff(out, axis=0) / dt
        acceleration = np.diff(np.vstack([np.zeros_like(velocity[:1]), velocity, np.zeros_like(velocity[:1])]), axis=0) / dt
        ratio = max(float(np.max(np.abs(velocity))) / velocity_limit, math.sqrt(float(np.max(np.abs(acceleration))) / acceleration_limit))
        if error <= 0.00025 and ratio <= 1.000001:
            return out
        intervals = max(intervals + 1, math.ceil(intervals * max(1.05, ratio, 1.25 if error > 0.00025 else 1.0)))
    raise RuntimeError('fast30 path cannot satisfy geometric and dynamic bounds')
