"""Source retimer generalized only from six X5 to seven Panda joints."""
import math
import numpy as np

def retime_path(path, seconds, dt, *, carrying=False, contact=False, velocity_limit=None, acceleration_limit=None):
    """Resample time while bounding error to the collision-checked joint curve.

    Native physics/FPS and endpoint positions stay fixed. This executes fewer
    real motor steps instead of changing playback speed or retaining a slow
    planner's original number of samples as an implicit duration floor.
    """
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 7 or not len(path) or not np.isfinite(path).all():
        raise ValueError('fast30 requires a finite native seven-joint path')
    if not math.isfinite(seconds) or seconds <= 0 or dt <= 0:
        raise ValueError('Invalid motion duration or physics step')
    if len(path) == 1:
        return np.repeat(path, max(2, math.ceil(seconds/dt)+1), axis=0)
    velocity_limit = float(velocity_limit if velocity_limit is not None else (1.2 if contact else 1.8 if carrying else 3.))
    acceleration_limit = float(acceleration_limit if acceleration_limit is not None else (16. if contact else 24. if carrying else 60.))
    if not all(math.isfinite(v) and v>0 for v in (velocity_limit,acceleration_limit)):
        raise ValueError('Invalid commanded motor velocity/acceleration limit')
    source = np.arange(len(path), dtype=float)
    intervals = max(2, math.ceil(seconds/dt))
    for _ in range(30):
        times = np.linspace(0, len(path)-1, intervals+1)
        out = np.column_stack([np.interp(times, source, path[:,j]) for j in range(7)])
        reconstruction = np.column_stack([np.interp(source, times, out[:,j]) for j in range(7)])
        error = float(np.max(np.abs(reconstruction-path)))
        velocity = np.diff(out,axis=0)/dt
        acceleration = np.diff(np.vstack([np.zeros_like(velocity[:1]),velocity,
                                          np.zeros_like(velocity[:1])]),axis=0)/dt
        ratio = max(float(np.max(np.abs(velocity)))/velocity_limit,
                    math.sqrt(float(np.max(np.abs(acceleration)))/acceleration_limit))
        if error <= .00025 and ratio <= 1.000001:
            return out
        intervals = max(intervals+1, math.ceil(intervals*max(1.05,ratio,1.25 if error>.00025 else 1.)))
    raise RuntimeError('fast30 path cannot satisfy geometric and dynamic bounds')
