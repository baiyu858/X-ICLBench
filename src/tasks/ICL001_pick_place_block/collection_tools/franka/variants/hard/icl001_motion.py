"""Pure trajectory sampling helpers; importing this module never launches Isaac."""
import numpy as np


def action_targets(positions, physics_dt, fps):
    """Sample a planner trajectory at action rate and always include its endpoint."""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or len(positions) == 0 or not np.isfinite(positions).all():
        raise ValueError('Expected nonempty finite [samples, joints] trajectory')
    if physics_dt <= 0 or fps <= 0:
        raise ValueError('Timesteps must be positive')
    times = np.arange(len(positions)) * physics_dt
    duration = times[-1]
    ticks = np.arange(int(np.ceil(duration * fps)) + 1) / fps
    return np.column_stack([np.interp(np.minimum(ticks, duration), times, col)
                            for col in positions.T])
