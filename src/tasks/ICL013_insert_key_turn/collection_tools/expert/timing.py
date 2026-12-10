"""T13 simulation clock and video sampling contract."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
PHYSICS_HZ = 250
PHYSICS_DT = 1 / PHYSICS_HZ
VIDEO_FPS = 30

def validate_capture_clock(timeline, result):
    """Frames use the first physics tick at/after each ideal video deadline."""
    if not math.isclose(result.get('physics_dt_s', 0), PHYSICS_DT, abs_tol=1e-12) or not math.isclose(result.get('state_hz', 0), PHYSICS_HZ, abs_tol=1e-09):
        raise ValueError('T13 requires a 250 Hz physics/state clock')
    if not timeline:
        raise ValueError('Empty video timeline')
    start = result.get('video_start_step', timeline[0]['step'])
    previous = -1
    for (index, row) in enumerate(timeline):
        (step, timestamp) = (row['step'], row['time_s'])
        expected = start + math.ceil(index * PHYSICS_HZ / VIDEO_FPS - 1e-09)
        if not isinstance(step, int) or step != expected or step <= previous or (not math.isfinite(timestamp)) or (not math.isclose(timestamp, step * PHYSICS_DT, abs_tol=1e-08)):
            raise ValueError('Timeline is not a synchronized 30 fps simulation clock')
        previous = step

def validate_physics_trajectory(path, result, timeline):
    """Check every recorded physical tick, including its correspondence to video."""
    import json
    count = 0
    with path.open() as stream:
        for (index, line) in enumerate(stream):
            row = _public_loads(line)
            if row.get('step') != index or not math.isfinite(row.get('time_s', float('nan'))) or (not math.isclose(row['time_s'], index * PHYSICS_DT, abs_tol=1e-08)):
                raise ValueError(f'Physics trajectory is not continuous at 250 Hz: row {index}')
            count += 1
    if count == 0 or timeline[-1]['step'] >= count or result.get('steps_completed', count - 1) != count - 1:
        raise ValueError('Physics trajectory is incomplete or does not cover the video')
    return dict(physics_hz=PHYSICS_HZ, physics_dt_s=PHYSICS_DT, trajectory_rows=count, video_sampling='first physics tick at or after each 30 fps deadline')
