"""Wait for measured pose stability, independent of the initial placement."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

def wait_for_stable_pose(step, pose, dt, *, window_s=0.5, timeout_s=15.0, translation_m=0.0005, rotation_rad=np.deg2rad(0.5)):
    count = max(2, int(np.ceil(window_s / dt)) + 1)
    samples = deque(maxlen=count)
    report = {}
    for index in range(int(np.ceil(timeout_s / dt))):
        step()
        (position, rotation) = pose()
        (position, rotation) = (np.array(position), np.array(rotation))
        if not np.isfinite(position).all() or not np.isfinite(rotation).all():
            raise RuntimeError('Nonfinite hammer pose while waiting for stability')
        samples.append((position, rotation))
        if len(samples) < count:
            continue
        positions = np.array([p for (p, _) in samples])
        span = float(np.max(np.linalg.norm(positions[:, None] - positions[None, :], axis=2)))
        rotations = np.array([r for (_, r) in samples])
        pairwise = rotations[:, None] @ np.swapaxes(rotations[None, :], -1, -2)
        angle = float(np.max(Rotation.from_matrix(pairwise.reshape(-1, 3, 3)).magnitude()))
        report = dict(waited_s=(index + 1) * dt, window_s=(count - 1) * dt, translation_span_m=span, rotation_span_deg=float(np.degrees(angle)))
        if span <= translation_m and angle <= rotation_rad:
            return (position, rotation, dict(report, passed=True))
    raise RuntimeError(f'Hammer still moving after {timeout_s}s; last stability window: {report}')
