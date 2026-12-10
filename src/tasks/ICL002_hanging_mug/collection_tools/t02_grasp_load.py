"""Measured load-bearing gate independent of cup-rim point displacement."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation

def load_bearing_report(samples, dt):
    if not samples:
        return dict(passed=False, reason='No load-bearing observations')
    root = np.asarray([s['root_lift_m'] for s in samples])
    clearance = np.asarray([s['table_clearance_m'] for s in samples])
    drift = np.asarray([s['grasp_drift_m'] for s in samples])
    positions = np.asarray([s['position_m'] for s in samples])
    rotations = Rotation.from_quat(np.roll([s['quaternion_wxyz'] for s in samples], -1, axis=1))
    position_excursion = float(np.linalg.norm(positions - positions[-1], axis=1).max())
    angle_excursion = float(np.degrees((rotations[-1].inv() * rotations).magnitude()).max())
    finite = all((np.isfinite(a).all() for a in (root, clearance, drift, positions)))
    passed = finite and len(samples) * dt >= 0.48 - 1e-09 and (root.min() >= 0.01) and (clearance.min() >= 0.003) and (drift.max() <= 0.004) and (position_excursion <= 0.002) and (angle_excursion <= 3.0)
    return dict(passed=bool(passed), hold_seconds=len(samples) * dt, minimum_root_lift_m=float(root.min()), minimum_table_clearance_m=float(clearance.min()), maximum_grasp_drift_m=float(drift.max()), position_excursion_m=position_excursion, angle_excursion_deg=angle_excursion, limits=dict(root_lift_m=0.01, table_clearance_m=0.003, grasp_drift_m=0.004, position_excursion_m=0.002, angle_excursion_deg=3.0, hold_seconds=0.48))
