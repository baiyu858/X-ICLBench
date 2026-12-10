"""Rim pinch geometry and measured stable-stack acceptance (CPU-only)."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
TCP = np.array([0.151, 0.0, -0.000244])
OPEN = 0.044
CLOSED = 0.0
HOLD = CLOSED
CLEAN_FAST_MAX_SECONDS = 24.0

def separated_convex_vertices(first, second, axes, margin=0.002):
    """A separating projection proves clearance; failure stays conservative.

    Testing only some axes can reject a safe pair, but cannot accept an
    intersecting pair. No hollow-bowl contact exemptions are introduced.
    """
    axes = np.asarray(axes, float)
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-09] / lengths[lengths > 1e-09, None]
    if not len(axes):
        return False
    a = np.asarray(first) @ axes.T
    b = np.asarray(second) @ axes.T
    return bool(np.any((a.min(0) > b.max(0) + margin) | (b.min(0) > a.max(0) + margin)))

def duration_check(result):
    """Hard data must match the clean fast duration envelope, not wall time."""
    steps = result.get('steps_completed')
    dt = result.get('physics_dt_s')
    valid = isinstance(steps, (int, float)) and (not isinstance(steps, bool)) and isinstance(dt, (int, float)) and (not isinstance(dt, bool)) and np.isfinite(steps) and np.isfinite(dt) and (steps > 0) and (dt > 0)
    seconds = float(steps * dt) if valid else None
    return dict(passed=bool(valid and seconds <= CLEAN_FAST_MAX_SECONDS), duration_s=seconds, maximum_duration_s=CLEAN_FAST_MAX_SECONDS, reference='ICL062 clean fast: 73 episodes, median 19.464 s, maximum 23.960 s')

def bowl_grasp(center, angle_deg):
    angle = np.radians(angle_deg)
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    rotation = np.column_stack([down, radial, np.cross(down, radial)])
    point = np.asarray(center) + 0.071 * radial + np.array([0, 0, 0.022])
    return (point, rotation)

def bowl_side_grasp(center, angle_deg, arm_index):
    """Pinch one short arc of the rim, approaching from the arm's outer side."""
    angle = np.radians(angle_deg)
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    tangent = np.array([-np.sin(angle), np.cos(angle), 0.0])
    forward = (1 if arm_index == 0 else -1) * 0.65 * tangent + np.array([0.0, 0.0, -0.7599342077])
    forward /= np.linalg.norm(forward)
    rotation = np.column_stack([forward, radial, np.cross(forward, radial)])
    point = np.asarray(center) + 0.071 * radial + np.array([0.0, 0.0, 0.022])
    pregrasp = point - 0.085 * forward
    return (point, rotation, pregrasp)

def evaluate_stack(samples, *, dt, released, parked, lifted_labels=(), require_lifts=True, required_lift_labels=('bowl0', 'bowl2')):
    """Require a full one-second window, low velocities and plausible nesting.

    This geometric/velocity gate complements the native reward. It is not a
    force-sensor claim; contact/nesting is also exercised by the gravity pilot.
    """
    checks = dict(full_stability_window=len(samples) >= round(1 / dt) + 1, released=bool(released), robots_parked=bool(parked), physical_lifts_verified=set(lifted_labels) >= set(required_lift_labels) if require_lifts else True, aligned=True, upright=True, nested_heights=True, supported=True, stationary=True, no_interpenetration=True)
    orders = []
    for row in samples:
        ordered = sorted(row, key=lambda k: row[k]['position_m'][2])
        orders.append(tuple(ordered))
        positions = np.array([row[k]['position_m'] for k in ordered])
        if len(positions) != 3 or not np.isfinite(positions).all():
            checks['aligned'] = False
            continue
        pitch = np.diff(positions[:, 2])
        checks['aligned'] &= bool(np.max(np.linalg.norm(positions[:, :2] - positions[0, :2], axis=1)) < 0.018)
        checks['nested_heights'] &= bool(np.all((pitch >= 0.012) & (pitch <= 0.055)))
        checks['no_interpenetration'] &= bool(np.all(pitch >= 0.012))
        checks['supported'] &= bool(abs(positions[0, 2] - 0.795) < 0.008)
        for state in row.values():
            r = Rotation.from_quat(np.roll(state['quaternion_wxyz'], -1)).as_matrix()
            checks['upright'] &= bool(r[2, 2] > np.cos(np.radians(10)))
            checks['stationary'] &= bool(np.linalg.norm(state['linear_velocity_m_s']) < 0.012 and np.linalg.norm(state['angular_velocity_rad_s']) < 0.15)
    checks['consistent_order'] = bool(orders) and len(set(orders)) == 1
    checks['success'] = all(checks.values())
    return checks
