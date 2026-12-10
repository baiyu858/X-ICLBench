"""Reduce redundant cuRobo samples without changing the planned route shape."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def limit_angular_speed(samples, kine, dt, angular_speed=0.5):
    """Stretch existing joint segments to bound the carried wrist's rotation."""
    iterator = iter(samples)
    previous = next(iterator)
    previous_rotation = kine.fk(previous)[:3, :3]
    yield previous
    for current in iterator:
        rotation = kine.fk(current)[:3, :3]
        cosine = np.clip((np.trace(previous_rotation.T @ rotation) - 1.0) / 2.0, -1.0, 1.0)
        angle = float(np.arccos(cosine))
        ticks = max(1, int(np.ceil(angle / (angular_speed * dt))))
        for tick in range(1, ticks + 1):
            yield (previous + (current - previous) * (tick / ticks))
        (previous, previous_rotation) = (current, rotation)

def compact_path(path, kine, *, joint_tolerance=0.008, ee_tolerance=0.002):
    """Keep endpoints and bends; bound joint and link6 chord error.

    cuRobo often returns hundreds of nearly collinear joint samples. Execution
    at 250 Hz otherwise spends at least one physics tick on every sample even
    when the speed limit permits a shorter trajectory.
    """
    path = np.asarray(path, float)
    if len(path) < 3:
        return path
    ee = np.asarray([kine.fk(q)[:3, 3] for q in path])
    keep = {0, len(path) - 1}
    pending = [(0, len(path) - 1)]
    while pending:
        (left, right) = pending.pop()
        if right - left <= 1:
            continue
        (q0, q1) = (path[left], path[right])
        segment = q1 - q0
        denominator = float(segment @ segment)
        if denominator < 1e-12:
            progress = np.linspace(0, 1, right - left + 1)[1:-1]
        else:
            progress = np.clip((path[left + 1:right] - q0) @ segment / denominator, 0.0, 1.0)
        q_line = q0 + progress[:, None] * segment
        p_line = ee[left] + progress[:, None] * (ee[right] - ee[left])
        joint_error = np.max(np.abs(path[left + 1:right] - q_line), axis=1) / joint_tolerance
        ee_error = np.linalg.norm(ee[left + 1:right] - p_line, axis=1) / ee_tolerance
        error = np.maximum(joint_error, ee_error)
        worst = int(np.argmax(error))
        if error[worst] > 1:
            middle = left + 1 + worst
            keep.add(middle)
            pending.extend([(left, middle), (middle, right)])
    return path[sorted(keep)]

def smooth_precision_path(path, kine, dt, minimum_steps, *, joint_speed, ee_speed, joint_acceleration=0.7):
    """Quintic rest-to-rest links on the checked joint-space polyline."""
    path = np.asarray(path, float)
    if len(path) < 2 or np.max(np.abs(np.diff(path, axis=0))) < 1e-12:
        yield from path
        return
    minimum_seconds = minimum_steps * dt / max(1, len(path) - 1)
    yield path[0]
    for (a, b) in zip(path, path[1:]):
        delta = b - a
        if np.max(np.abs(delta)) < 1e-12:
            continue
        probes = np.array([kine.fk(a + delta * s)[:3, 3] for s in np.linspace(0, 1, 17)])
        spatial_derivative = float(np.max(np.linalg.norm(np.diff(probes, axis=0), axis=1)) * 16)
        seconds = max(minimum_seconds, 1.875 * np.max(abs(delta)) / joint_speed, 1.875 * spatial_derivative / ee_speed, np.sqrt(5.774 * np.max(abs(delta)) / joint_acceleration))
        ticks = max(2, int(np.ceil(seconds / dt)))
        for t in np.arange(1, ticks + 1) / ticks:
            s = t * t * t * (10 + t * (-15 + 6 * t))
            yield (a + s * delta)

def continuous_native_path(path, kine, dt, minimum_steps, *, joint_speed, ee_speed, joint_acceleration=3.5, angular_speed=1.15):
    """Continuous forward/backward speed scheduling on the native polyline.

    Curvature reduces local speed, instead of stopping at every compacted
    waypoint. The command samples stay on the original native joint segments.
    Uniform-time samples are checked and globally stretched when necessary.
    """
    path = np.asarray(path, float)
    if len(path) < 2 or np.max(np.abs(np.diff(path, axis=0))) < 1e-12:
        return path.copy()
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-10]
    path = path[keep]
    if len(path) < 3:
        samples = list(smooth_precision_path(path, kine, dt, minimum_steps, joint_speed=joint_speed, ee_speed=ee_speed, joint_acceleration=joint_acceleration))
        return np.asarray(list(limit_angular_speed(samples, kine, dt, angular_speed=angular_speed)))
    ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(ds)]
    poses = np.asarray([kine.fk(q) for q in path])
    tangent = np.gradient(path, arc, axis=0)
    curvature = np.gradient(tangent, arc, axis=0)
    joint_derivative = np.maximum(np.max(np.abs(tangent), axis=1), 1e-12)
    ee_derivative = np.maximum(np.linalg.norm(np.gradient(poses[:, :3, 3], arc, axis=0), axis=1), 1e-12)
    cosine = (np.einsum('nij,nij->n', poses[:-1, :3, :3], poses[1:, :3, :3]) - 1.0) / 2.0
    angular_edge = np.arccos(np.clip(cosine, -1.0, 1.0)) / ds
    angular_derivative = np.maximum(np.r_[angular_edge[0], angular_edge], np.r_[angular_edge, angular_edge[-1]])
    speed = np.minimum.reduce([joint_speed / joint_derivative, ee_speed / ee_derivative, angular_speed / np.maximum(angular_derivative, 1e-12), np.sqrt(0.45 * joint_acceleration / np.maximum(np.max(np.abs(curvature), axis=1), 1e-12))])
    acceleration = 0.45 * joint_acceleration / joint_derivative
    speed[0] = speed[-1] = 0.0
    for i in range(1, len(speed)):
        speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * min(acceleration[i - 1:i + 1]) * ds[i - 1]))
    for i in range(len(speed) - 2, -1, -1):
        speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * min(acceleration[i:i + 2]) * ds[i]))
    segment_time = 2 * ds / np.maximum(speed[:-1] + speed[1:], 1e-12)
    clock = np.r_[0.0, np.cumsum(segment_time)]
    seconds = max(clock[-1], minimum_steps * dt, 2 * dt)
    for _ in range(12):
        ticks = max(2, int(np.ceil(seconds / dt)))
        query = np.linspace(0.0, clock[-1], ticks + 1)
        index = np.clip(np.searchsorted(clock, query, side='right') - 1, 0, len(ds) - 1)
        tau = query - clock[index]
        accel = (speed[index + 1] - speed[index]) / segment_time[index]
        progress = arc[index] + speed[index] * tau + 0.5 * accel * tau * tau
        samples = np.column_stack([np.interp(progress, arc, path[:, j]) for j in range(path.shape[1])])
        samples[0] = path[0]
        samples[-1] = path[-1]
        actual = np.asarray([kine.fk(q) for q in samples])
        joint_ratio = np.max(np.abs(np.diff(samples, axis=0))) / dt / joint_speed
        ee_ratio = np.max(np.linalg.norm(np.diff(actual[:, :3, 3], axis=0), axis=1)) / dt / ee_speed
        cosine = (np.einsum('nij,nij->n', actual[:-1, :3, :3], actual[1:, :3, :3]) - 1.0) / 2.0
        angular_ratio = np.max(np.arccos(np.clip(cosine, -1.0, 1.0))) / dt / angular_speed
        padded = np.vstack([samples[0], samples, samples[-1]])
        acceleration_ratio = np.max(np.abs(np.diff(padded, n=2, axis=0))) / dt ** 2 / joint_acceleration
        ratio = max(joint_ratio, ee_ratio, angular_ratio, acceleration_ratio ** 0.6)
        if ratio <= 1.00001:
            return samples
        seconds = ticks * dt * ratio * 1.02
    raise RuntimeError('continuous native timing failed to meet motion limits')
