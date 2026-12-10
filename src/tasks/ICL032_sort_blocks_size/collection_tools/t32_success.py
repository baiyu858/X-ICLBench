"""Success contract for T32 (sort five blocks from small to large).

The official RoboDojo inventory has no T32 evaluator.  This module deliberately
keeps the contract independent from the controller: a collector can pass the
last physics frames (or one final frame) and receive structured failure reasons.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
from typing import Any, Mapping, Sequence
import numpy as np
SUCCESS_CONTRACT_VERSION = 't32_sort_blocks_size_curobo_v2'
STABILITY_WINDOW = 121
STABILITY_SECONDS = 4.0
TARGET_TOLERANCE_M = 0.035
TABLE_Z_TOLERANCE_M = 0.008
MAX_DRIFT_M = 0.003
MAX_SPEED_MPS = 0.015
MAX_ANGULAR_SPEED_RADPS = 0.2
MIN_GAP_M = 0.004

def _vec(value: Any, n: int=3) -> np.ndarray:
    a = np.asarray(value, dtype=float).reshape(-1)
    if len(a) < n:
        raise ValueError('expected a vector with at least %d values' % n)
    return a[:n]

def _block_map(frame: Mapping[str, Any]) -> Mapping[str, Any]:
    blocks = frame.get('blocks', frame.get('objects', frame))
    if isinstance(blocks, Mapping):
        return blocks
    return {str(i): value for (i, value) in enumerate(blocks)}

def _state(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {'position': value}

def _up_axis(item: Mapping[str, Any]) -> np.ndarray | None:
    """Return the world Z projection of an object's local Z axis."""
    q = item.get('quaternion_wxyz', item.get('quaternion', item.get('orientation')))
    if q is None:
        return None
    q = _vec(q, 4)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    (w, x, y, z) = q
    return np.asarray((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dtype=float)

def _positions(samples: Sequence[Mapping[str, Any]], name: str) -> np.ndarray:
    out = []
    for frame in samples:
        item = _block_map(frame).get(name)
        if item is None:
            raise KeyError(name)
        item = _state(item)
        position = item.get('position', item.get('pos', item.get('xyz')))
        out.append(_vec(position))
    return np.asarray(out, dtype=float)

def _layout_info(layout: Mapping[str, Any]):
    blocks = list(layout.get('blocks', []))
    if not blocks:
        raise ValueError('layout.blocks is empty')
    by_name = {b['name']: b for b in blocks}
    return (blocks, by_name)

def evaluate_sorting(samples: Sequence[Mapping[str, Any]] | Mapping[str, Any], *, layout: Mapping[str, Any], table_z: float=0.765, stability_window: int=STABILITY_WINDOW, target_tolerance_m: float=TARGET_TOLERANCE_M, require_release: bool=True) -> dict[str, Any]:
    """Evaluate the T32 final state and return a serialisable result.

    ``samples`` is a sequence of frames.  Each frame may contain
    ``blocks: {name: {position, velocity, angular_velocity}}`` and optional
    ``gripper_open``/``gripper_retreated`` flags.  A single frame is accepted
    for offline layout checks, but then receives ``insufficient_stability_window``.
    """
    if isinstance(samples, Mapping):
        samples = [samples]
    samples = list(samples)
    failures: list[str] = []
    (blocks, by_name) = _layout_info(layout)
    if len(samples) < stability_window:
        failures.append('insufficient_stability_window')
    if not samples:
        return {'success': False, 'failure_reasons': ['no_samples'], 'success_contract_version': SUCCESS_CONTRACT_VERSION}
    if all(('timestamp' in frame for frame in samples)):
        times = np.asarray([frame['timestamp'] for frame in samples], dtype=float)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            failures.append('invalid_stability_timeline')
            window = samples[-stability_window:]
        else:
            first = max(0, int(np.searchsorted(times, times[-1] - STABILITY_SECONDS, side='right')) - 1)
            window = samples[first:]
            if times[-1] - times[first] < STABILITY_SECONDS - 1e-08:
                failures.append('insufficient_stability_duration')
    else:
        failures.append('missing_stability_timestamps')
        window = samples[-stability_window:]
    if require_release:
        release_values = [f.get('gripper_open') for f in window if 'gripper_open' in f]
        if release_values and (not all((bool(v) for v in release_values))):
            failures.append('gripper_not_released')
        retreat_values = [f.get('gripper_retreated') for f in window if 'gripper_retreated' in f]
        if retreat_values and (not all((bool(v) for v in retreat_values))):
            failures.append('gripper_not_retreated')
        robot_values = [f.get('robot_back_to_origin') for f in window if 'robot_back_to_origin' in f]
        if robot_values and (not all((bool(v) for v in robot_values))):
            failures.append('robot_not_back_to_origin')
    metrics: dict[str, Any] = {'success_contract_version': SUCCESS_CONTRACT_VERSION}
    final = samples[-1]
    final_map = _block_map(final)
    positions: dict[str, np.ndarray] = {}
    for b in blocks:
        name = b['name']
        try:
            p = _positions(window, name)
        except (KeyError, ValueError, TypeError):
            failures.append('missing_block_state:%s' % name)
            continue
        if not np.isfinite(p).all():
            failures.append('invalid_physics_state:%s' % name)
            continue
        positions[name] = p
        target = _vec([*b['target_xy'], table_z])
        xy_error = float(np.linalg.norm(p[-1, :2] - target[:2]))
        metrics['target_error_%s_m' % name] = xy_error
        if xy_error > target_tolerance_m:
            failures.append('outside_target_slot:%s' % name)
        extents = b.get('effective_extents_m')
        half_height = float(extents[2]) / 2.0 if extents else 0.035 * float(b.get('scale', [1, 1, 1])[2])
        expected_z = table_z + half_height
        if abs(float(p[-1, 2]) - expected_z) > TABLE_Z_TOLERANCE_M:
            failures.append('not_on_table:%s' % name)
        orientation = _up_axis(_state(final_map.get(name, {})))
        if orientation is not None and float(orientation[2]) < math.cos(math.radians(15.0)):
            failures.append('block_not_upright:%s' % name)
        drift = float(np.linalg.norm(np.ptp(p, axis=0)))
        metrics['drift_%s_m' % name] = drift
        if drift > MAX_DRIFT_M:
            failures.append('not_stable:%s' % name)
        item = _state(_block_map(final).get(name, {}))
        velocity = item.get('velocity', item.get('linear_velocity'))
        if velocity is not None and np.linalg.norm(_vec(velocity)) > MAX_SPEED_MPS:
            failures.append('linear_motion:%s' % name)
        angular = item.get('angular_velocity', item.get('angular_speed'))
        if angular is not None:
            angular_norm = abs(float(angular)) if np.asarray(angular).ndim == 0 else np.linalg.norm(_vec(angular))
            if angular_norm > MAX_ANGULAR_SPEED_RADPS:
                failures.append('angular_motion:%s' % name)
        for sample in window:
            observed = _state(_block_map(sample).get(name, {}))
            linear = observed.get('velocity', observed.get('linear_velocity'))
            omega = observed.get('angular_velocity', observed.get('angular_speed'))
            if linear is None or omega is None:
                failures.append('missing_velocity_state:%s' % name)
                continue
            if not np.isfinite(_vec(linear)).all() or not np.isfinite(np.asarray(omega)).all():
                failures.append('invalid_velocity_state:%s' % name)
            elif np.linalg.norm(_vec(linear)) > MAX_SPEED_MPS:
                failures.append('linear_motion:%s' % name)
            if np.linalg.norm(np.asarray(omega)) > MAX_ANGULAR_SPEED_RADPS:
                failures.append('angular_motion:%s' % name)
    ordered = sorted(blocks, key=lambda b: int(b.get('size_rank', b.get('target_slot', 0))))
    if positions:
        ys = [float(positions[b['name']][-1, 1]) for b in ordered if b['name'] in positions]
        if len(ys) == len(ordered) and max(ys) - min(ys) > 0.035:
            failures.append('row_not_aligned')
        xs = [float(positions[b['name']][-1, 0]) for b in ordered if b['name'] in positions]
        target_xs = [float(b['target_xy'][0]) for b in ordered]
        if len(xs) == len(ordered) and any((xs[i] >= xs[i + 1] for i in range(len(xs) - 1))):
            failures.append('wrong_left_to_right_order')
        if len(xs) == len(ordered) and any((abs(xs[i] - target_xs[i]) > target_tolerance_m for i in range(len(xs)))):
            failures.append('size_rank_not_in_target_slot')
        for (left, right) in zip(ordered, ordered[1:]):
            if left['name'] not in positions or right['name'] not in positions:
                continue
            gap = float(positions[right['name']][-1, 0] - positions[left['name']][-1, 0])
            le = left.get('effective_extents_m')
            re = right.get('effective_extents_m')
            footprint = (float(le[0]) + float(re[0])) / 2.0 if le and re else 0.035 * (float(left.get('scale', [1, 1, 1])[0]) + float(right.get('scale', [1, 1, 1])[0]))
            if gap < footprint + MIN_GAP_M:
                failures.append('insufficient_neighbor_gap:%s:%s' % (left['name'], right['name']))
    failures = list(dict.fromkeys(failures))
    metrics.update({'success': not failures, 'failure_reasons': failures, 'stable_duration_s': float(window[-1].get('timestamp', 0) - window[0].get('timestamp', 0)), 'required_stability_duration_s': STABILITY_SECONDS, 'stable_frames': len(window), 'target_tolerance_m': target_tolerance_m})
    return metrics

def evaluate_sort_blocks(*args, **kwargs):
    """Compatibility alias used by collectors."""
    return evaluate_sorting(*args, **kwargs)
__all__ = ['evaluate_sorting', 'evaluate_sort_blocks', 'SUCCESS_CONTRACT_VERSION']
