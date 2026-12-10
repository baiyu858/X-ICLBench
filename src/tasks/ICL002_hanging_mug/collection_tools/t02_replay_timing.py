"""Resample saved joint targets at fixed physics dt; preserve path endpoints and grasp holds."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
import math
import numpy as np

def execution_duration(phase, seconds, carrying=False, *, motion_speed=1.0):
    """Shorten free-space and coarse transport motion without rushing contact."""
    seconds = float(seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Motion duration must be finite and positive')
    if not math.isfinite(motion_speed) or not 1.0 <= motion_speed <= 2.0:
        raise ValueError('Expert motion speed must be finite and in [1,2]')
    if phase in ('enter_frame', 'withdraw_from_rim'):
        return seconds * 0.6 / motion_speed
    if carrying and phase in ('clear_pickup', 'clear_rack', 'orient_handle', 'move_in_front_of_hook'):
        return seconds * 0.75 / motion_speed
    return seconds

def retime_commands(rows, active_arm, dt, *, motion_speed=1.0, reset_speed=1.0, contact_speed=1.0, trim_holds=False):
    for speed in (motion_speed, reset_speed, contact_speed):
        if not math.isfinite(speed) or speed < 1.0 or speed > 4.0:
            raise ValueError('Replay speed factors must be finite and in [1,4]')
    if (motion_speed, reset_speed, contact_speed) == (1.0, 1.0, 1.0) and (not trim_holds):
        return (rows[1:], dict(enabled=False, source_steps=len(rows) - 1, replay_steps=len(rows) - 1, phases=[]))
    output = []
    reports = []
    previous = rows[0]
    for (phase, group) in itertools.groupby(rows[1:], key=lambda r: r['robots'][active_arm]['phase']):
        group = list(group)
        q = np.array([np.array([r['joint_position_command'] for r in row['robots']]).reshape(-1) for row in group])
        tail = 1
        for j in range(len(q) - 2, -1, -1):
            if np.max(np.abs(q[j] - q[-1])) > 1e-09:
                break
            tail += 1
        moving = len(q) - tail
        speed = reset_speed if phase in ('enter_frame', 'withdraw_from_rim') else contact_speed if phase in ('approach_body', 'align_peg', 'thread_handle', 'seat_handle') else motion_speed
        if phase in ('close_on_rim', 'release', 'set_single_wall_opening_above_rim'):
            speed = 1.0
            keep_tail = tail
        elif phase.startswith('trial_lift') or phase == 'lift':
            keep_tail = max(min(tail, 120), int(math.ceil(0.48 / dt))) if trim_holds else tail
        elif phase == 'outside_frame':
            keep_tail = min(tail, int(math.ceil((0.96 if not output else 0.6) / dt))) if trim_holds else tail
        else:
            keep_tail = min(tail, int(math.ceil((0.24 if phase in ('align_peg', 'thread_handle', 'seat_handle') else 0.12) / dt))) if trim_holds else tail
        indices = []
        if moving:
            indices.extend(np.linspace(0, moving, max(1, int(math.ceil(moving / speed))) + 1)[1:].tolist())
        if keep_tail:
            indices.extend(np.linspace(moving + 1, len(q), keep_tail).tolist())
        control = np.vstack([np.array([r['joint_position_command'] for r in previous['robots']]).reshape(-1), q])
        for sample in indices:
            lo = min(int(math.floor(sample)), len(q))
            hi = min(lo + 1, len(q))
            alpha = sample - lo
            target = ((1 - alpha) * control[lo] + alpha * control[hi]).reshape(2, 8).astype(np.float32)
            output.append(dict(step=float(previous['step']) + sample, robots=[dict(phase=group[0]['robots'][arm]['phase'], joint_position_command=target[arm].tolist()) for arm in range(2)]))
        reports.append(dict(phase=phase, source_steps=len(group), replay_steps=len(indices), speed_factor=speed, original_hold_steps=tail, retained_hold_steps=keep_tail))
        previous = group[-1]
    return (output, dict(enabled=True, interpolation='linear interpolation of dense smooth saved joint targets; fixed physics dt', command_dtype='float32', timing_revision='native_float32_targets_v2', source_steps=len(rows) - 1, replay_steps=len(output), source_duration_s=(len(rows) - 1) * dt, replay_duration_s=len(output) * dt, motion_speed=motion_speed, reset_speed=reset_speed, contact_speed=contact_speed, trim_holds=trim_holds, phases=reports))

def settle_until_contract(step, state, evaluate, window, dt, *, max_seconds=2.4):
    """Hold final motor targets only as long as the unchanged success contract needs.

    A missing support/grasp or other task failure is never converted to a settling wait.
    """
    contract = evaluate(list(window))
    extra = 0
    interval = max(1, int(round(0.1 / dt)))
    limit = int(math.ceil(max_seconds / dt))
    recoverable = ('not stable after release', 'Arms have not returned to their initial parking joints', 'Grippers are not released')
    while not contract['success'] and extra < limit:
        failures = contract.get('failure_reasons', [])
        if not failures or any((not any((reason in failure for reason in recoverable)) for failure in failures)):
            break
        for _ in range(min(interval, limit - extra)):
            step()
            window.append(state())
            extra += 1
        contract = evaluate(list(window))
    return (contract, extra)
