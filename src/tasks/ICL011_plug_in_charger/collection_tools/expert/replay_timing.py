"""Pure timing plan shared by offline preparation and actual motor replay."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math

def phase_replay_timing(phases, dt, *, fps=30, budget_s=30.0, recovery_profile=False):
    """Reserve contact time first; spend the remaining budget on free travel.

    Return monotonically increasing source coordinates, interpolated by the
    caller at the original physics dt. Never compress contact to meet a budget
    that cannot accommodate it.
    """
    import numpy as np
    replay_timing(len(phases), dt, 1.0, fps=fps, budget_s=budget_s)
    protected = {'close_socket_body': 0.9, 'close_on_body': 0.9, 'lift_socket': 0.8, 'lift': 0.8, 'place_socket': 0.65, 'release_socket': 0.8, 'release': 0.8, 'approach_holes': 0.8, 'insert': 1.0}
    preferred = {'align_socket': 0.55, 'orient_socket': 0.35, 'orient_pins_down': 0.35, 'raise_clear': 0.4, 'transfer_socket': 0.3, 'transfer_above_socket': 0.3}
    if recovery_profile:
        protected.update(approach_holes=0.9, insert=1.08, release=1.0, release_socket=0.9)
        preferred.update(withdraw=0.3)
    weights = []
    reserved = []
    for row in phases[1:]:
        sensitive = [protected[p] for p in row if p in protected]
        reserved.append(bool(sensitive))
        weights.append(max(sensitive) if sensitive else max([preferred.get(p, 0.22) for p in row]))
    weights = np.asarray(weights)
    reserved = np.asarray(reserved)
    max_intervals = int(math.floor((budget_s - 1 / fps) / dt + 1e-09)) - 1
    fixed = float(weights[reserved].sum())
    free = float(weights[~reserved].sum())
    if fixed >= max_intervals or (free <= 0 and fixed > max_intervals):
        raise ValueError('Contact phases alone exceed the replay budget')
    free_factor = min(1.0, (max_intervals - fixed) / free) if free else 1.0
    if free_factor < 0.5:
        raise ValueError('Replay budget requires excessive free-travel compression')
    weights[~reserved] *= free_factor
    clock = np.concatenate(([0.0], np.cumsum(weights)))
    intervals = int(math.ceil(clock[-1] - 1e-08))
    indices = np.interp(np.linspace(0.0, clock[-1], intervals + 1), clock, np.arange(len(phases)))
    samples = len(indices)
    frames = 1 + int(math.floor(samples * dt * fps + 1e-09))
    plan = {'policy': 'phase_aware_contact_slow_v2' if recovery_profile else 'phase_aware_contact_reserved_v1', 'source_action_count': len(phases), 'executed_action_count': samples, 'effective_time_scale': intervals / (len(phases) - 1), 'recorded_motion_duration_s': samples * dt, 'predicted_video_frames': frames, 'predicted_video_duration_s': frames / fps, 'motion_budget_s': budget_s, 'protected_phase_scales': protected, 'preferred_transit_scales': preferred, 'free_travel_budget_factor': free_factor, 'reserved_contact_duration_s': fixed * dt}
    return (indices, plan)

def replay_timing(action_count, dt, time_scale, *, fps=30, budget_s=30.0):
    if action_count < 2 or not math.isfinite(dt) or dt <= 0 or (not 0 < time_scale <= 1):
        raise ValueError('Invalid replay action count, physics dt or time scale')
    if fps <= 0 or not math.isfinite(budget_s) or budget_s <= 1 / fps:
        raise ValueError('Invalid replay FPS or motion budget')
    maximum_samples = int(math.floor((budget_s - 1 / fps) / dt + 1e-09))
    samples = min(int(math.ceil((action_count - 1) * time_scale)) + 1, maximum_samples)
    if samples < 2:
        raise ValueError('Motion budget is too small for replay')
    frames = 1 + int(math.floor(samples * dt * fps + 1e-09))
    return {'source_action_count': int(action_count), 'executed_action_count': samples, 'requested_time_scale': float(time_scale), 'effective_time_scale': (samples - 1) / (action_count - 1), 'recorded_motion_duration_s': samples * dt, 'predicted_video_frames': frames, 'predicted_video_duration_s': frames / fps, 'motion_budget_s': budget_s}
