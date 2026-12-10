"""Phase timing for the original cuRobo paths; no route shortcutting."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
DEFAULT_LIMITS = {'fast': (1.5, 0.3), 'conservative': (0.8, 0.18)}
MINIMUM_SECONDS = {'approach_above_rim': 0.5, 'enter_bowl': 0.6, 'trial_lift': 0.7, 'lift_clear': 0.65, 'transfer_above_stack': 0.65, 'lower_stack_contact': 0.8, 'release_retreat': 0.45, 'return_to_origin': 0.55}
WAITS = {'fast': dict(initial=0.3, grasp=0.25, release=0.2, after_park=0.04), 'conservative': dict(initial=1.2, grasp=0.6, release=0.5, after_park=0.5)}

def phase_timing(profile, phase, joint_speed, ee_speed):
    if profile == 'conservative':
        return (2.0, dict(joint_speed=joint_speed, ee_speed=ee_speed))
    caps = {'enter_bowl': 0.15, 'trial_lift': 0.22, 'lift_clear': 0.28, 'transfer_above_stack': 0.28, 'lower_stack_contact': 0.11}
    return (MINIMUM_SECONDS[phase], dict(joint_speed=joint_speed, ee_speed=min(ee_speed, caps.get(phase, ee_speed))))

def payload_limits(profile, joint_speed, ee_speed):
    """Explicit held-bowl limits; fast travel must not inherit conservative caps."""
    if profile == 'conservative':
        return dict(joint_speed=min(joint_speed, 0.4), ee_speed=min(ee_speed, 0.1), max_acceleration=2.0)
    return dict(joint_speed=joint_speed, ee_speed=ee_speed)

def payload_timed_path(path, kine, dt, minimum_steps, *, joint_speed, ee_speed, max_acceleration=2.0):
    """Stretch original checked knots until command acceleration is bounded."""
    import numpy as np
    from core.common.motion_quality import timed_path
    if not np.isfinite(max_acceleration) or max_acceleration <= 0:
        raise ValueError('Held-bowl acceleration must be finite and positive')
    steps = minimum_steps
    for _ in range(16):
        result = timed_path(path, kine, dt, steps, joint_speed=joint_speed, ee_speed=ee_speed)
        padded = np.vstack([result[0], result, result[-1]])
        acceleration = float(np.max(np.abs(np.diff(padded, n=2, axis=0)), initial=0.0) / dt ** 2)
        if acceleration <= max_acceleration + 1e-06:
            return result
        steps = int(max(steps, len(result) - 1) * max(1.2, (acceleration / max_acceleration) ** 0.5)) + 1
        if steps > round(120 / dt):
            raise RuntimeError('Held-bowl route cannot meet acceleration limit within 120 seconds')
    raise RuntimeError('Held-bowl acceleration retiming did not converge')
