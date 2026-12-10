"""Native turn paths with a lock-relative corridor and live clutch feedback."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import padlock_insertion_goal
from .axial_insertion import path_measurements, tip_z, measure, RADIAL_LIMIT_M, AXIS_LIMIT_DEG

def validate_turn_path(arm, path, relative, lock_pose, key_tip, depth):
    values = path_measurements(arm.kine, path, relative, lock_pose, key_tip)
    if any((not np.isfinite(x).all() for x in values.values())):
        raise RuntimeError('Turn path contains nonfinite measurements')
    if values['radial'].max() > RADIAL_LIMIT_M:
        raise RuntimeError(f"Turn path radial deviation {values['radial'].max():.6f}m")
    if values['axis'].max() > AXIS_LIMIT_DEG:
        raise RuntimeError('Turn path axis leaves insertion corridor')
    if values['depth'].min() < 0.025 or values['depth'].max() > 0.043 or np.max(np.abs(values['depth'] - depth)) > 0.00075:
        raise RuntimeError('Turn path leaves measured insertion depth corridor')
    return dict(max_radial_m=float(values['radial'].max()), max_axis_deg=float(values['axis'].max()), minimum_depth_m=float(values['depth'].min()), maximum_depth_m=float(values['depth'].max()))

def plan_segment(env, arm, current, relative, lock_pose, start_degrees, end_degrees, depth, *, retime=False):
    from .cooperative import object_tcp
    (p, r) = padlock_insertion_goal(*lock_pose, env.key_bbox, target_depth_m=depth)
    r = r @ Rotation.from_euler('z', -end_degrees, degrees=True).as_matrix()
    (tp, tr) = object_tcp(p, r, relative)
    path = env.curobo_backend.plan_pose(arm.index, current, tp, tr, 'turn_key_clockwise' if retime else 'turn_key_preflight', 'key')
    if retime:
        from .motion_profile import motion_path
        speed = 25.0 if getattr(env.args, 'execution_profile', None) == 'fast30' else 12.0
        path = motion_path(env, path, max(0.12, (end_degrees - start_degrees) / speed), 'turn_key_clockwise', 'key')
    audit = validate_turn_path(arm, path, relative, lock_pose, tip_z(env), depth)
    return (path, audit)

def bounded_segment(env, arm, current, relative, lock_pose, start, end, depth, *, retime=False):
    while True:
        try:
            (path, audit) = plan_segment(env, arm, current, relative, lock_pose, start, end, depth, retime=retime)
            return (path, audit, end)
        except RuntimeError as exc:
            env.result.setdefault('turn_path_rejections', []).append(dict(start_degrees=start, end_degrees=end, reason=str(exc)))
            if end - start <= 0.5 + 1e-08:
                raise
            end = start + (end - start) / 2

def plan_turn_preflight(env, arm, current, relative, lock_pose, target_degrees, start_degrees=0.0):
    degrees = start_degrees
    for _ in range(200):
        if degrees >= target_degrees - 1e-08:
            return current
        (path, audit, degrees) = bounded_segment(env, arm, current, relative, lock_pose, degrees, min(target_degrees, degrees + 5.0), 0.035)
        current = path[-1].copy()
        env.result.setdefault('turn_preflight_segments', []).append(audit)
    raise RuntimeError('Turn preflight segment limit exhausted')

def execute_turn(env, arm):
    audits = env.result.setdefault('turn_segments', [])
    for _ in range(180):
        before = measure(env)
        if env.padlock_state.opened:
            return
        if not env.padlock_state.engaged:
            raise RuntimeError('Turn stopped: measured insertion engagement lost; re-insertion required')
        if before['radial_error_m'] > RADIAL_LIMIT_M or before['axis_error_deg'] > AXIS_LIMIT_DEG or (not 0.025 <= before['depth_m'] <= 0.043):
            raise RuntimeError(f'Turn stopped outside insertion corridor: {before}')
        degrees = -math.degrees(before['key_angle_rad'])
        if degrees >= 85.0:
            env.wait(0.2)
            if env.padlock_state.opened:
                return
            raise RuntimeError('Turn reached 85 degrees without measured core unlock and shackle opening')
        lock_pose = env.object_pose('slot')
        relative = env._object_in_tool(arm, *env.object_pose('key'))
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        (path, audit, target) = bounded_segment(env, arm, current, relative, lock_pose, degrees, min(85.0, degrees + (5.0 if getattr(env.args, 'execution_profile', None) == 'fast30' else 2.5)), before['depth_m'], retime=True)
        audit.update(before=before, target_degrees=target, executed=False)
        audits.append(audit)
        arm.phase = 'turn_key_clockwise'

        def commands():
            from .grasp_geometry import grip_command
            for joints in path:
                arm.command(joints, grip_command('key'))
                yield
                observed = measure(env)
                if not env.padlock_state.engaged or observed['radial_error_m'] > RADIAL_LIMIT_M or observed['axis_error_deg'] > AXIS_LIMIT_DEG or (not 0.025 <= observed['depth_m'] <= 0.043):
                    raise RuntimeError(f'Turn stopped during motion; contact corridor or engagement lost: {observed}')
        env.execute(commands())
        audit.update(after=measure(env), executed=True)
        env.wait(0.04)
        state = env.padlock_state
        if state.engaged and (not state.unlocked) and (abs(math.degrees(state.turn_rad - state.core_turn_rad)) > 10.0):
            raise RuntimeError('Turn stopped: physical core failed to follow key within 10 degrees')
    raise RuntimeError('Measured turn segment limit exhausted')
