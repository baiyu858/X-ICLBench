"""Native cuRobo insertion with whole-path checks and measured axial feedback."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.curobo_planning import resample_path
from .geometry import PADLOCK_HOLE_POSITION, PADLOCK_HOLE_ROTATION, quaternion_matrix_wxyz, padlock_insertion_goal
from .grasp_geometry import grip_command
from .mechanism import relative_key_measurement
RADIAL_LIMIT_M = 0.0015
AXIS_LIMIT_DEG = 2.0
LIVE_RADIAL_LIMIT_M = 0.002
LIVE_AXIS_LIMIT_DEG = 3.0
FREE_STEP_M = 0.002
CONTACT_STEP_M = 0.001
MIN_STEP_M = 0.00025
TARGET_DEPTH_M = 0.035
MAX_SEGMENTS = 120

def tip_z(env):
    return float(np.min(np.asarray(env.key_bbox)[:, 2]))

def measure(env):
    return relative_key_measurement(*env.object_pose('key'), *env.object_pose('slot'), tip_z(env))

def path_measurements(kine, path, relative, lock_pose, key_tip_z):
    (rel_p, rel_r) = relative
    frames = np.stack([kine.fk(q) for q in path])
    key_r = frames[:, :3, :3] @ rel_r
    key_p = frames[:, :3, 3] + np.einsum('nij,j->ni', frames[:, :3, :3], rel_p)
    (lock_p, lock_q) = lock_pose
    lock_r = quaternion_matrix_wxyz(lock_q)
    hole_p = np.asarray(lock_p) + lock_r @ PADLOCK_HOLE_POSITION
    hole_r = lock_r @ PADLOCK_HOLE_ROTATION
    tips = key_p + key_r[:, :, 2] * key_tip_z
    local = (tips - hole_p) @ hole_r
    axis = np.degrees(np.arccos(np.clip(np.einsum('ni,i->n', key_r[:, :, 2], hole_r[:, 2]), -1.0, 1.0)))
    return dict(depth=-local[:, 2], radial=np.linalg.norm(local[:, :2], axis=1), axis=axis)

def validate_axial_path(kine, path, relative, lock_pose, key_tip_z, start_depth, end_depth):
    values = path_measurements(kine, path, relative, lock_pose, key_tip_z)
    if any((not np.isfinite(v).all() for v in values.values())):
        raise RuntimeError('Axial insertion path contains nonfinite measurements')
    if values['radial'].max() > RADIAL_LIMIT_M:
        raise RuntimeError(f"Axial insertion radial deviation {values['radial'].max():.6f}m exceeds {RADIAL_LIMIT_M:.6f}m")
    if values['axis'].max() > AXIS_LIMIT_DEG:
        raise RuntimeError(f"Axial insertion axis deviation {values['axis'].max():.3f}deg exceeds {AXIS_LIMIT_DEG:.3f}deg")
    if values['depth'].min() < min(start_depth, end_depth) - 0.00025 or values['depth'].max() > max(start_depth, end_depth) + 0.00025 or np.min(np.diff(values['depth']), initial=0.0) < -0.00025:
        raise RuntimeError('Axial insertion path leaves its depth interval or moves backward')
    return dict(knots=len(path), max_radial_m=float(values['radial'].max()), max_axis_deg=float(values['axis'].max()), start_depth_m=float(values['depth'][0]), end_depth_m=float(values['depth'][-1]))

def plan_step(env, arm, current, relative, lock_pose, start_depth, end_depth, phase):
    (position, rotation) = padlock_insertion_goal(*lock_pose, env.key_bbox, target_depth_m=end_depth)
    (rel_p, rel_r) = relative
    tool_r = rotation @ rel_r.T
    tool_p = position - tool_r @ rel_p
    path = env.curobo_backend.plan_pose(arm.index, current, tool_p, tool_r, phase, 'key')
    scale = float(getattr(getattr(env, 'args', None), 'motion_time_scale', 1.0))
    speed = (0.02 if end_depth < -0.005 else 0.005) / scale
    seconds = max(0.08, abs(end_depth - start_depth) / speed)
    if getattr(env.args, 'execution_profile', None) == 'fast30':
        from core.common.fast30 import retime_path
        seconds = max(0.08, abs(end_depth - start_depth) / 0.018)
        path = retime_path(path, seconds, env.physics_dt, carrying=True, contact=True, velocity_limit=1.5, acceleration_limit=28.0)
    else:
        path = resample_path(path, max(1, int(math.ceil(seconds / env.physics_dt))))
    audit = validate_axial_path(arm.kine, path, relative, lock_pose, tip_z(env), start_depth, end_depth)
    return (path, audit)

def bounded_step(env, arm, current, relative, lock_pose, depth, target, phase):
    scale = float(getattr(getattr(env, 'args', None), 'motion_time_scale', 1.0))
    stride = min(0.004, FREE_STEP_M / scale) if depth < -0.005 else min(0.002, CONTACT_STEP_M / scale)
    if getattr(getattr(env, 'args', None), 'execution_profile', None) == 'fast30':
        stride = 0.006 if depth < -0.005 else 0.004
    end = min(target, depth + stride)
    while True:
        try:
            (path, audit) = plan_step(env, arm, current, relative, lock_pose, depth, end, phase)
            return (path, audit)
        except RuntimeError as exc:
            env.result.setdefault('axial_insertion_rejections', []).append(dict(phase=phase, start_depth_m=depth, attempted_depth_m=end, reason=str(exc)))
            if end - depth <= MIN_STEP_M + 1e-09:
                raise RuntimeError(f'No collision-checked axial insertion segment: {exc}') from exc
            end = depth + (end - depth) / 2

def plan_insertion(env, arm, start, relative, lock_pose, target_depth=TARGET_DEPTH_M):
    """Preflight the same bounded insertion policy used during execution."""
    current = np.asarray(start).copy()
    audits = []
    for _ in range(MAX_SEGMENTS):
        metrics = path_measurements(arm.kine, [current], relative, lock_pose, tip_z(env))
        depth = float(metrics['depth'][0])
        if depth >= target_depth - 0.00025:
            return (current, audits)
        (path, audit) = bounded_step(env, arm, current, relative, lock_pose, depth, target_depth, 'insert_key_preflight')
        if audit['end_depth_m'] <= depth + 5e-05:
            raise RuntimeError('Axial insertion preflight made no forward progress')
        current = path[-1].copy()
        audits.append(audit)
    raise RuntimeError('Axial insertion preflight segment budget exhausted')

def execute_insertion(env, arm, target_depth=TARGET_DEPTH_M):
    """Refresh the measured lock/key poses before each 1–2 mm native plan."""
    audits = env.result.setdefault('axial_insertion_segments', [])
    recover_free_alignment(env, arm)
    aligned_attempts = stalls = 0
    for _ in range(MAX_SEGMENTS):
        before = measure(env)
        if before['depth_m'] > 0.043:
            raise RuntimeError(f'Measured insertion exceeded maximum allowed depth: {before}')
        if before['radial_error_m'] > RADIAL_LIMIT_M or before['axis_error_deg'] > AXIS_LIMIT_DEG:
            raise RuntimeError(f'Insertion alignment outside safe corridor: {before}')
        if before['depth_m'] >= target_depth - 0.0005:
            env.result['axial_insertion_completed'] = before
            return
        lock_pose = env.object_pose('slot')
        relative = env._object_in_tool(arm, *env.object_pose('key'))
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        correcting = before['radial_error_m'] > 0.0005 or before['axis_error_deg'] > 0.5
        if correcting:
            aligned_attempts += 1
            if aligned_attempts > 4:
                raise RuntimeError('Insertion alignment did not converge after four measured corrections')
            (path, audit) = plan_step(env, arm, current, relative, lock_pose, before['depth_m'], before['depth_m'], 'insert_key_align')
        else:
            aligned_attempts = 0
            (path, audit) = bounded_step(env, arm, current, relative, lock_pose, before['depth_m'], target_depth, 'insert_key')
        arm.phase = 'insert_key_align' if correcting else 'insert_key'
        audit.update(before=before, alignment_correction=correcting, lock_position_m=np.asarray(lock_pose[0]).tolist(), executed=False)
        audits.append(audit)
        env.result.setdefault('motion_routes', []).append(dict(arm=arm.index, phase=arm.phase, planner='cuRobo', samples=len(path), axial_segment=True, target_depth_m=audit['end_depth_m']))

        def commands():
            for joints in path:
                arm.command(joints, grip_command('key'))
                yield
                observed = measure(env)
                if observed['depth_m'] >= -0.002 and (observed['radial_error_m'] > LIVE_RADIAL_LIMIT_M or observed['axis_error_deg'] > LIVE_AXIS_LIMIT_DEG or observed['depth_m'] > 0.043):
                    raise RuntimeError(f'Measured insertion deviated at contact; stopped advancing: {observed}')
        env.execute(commands())
        after = measure(env)
        audit.update(after=after, executed=True)
        target_fk = arm.kine.fk(path[-1])
        (actual_p, actual_r) = arm.pose()
        tracking = dict(arm=arm.index, phase=arm.phase, position_error_m=float(np.linalg.norm(actual_p - target_fk[:3, 3])), rotation_error_deg=float(np.degrees(Rotation.from_matrix(target_fk[:3, :3] @ actual_r.T).magnitude())))
        env.result.setdefault('tracking_checks', []).append(tracking)
        if tracking['position_error_m'] > 0.002 or tracking['rotation_error_deg'] > 2.0:
            raise RuntimeError(f'Precision insertion tracking error: {tracking}')
        if not correcting:
            stalls = stalls + 1 if after['depth_m'] - before['depth_m'] < 0.0001 else 0
            if stalls >= 3:
                raise RuntimeError('Measured insertion made no progress in three segments; stopped advancing')
    raise RuntimeError('Measured axial insertion segment budget exhausted')

def recover_free_alignment(env, arm):
    """Correct an attained free-space start before imposing the axial corridor.

    Never apply this recovery at contact. The complete native path must stay
    outside the hole and within the attained, bounded approach envelope.
    """
    before = measure(env)
    if before['radial_error_m'] <= RADIAL_LIMIT_M and before['axis_error_deg'] <= AXIS_LIMIT_DEG:
        return
    if before['depth_m'] >= -0.005 or before['radial_error_m'] > 0.01 or before['axis_error_deg'] > 10.0:
        raise RuntimeError(f'Cannot safely recover insertion alignment at contact: {before}')
    lock = env.object_pose('slot')
    relative = env._object_in_tool(arm, *env.object_pose('key'))
    current = arm.robot.get_joint_positions()[arm.arm].copy()
    (p, r) = padlock_insertion_goal(*lock, env.key_bbox, target_depth_m=before['depth_m'])
    tool_r = r @ relative[1].T
    tool_p = p - tool_r @ relative[0]
    path = env.curobo_backend.plan_pose(arm.index, current, tool_p, tool_r, 'align_key_free_recovery', 'key')
    from .motion_profile import motion_path
    path = motion_path(env, path, 1.0, 'align_key_free_recovery', 'key')
    values = path_measurements(arm.kine, path, relative, lock, tip_z(env))
    if values['depth'].max() >= -0.005 or values['radial'].max() > before['radial_error_m'] + 0.0005 or values['axis'].max() > before['axis_error_deg'] + 0.5 or (values['radial'][-1] > RADIAL_LIMIT_M) or (values['axis'][-1] > AXIS_LIMIT_DEG):
        raise RuntimeError('Free-space alignment recovery leaves its validated approach envelope')

    def commands():
        for joints in path:
            arm.command(joints, grip_command('key'))
            yield
            observed = measure(env)
            if observed['depth_m'] >= -0.005 or observed['radial_error_m'] > before['radial_error_m'] + 0.0005 or observed['axis_error_deg'] > before['axis_error_deg'] + 0.5:
                raise RuntimeError('Measured free-space alignment recovery left its safe envelope')
    arm.phase = 'align_key_free_recovery'
    env.execute(commands())
    after = measure(env)
    env.result.setdefault('free_alignment_recoveries', []).append(dict(before=before, after=after))
    if after['radial_error_m'] > RADIAL_LIMIT_M or after['axis_error_deg'] > AXIS_LIMIT_DEG:
        raise RuntimeError('Measured free-space alignment did not reach insertion corridor')
