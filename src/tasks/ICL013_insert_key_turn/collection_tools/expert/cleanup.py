"""Plan release, stable table placement and both measured home configurations."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .geometry import quaternion_matrix_wxyz
from .planning_geometry import slot_collision_points
OPEN = 0.044

def validate_table_liftoff(positions, rotations, clearances):
    """A contact recovery may only rise, without dragging or rotating."""
    from scipy.spatial.transform import Rotation
    positions = np.asarray(positions)
    rotations = np.asarray(rotations)
    clearances = np.asarray(clearances)
    if not all((np.isfinite(value).all() for value in (positions, rotations, clearances))):
        raise RuntimeError('Table liftoff contains nonfinite measurements')
    if clearances.min() < max(-0.0005, float(clearances[0]) - 0.0001) or clearances[-1] < 0.003 or np.any(clearances < np.maximum.accumulate(clearances) - 0.0002):
        raise RuntimeError('Table liftoff must clear support without descending')
    if np.max(np.linalg.norm(positions[:, :2] - positions[0, :2], axis=1)) > 0.001:
        raise RuntimeError('Table liftoff would drag the supported lock')
    angles = Rotation.from_matrix(rotations @ rotations[0].T).magnitude()
    if np.max(angles) > np.radians(0.5):
        raise RuntimeError('Table liftoff would rotate the supported lock')

def support_margin(points, rotation, center_of_mass):
    """Signed COM margin inside the actual lowest-contact support polygon."""
    from scipy.spatial import ConvexHull, QhullError
    world = np.asarray(points) @ np.asarray(rotation).T
    contact = np.unique(np.round(world[world[:, 2] <= world[:, 2].min() + 0.001, :2], 8), axis=0)
    if len(contact) < 3:
        return -np.inf
    try:
        hull = ConvexHull(contact)
    except QhullError:
        return -np.inf
    center = (np.asarray(rotation) @ np.asarray(center_of_mass))[:2]
    distances = -(hull.equations[:, :2] @ center + hull.equations[:, 2])
    return float(distances.min())

def compound_com(env, points):
    from core.common.native_x5 import numpy_value
    (origin, q) = env.object_pose('slot')
    r = quaternion_matrix_wxyz(q)
    weighted = np.zeros(3)
    total = 0.0
    for label in ('slot', 'lock_core', 'shackle'):
        body = env.native_objects[label]
        (local, _) = body.get_com()
        local = numpy_value(local).reshape(-1, 3)[0]
        mass = float(numpy_value(body.get_mass()).reshape(-1)[0])
        (p, bq) = env.object_pose(label)
        center = r.T @ (p + quaternion_matrix_wxyz(bq) @ np.asarray(local) - origin)
        opening = getattr(env.curobo_backend, 'predicted_shackle_open_m', None)
        if label == 'shackle' and opening is not None:
            center[1] += opening - float((r.T @ (p - origin))[1])
        weighted += mass * center
        total += mass
    if total <= 0 or not np.isfinite(weighted).all():
        raise RuntimeError('Invalid compound lock mass/COM')
    return weighted / total

def retreat(env, arm, start, released=None):
    frame = arm.kine.fk(start)
    (p, r) = (frame[:3, 3], frame[:3, :3])
    phase = 'retreat_after_release_slot' if released == 'slot' else 'retreat_after_release'
    errors = []
    for offset in (-r[:, 0] * 0.08 + np.array([0.0, 0.0, 0.04]), np.array([0.0, 0.0, 0.1]), np.array([0.0, 0.0, 0.05])):
        try:
            path = env.curobo_backend.plan_pose(arm.index, start, p + offset, r, phase)
            return (path[-1], dict(position=p + offset, rotation=r, phase=phase, seconds=2.0))
        except RuntimeError as exc:
            errors.append(str(exc))
    raise RuntimeError('No collision-checked release retreat: ' + '; '.join(errors))

def retreat_and_park(env, arm):
    start = arm.robot.get_joint_positions()[arm.arm].copy()
    (end, step) = retreat(env, arm, start, released='slot')
    env.curobo_backend.plan_joints(arm.index, end, env.parking[arm.index], 'return_to_origin')
    env.execute(arm.move_pose(step['position'], step['rotation'], phase=step['phase'], seconds=step['seconds']))
    env._park(arm)

def placement_candidates(env, lock_pose):
    """Rank only stable supports, including broad-face resting orientations."""
    from scipy.spatial.transform import Rotation
    (p, r) = lock_pose
    (initial_p, initial_q) = env.initial_slot_pose
    original_r = quaternion_matrix_wxyz(initial_q)
    points = slot_collision_points(env)
    com = compound_com(env, points)
    recovery = []
    clearance = float((points @ r.T + np.asarray(p))[:, 2].min() - env.table_top_z)
    if clearance < 0.003:
        p = np.asarray(p) + np.array([0.0, 0.0, 0.04])
        recovery = [dict(position=p, rotation=r, phase='recover_open_lock_from_table', seconds=2.0)]
    orientations = [original_r, r]
    for source in (original_r, r):
        yaw = float(np.arctan2(source[1, 0], source[0, 0]))
        for flip in (0.0, 180.0):
            orientations.append(Rotation.from_euler('z', yaw).as_matrix() @ Rotation.from_euler('x', flip, degrees=True).as_matrix())
    seen = set()
    for rotation in orientations:
        margin = support_margin(points, rotation, com)
        if margin < 0.003:
            continue
        z = env.table_top_z + 0.0008 - float((points @ rotation.T)[:, 2].min())
        locations = [np.asarray(initial_p)[:2], np.asarray(p)[:2]]
        for shift in (np.array([0.0, -0.08]), np.array([0.08, 0.0]), np.array([-0.08, 0.0])):
            locations.append(np.asarray(initial_p)[:2] + shift)
        for xy in locations:
            goal = np.r_[xy, z]
            if hasattr(env, 'layout'):
                table = env.layout['Table']
                tr = quaternion_matrix_wxyz(table['default_ori'])
                local = (points @ rotation.T + goal - np.asarray(table['default_pos'])) @ tr
                if np.any(np.abs(local[:, :2]) > np.asarray(table['scale'])[:2] / 2 - 0.015):
                    continue
            identity = tuple(np.round(np.r_[goal, rotation.ravel()], 5))
            if identity in seen:
                continue
            seen.add(identity)
            height = max(float(p[2]), z + 0.1)
            above = goal + np.array([0.0, 0.0, 0.0032])
            descend = dict(position=above, rotation=rotation, phase='set_down_open_lock', seconds=2.0)
            contact = dict(position=goal, rotation=rotation, phase='set_down_open_lock_contact', seconds=1.2)
            if not np.allclose(rotation, r, atol=1e-06):
                yield (goal, rotation, recovery + [dict(position=goal + np.array([0.0, 0.0, 0.06]), rotation=rotation, phase='carry_and_orient_open_lock_for_table', seconds=2.5), descend, contact])
            if not np.allclose(rotation, r, atol=1e-06):
                yield (goal, rotation, recovery + [dict(position=p, rotation=rotation, phase='orient_open_lock_for_table', seconds=2.5), dict(position=np.r_[xy, height], rotation=rotation, phase='carry_open_lock_to_table', seconds=2.5), descend, contact])
            yield (goal, rotation, recovery + [dict(position=np.r_[xy, height], rotation=r, phase='carry_open_lock_to_table', seconds=2.5), dict(position=np.r_[xy, height], rotation=rotation, phase='orient_open_lock_for_table', seconds=2.5), descend, contact])

def plan_cleanup(env, key_arm, lock_arm, key_start, lock_start, key_pose, lock_pose, lock_relative):
    """Every branch includes the release retreats and BOTH home paths."""
    from .cooperative import plan_segments
    backend = env.curobo_backend
    (kp, kr) = key_pose
    (lp, lr) = lock_pose
    with backend.prediction(joints={key_arm.index: key_start, lock_arm.index: lock_start}, key=(kp, kr), lock=(lp, lr), grips={key_arm.index: OPEN}):
        (key_end, key_retreat) = retreat(env, key_arm, key_start)
        key_home = backend.plan_joints(key_arm.index, key_end, env.parking[key_arm.index], 'return_to_origin')[-1]
        with backend.prediction(joints={key_arm.index: key_home}, grips={key_arm.index: OPEN}):
            plan = plan_lock_placement(env, lock_arm, lock_start, lock_pose, lock_relative)
            return dict(key_retreat=key_retreat, **plan)

def plan_lock_placement(env, lock_arm, start, lock_pose, relative):
    from .cooperative import plan_segments
    backend = env.curobo_backend
    failures = []
    for (goal, rotation, steps) in placement_candidates(env, lock_pose):
        try:
            (end, routes) = plan_segments(env, lock_arm, 'slot', start, relative, steps)
            with backend.prediction(lock=(goal, rotation), grips={lock_arm.index: OPEN}, joints={lock_arm.index: end}):
                (released, withdraw) = retreat(env, lock_arm, end, released='slot')
                backend.plan_joints(lock_arm.index, released, env.parking[lock_arm.index], 'return_to_origin')
            return dict(lock_steps=routes, lock_retreat=withdraw, lock_goal=goal, lock_rotation=rotation, rejected_placements=failures)
        except RuntimeError as exc:
            failures.append(str(exc))
    raise RuntimeError('No complete table setdown / two-arm home route: ' + '; '.join(failures))

def execute_cleanup(env, key_arm, lock_arm):
    (kp, kq) = env.object_pose('key')
    (lp, lq) = env.object_pose('slot')
    relative = env._object_in_tool(lock_arm, lp, lq)
    plan = plan_cleanup(env, key_arm, lock_arm, key_arm.robot.get_joint_positions()[key_arm.arm].copy(), lock_arm.robot.get_joint_positions()[lock_arm.arm].copy(), (kp, quaternion_matrix_wxyz(kq)), (lp, quaternion_matrix_wxyz(lq)), relative)
    env.result['cleanup_route_preflight'] = dict(passed=True, lock_goal_m=plan['lock_goal'].tolist(), stable_orientation=plan['lock_rotation'].tolist(), both_release_retreats=True, both_home_paths=True, rejected_placements=plan['rejected_placements'])
    env.bimanual_state.end_operation(env.step_count * env.physics_dt)
    env._release(key_arm)
    key_arm.target = None
    step = plan['key_retreat']
    env.execute(key_arm.move_pose(step['position'], step['rotation'], phase=step['phase'], seconds=step['seconds']))
    env._park(key_arm)
    (lp, lq) = env.object_pose('slot')
    relative = env._object_in_tool(lock_arm, lp, lq)
    plan.update(plan_lock_placement(env, lock_arm, lock_arm.robot.get_joint_positions()[lock_arm.arm].copy(), (lp, quaternion_matrix_wxyz(lq)), relative))
    env.result['cleanup_route_preflight'].update(refreshed_after_key_release=True, lock_goal_m=plan['lock_goal'].tolist())
    for attempt in range(3):
        try:
            for step in plan['lock_steps']:
                relative = env._object_in_tool(lock_arm, *env.object_pose('slot'))
                env._move_object(lock_arm, step['position'], step['rotation'], *relative, phase=step['phase'], seconds=step['seconds'], carried='slot')
            wait_loaded_support(env, plan['lock_goal'], stable_seconds=0.3, timeout=3.0)
            break
        except RuntimeError as exc:
            from core.common.fast30 import MotionBudgetExceeded
            if isinstance(exc, MotionBudgetExceeded):
                raise
            env.result.setdefault('setdown_retries', []).append(dict(attempt=attempt, reason=str(exc)))
            if attempt == 2:
                raise
            (lp, lq) = env.object_pose('slot')
            relative = env._object_in_tool(lock_arm, lp, lq)
            plan.update(plan_lock_placement(env, lock_arm, lock_arm.robot.get_joint_positions()[lock_arm.arm].copy(), (lp, quaternion_matrix_wxyz(lq)), relative))
    unload_supported_lock(env, lock_arm, plan['lock_goal'])
    lock_arm.target = None
    retreat_and_park(env, lock_arm)
    stable = wait_supported(env, plan['lock_goal'], stable_seconds=0.4, timeout=6.0)
    (final_lock, final_q) = env.object_pose('slot')
    points = slot_collision_points(env)
    support_clearance = float((points @ quaternion_matrix_wxyz(final_q).T + final_lock)[:, 2].min() - env.table_top_z)
    body = env.native_objects['slot']
    linear_speed = float(np.linalg.norm(body.get_linear_velocity()))
    angular_speed = float(np.linalg.norm(body.get_angular_velocity()))
    joint_errors = [float(np.max(np.abs(a.robot.get_joint_positions()[a.arm] - env.parking[a.index]))) for a in (key_arm, lock_arm)]
    env.result['post_unlock_cleanup'] = dict(lock_on_table=bool(abs(final_lock[2] - plan['lock_goal'][2]) < 0.015 and np.linalg.norm(final_lock[:2] - plan['lock_goal'][:2]) < 0.035 and (-0.002 < support_clearance < 0.006) and (linear_speed < 0.02) and (angular_speed < 0.15)), grippers_open=all((float(np.min(a.robot.get_joint_positions()[a.grip])) > OPEN - 0.004 for a in (key_arm, lock_arm))), arms_parked=all((error < 0.05 for error in joint_errors)), support_clearance_m=support_clearance, linear_speed_m_s=linear_speed, angular_speed_rad_s=angular_speed, stable_seconds=stable, home_joint_errors_rad=joint_errors, lock_goal_m=plan['lock_goal'].tolist(), final_lock_m=final_lock.tolist())

def unload_supported_lock(env, lock_arm, goal):
    """Hold one motor target while opening; do not walk it with measured sag."""
    initial = float(np.mean(lock_arm.robot.get_joint_positions()[lock_arm.grip]))
    (release_p, release_q) = env.object_pose('slot')
    release_r = quaternion_matrix_wxyz(release_q)
    hold = lock_arm.commanded[lock_arm.arm].copy()
    interval = 0.06 if getattr(env.args, 'execution_profile', None) == 'fast30' else 0.08
    env.result['lock_unloading_policy'] = dict(fixed_arm_target=True, aperture_step_seconds=interval, support_and_drift_thresholds_unchanged=True, gripper_force_and_physics_unchanged=True)
    for aperture in np.linspace(initial, OPEN, 25)[1:]:
        lock_arm.command(hold, float(aperture))
        env.wait(interval)
        observation = support_observation(env, goal)
        (current_p, current_q) = env.object_pose('slot')
        from scipy.spatial.transform import Rotation
        angle = Rotation.from_matrix(quaternion_matrix_wxyz(current_q) @ release_r.T).magnitude()
        if not observation['geometry_valid'] or np.linalg.norm(current_p - release_p) > 0.001 or angle > np.radians(0.5):
            raise RuntimeError(f'Lock support moved during gradual unloading: {observation}')

def support_observation(env, goal):
    (p, q) = env.object_pose('slot')
    points = slot_collision_points(env)
    body = env.native_objects['slot']
    clearance = float((points @ quaternion_matrix_wxyz(q).T + p)[:, 2].min() - env.table_top_z)
    linear = float(np.linalg.norm(body.get_linear_velocity()))
    angular = float(np.linalg.norm(body.get_angular_velocity()))
    geometry_valid = bool(abs(p[2] - goal[2]) < 0.015 and np.linalg.norm(p[:2] - goal[:2]) < 0.035 and (-0.002 < clearance < 0.006))
    valid = bool(geometry_valid and linear < 0.02 and (angular < 0.15))
    return dict(valid=valid, geometry_valid=geometry_valid, support_clearance_m=clearance, linear_speed_m_s=linear, angular_speed_rad_s=angular)

def wait_loaded_support(env, goal, stable_seconds, timeout):
    """Verify supported pose before unloading; final free-body speeds stay strict.

    A still-closed gripper and the table form a loaded contact loop. Solver
    angular-velocity impulses in that loop do not measure release stability.
    Require continuous geometric support and measured pose stability here;
    wait_supported still checks the original raw velocities after release.
    """
    from scipy.spatial.transform import Rotation
    stable = 0.0
    reference = None
    last = {}
    for _ in range(int(timeout / 0.02)):
        env.wait(0.02)
        last = support_observation(env, goal)
        (p, q) = env.object_pose('slot')
        r = quaternion_matrix_wxyz(q)
        if reference is None:
            reference = (np.asarray(p).copy(), r.copy())
        drift = float(np.linalg.norm(p - reference[0]))
        angle = float(Rotation.from_matrix(r @ reference[1].T).magnitude())
        valid = last['geometry_valid'] and last['linear_speed_m_s'] < 0.02 and np.isfinite(last['angular_speed_rad_s']) and (drift < 0.001) and (angle < np.radians(0.5))
        if valid:
            stable += 0.02
        else:
            stable = 0.0
            reference = None
        if stable >= stable_seconds - 1e-09:
            env.result.setdefault('loaded_support_windows', []).append(dict(stable_seconds=stable, position_drift_m=drift, angle_drift_deg=float(np.degrees(angle)), evidence='loaded support pose; final released-body velocity thresholds unchanged', **last))
            return stable
    raise RuntimeError(f'Lock did not attain continuous loaded table support: {last}')

def wait_supported(env, goal, stable_seconds, timeout):
    stable = 0.0
    last = {}
    for _ in range(int(timeout / 0.02)):
        env.wait(0.02)
        last = support_observation(env, goal)
        stable = stable + 0.02 if last['valid'] else 0.0
        if stable >= stable_seconds - 1e-09:
            env.result.setdefault('support_windows', []).append(dict(stable_seconds=stable, **last))
            return stable
    raise RuntimeError(f'Lock did not attain continuous stable table support: {last}')
