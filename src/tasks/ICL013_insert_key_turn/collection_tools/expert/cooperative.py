"""Bounded paired pose search with native cuRobo routes for both held objects."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import quaternion_matrix_wxyz, padlock_insertion_goal

def yaw_frame(rotation):
    r = np.asarray(rotation)
    yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    residual = Rotation.from_euler('z', -yaw).as_matrix() @ r
    outward = -residual[:2, 1]
    hole_angle = float(np.arctan2(outward[1], outward[0])) if np.linalg.norm(outward) > 1e-06 else -np.pi / 2
    return (yaw, residual, hole_angle)

def candidates(lock_position, lock_rotation, key_position, table_z, limit=32):
    """Keep the attained lock pose first; search translation and yaw as well."""
    p = np.asarray(lock_position)
    r = np.asarray(lock_rotation)
    key = np.asarray(key_position)
    result = []
    seen = set()

    def add(name, point, rotation):
        identity = tuple(np.round(np.r_[point, np.asarray(rotation).ravel()], 5))
        if identity in seen:
            return
        seen.add(identity)
        result.append(dict(name=name, position=np.array(point), rotation=np.array(rotation)))
    add('keep_measured_lock', p, r)
    (yaw, residual, hole_angle) = yaw_frame(r)

    def turned(angle):
        return Rotation.from_euler('z', angle).as_matrix() @ residual
    direction = key[:2] - p[:2]
    toward_key = np.arctan2(direction[1], direction[0]) - hole_angle if np.linalg.norm(direction) > 1e-06 else yaw
    for (name, angle) in [('toward_key', toward_key), ('plus15', yaw + np.pi / 12), ('minus15', yaw - np.pi / 12), ('plus30', yaw + np.pi / 6), ('minus30', yaw - np.pi / 6)]:
        add(f'measured_xy_yaw_{name}', p, turned(angle))
        if len(result) >= limit:
            return result[:limit]
    positions = [p.copy()]
    for weight in (0.0, 0.25, 0.5):
        point = (1 - weight) * p + weight * key
        for y_shift in (0.0, -0.06, 0.04):
            for height in (0.18, 0.14, 0.22):
                point = point.copy()
                point[1] = (1 - weight) * p[1] + weight * key[1] + y_shift
                point[2] = table_z + height
                positions.append(point)
    angles = []
    for point in positions:
        direction = key[:2] - point[:2]
        toward_key = np.arctan2(direction[1], direction[0]) - hole_angle if np.linalg.norm(direction) > 1e-06 else yaw
        angles.append((toward_key, yaw, yaw + np.pi / 12, yaw - np.pi / 12))
    for variant in range(4):
        for (index, point) in enumerate(positions):
            add(f'workspace_{index}_yaw_{variant}', point, turned(angles[index][variant]))
            if len(result) >= limit:
                return result
    return result

def object_tcp(position, rotation, relative):
    (rel_p, rel_r) = relative
    r = rotation @ rel_r.T
    return (np.asarray(position) - r @ rel_p, r)

def plan_segments(env, arm, label, start, relative, steps):
    q = np.asarray(start).copy()
    routes = []
    for step in steps:
        from .route_repair import require_visible_pose
        require_visible_pose(env, step['position'], step['rotation'], label, step['phase'])
        (position, rotation) = object_tcp(step['position'], step['rotation'], relative)
        if hasattr(env, 'layout'):
            table = env.layout['Table']
            tr = quaternion_matrix_wxyz(table['default_ori'])
            local = tr.T @ (position - np.asarray(table['default_pos']))
            half = np.asarray(table['scale']) / 2
            if np.all(np.abs(local[:2]) < half[:2]) and local[2] < half[2]:
                raise RuntimeError(f"{step['phase']}: link6 target lies inside/below tabletop")
        path = env.curobo_backend.plan_pose(arm.index, q, position, rotation, step['phase'], label)
        q = path[-1].copy()
        routes.append(dict(**step, knots=len(path)))
    return (q, routes)

def search(env, key_arm, lock_arm, max_candidates=96, *, predicted=None):
    if predicted is not None:
        max_candidates = min(max_candidates, 24)
    backend = env.curobo_backend
    if predicted is None:
        from .route_repair import measured_search_budget
        with measured_search_budget(env):
            return _search(env, key_arm, lock_arm, max_candidates, predicted=None)
    with backend.prediction(joints={key_arm.index: predicted['key_start'], lock_arm.index: predicted['lock_start']}, key=(predicted['key_pose'][0], quaternion_matrix_wxyz(predicted['key_pose'][1])), lock=(predicted['lock_pose'][0], quaternion_matrix_wxyz(predicted['lock_pose'][1]))):
        return _search(env, key_arm, lock_arm, max_candidates, predicted=predicted)

def _search(env, key_arm, lock_arm, max_candidates, *, predicted=None):
    if predicted is None:
        (lock_p, lock_q) = env.object_pose('slot')
        (key_p, key_q) = env.object_pose('key')
        lock_relative = env._object_in_tool(lock_arm, lock_p, lock_q)
        key_relative = env._object_in_tool(key_arm, key_p, key_q)
        lock_start = lock_arm.robot.get_joint_positions()[lock_arm.arm].copy()
        key_start = key_arm.robot.get_joint_positions()[key_arm.arm].copy()
    else:
        (lock_p, lock_q) = predicted['lock_pose']
        (key_p, key_q) = predicted['key_pose']
        (lock_relative, key_relative) = (predicted['lock_relative'], predicted['key_relative'])
        (lock_start, key_start) = (predicted['lock_start'], predicted['key_start'])
    lock_r = quaternion_matrix_wxyz(lock_q)
    attempts = env.result.setdefault('cooperative_preflight_search' if predicted is not None else 'cooperative_search', [])
    choices = candidates(lock_p, lock_r, key_p, env.table_top_z, 96)
    if hasattr(lock_arm, 'kine'):
        anchors = []
        base_x = float(lock_arm.kine.base[0, 3])
        (anchor_yaw, anchor_residual, anchor_hole_angle) = yaw_frame(lock_r)
        for weight in (0.0, 0.5, 0.75):
            for height in (0.14, 0.18, 0.22):
                point = np.array([weight * base_x, min(float(lock_p[1]), -0.16), env.table_top_z + height])
                direction = key_p[:2] - point[:2]
                yaw = np.arctan2(direction[1], direction[0]) - anchor_hole_angle if np.linalg.norm(direction) > 1e-06 else anchor_yaw
                anchors.append(dict(name=f'own_workspace_{weight}_{height}', position=point, rotation=Rotation.from_euler('z', yaw).as_matrix() @ anchor_residual))
        choices = choices[:6] + anchors + choices[6:]
    from .planning_repairs import lock_presentation_tilts
    choices = lock_presentation_tilts(choices, key_p)
    nominal = env.result.get('cooperative_preflight_selection') if predicted is None else None
    if nominal:
        choices.insert(0, dict(name='attained_grasp_nominal_presentation', position=np.array(nominal['lock_position_m']), rotation=np.array(nominal['lock_rotation'])))
    from .planning_repairs import balanced_presentations
    choices = balanced_presentations(choices)
    search_start = len(attempts)
    final_seen = set()
    evaluated = 0
    for candidate in choices:
        if evaluated >= max_candidates:
            break
        (point, rotation) = (np.array(candidate['position']), np.array(candidate['rotation']))
        from .planning_repairs import presentation_clearance
        try:
            (point, extra_height) = presentation_clearance(point, rotation, key_relative, env.key_bbox, env.table_top_z)
            from .route_repair import screen_presentation
            screen_presentation(env, point, rotation)
        except RuntimeError as exc:
            attempts.append(dict(name=candidate['name'], accepted=False, reason=str(exc), failure_kind='presentation_geometry'))
            continue
        if np.linalg.norm(point - lock_p) <= 0.001:
            point = np.array(lock_p)
        if Rotation.from_matrix(rotation @ lock_r.T).magnitude() <= 0.005:
            rotation = np.array(lock_r)
        identity = tuple(np.round(np.r_[point, rotation.ravel()], 7))
        if identity in final_seen:
            continue
        final_seen.add(identity)
        evaluated += 1
        env.result.setdefault('presentation_coverage', []).append(dict(predicted=predicted is not None, name=candidate['name'], position_m=point.tolist(), unique_index=evaluated, limit=max_candidates))
        audit = dict(name=candidate['name'], lock_position_m=point.tolist(), lock_rotation=rotation.tolist(), accepted=False, clearance_lift_m=extra_height)
        try:
            lock_steps = []
            if np.linalg.norm(point - lock_p) > 0.001:
                lock_steps.append(dict(position=point, rotation=lock_r, phase='cooperative_lock_translate', seconds=2.5))
            if Rotation.from_matrix(rotation @ lock_r.T).magnitude() > 0.005:
                lock_steps.append(dict(position=point, rotation=rotation, phase='cooperative_lock_rotate', seconds=2.5))
            try:
                combined = [dict(position=point, rotation=rotation, phase='cooperative_lock_present', seconds=2.5)] if len(lock_steps) == 2 else lock_steps
                (lock_end, lock_routes) = plan_segments(env, lock_arm, 'slot', lock_start, lock_relative, combined)
            except RuntimeError:
                if len(lock_steps) != 2:
                    raise
                try:
                    (lock_end, lock_routes) = plan_segments(env, lock_arm, 'slot', lock_start, lock_relative, lock_steps)
                except RuntimeError:
                    alternate = [dict(position=lock_p, rotation=rotation, phase='cooperative_lock_rotate', seconds=2.5), dict(position=point, rotation=rotation, phase='cooperative_lock_translate', seconds=2.5)]
                    (lock_end, lock_routes) = plan_segments(env, lock_arm, 'slot', lock_start, lock_relative, alternate)
                    audit['lock_route_order'] = 'rotate_then_translate'
            with env.curobo_backend.prediction(joints={lock_arm.index: lock_end}, lock=(point, rotation)):
                q = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
                (insert_p, key_r) = padlock_insertion_goal(point, q, env.key_bbox)
                pre_p = insert_p + key_r[:, 2] * 0.08
                direct = ('direct', [dict(position=pre_p, rotation=key_r, phase='align_key_prealign', seconds=6.0)])
                stage = np.array(key_p)
                stage[2] = pre_p[2]
                raised = np.array(key_p)
                raised[2] = max(float(key_p[2]), float(pre_p[2]), env.table_top_z + 0.22)
                clearance = [dict(position=raised, rotation=quaternion_matrix_wxyz(key_q), phase='cooperative_key_clearance', seconds=3.0), dict(position=raised, rotation=key_r, phase='cooperative_key_rotate_at_clearance', seconds=4.0), dict(position=pre_p, rotation=key_r, phase='align_key_prealign', seconds=4.0)]
                options = [direct, ('raise_then_rotate', clearance), ('rotate_in_key_workspace', [dict(position=stage, rotation=key_r, phase='cooperative_key_rotate', seconds=4.0), dict(position=pre_p, rotation=key_r, phase='align_key_prealign', seconds=3.0)])]
                if hasattr(key_arm, 'kine'):
                    toward = key_arm.kine.base[:2, 3] - np.asarray(key_p)[:2]
                    toward = toward / max(float(np.linalg.norm(toward)), 1e-09)
                    for height in (0.14, 0.3):
                        via = np.array(key_p)
                        via[:2] += 0.06 * toward
                        via[2] = max(float(key_p[2]), env.table_top_z + height)
                        options.append((f'own_workspace_clearance_{height}', [dict(position=via, rotation=quaternion_matrix_wxyz(key_q), phase='cooperative_key_clearance', seconds=3.0), dict(position=via, rotation=key_r, phase='cooperative_key_rotate_at_clearance', seconds=4.0), dict(position=pre_p, rotation=key_r, phase='align_key_prealign', seconds=4.0)]))
                failures = []
                for (strategy, key_steps) in options:
                    try:
                        (pre_end, key_routes) = plan_segments(env, key_arm, 'key', key_start, key_relative, key_steps)
                        from .planning_repairs import completion_budget
                        with completion_budget(env):
                            from .axial_insertion import plan_insertion
                            (insert_end, insertion_audits) = plan_insertion(env, key_arm, pre_end, key_relative, (point, q))
                            from .key_turn import plan_turn_preflight
                            turn_end = plan_turn_preflight(env, key_arm, insert_end, key_relative, (point, q), 65.0)
                            plan_turn_preflight(env, key_arm, turn_end, key_relative, (point, q), 85.0, start_degrees=65.0)
                            from .cleanup import plan_cleanup
                            turned = key_r @ Rotation.from_euler('z', -65, degrees=True).as_matrix()
                            from .geometry import PADLOCK_OPEN_TRAVEL
                            with env.curobo_backend.prediction(attachments={'slot': lock_relative, 'key': key_relative}, shackle_open_m=PADLOCK_OPEN_TRAVEL):
                                plan_cleanup(env, key_arm, lock_arm, turn_end, lock_end, (insert_p, turned), (point, rotation), lock_relative)
                        audit.update(cleanup_preflight=True, table_setdown=True, both_arms_home=True, cleanup_nominal_turn_degrees=65)
                        audit.update(accepted=True, key_strategy=strategy, lock_waypoints=len(lock_routes), key_waypoints=len(key_routes), insertion_preflight=True, clockwise_turn_preflight=True, turn_preflight_degrees=85, axial_insertion_segments=len(insertion_audits), key_route_failures=failures.copy())
                        attempts.append(audit)
                        env.result['cooperative_preflight_selection' if predicted is not None else 'cooperative_selection'] = audit.copy()
                        return dict(lock_steps=lock_routes, key_steps=key_routes)
                    except RuntimeError as exc:
                        failures.append(dict(strategy=strategy, reason=str(exc)))
                audit['key_route_failures'] = failures
                raise RuntimeError('No complete key approach/insertion route for this paired pose')
        except RuntimeError as exc:
            audit['reason'] = str(exc)
            attempts.append(audit)
    raise RuntimeError(f'No collision-checked cooperative pose among {len(attempts) - search_start} candidates')

def execute_alignment(env, key_arm, lock_arm, plan):
    if not env.bimanual_state.started:
        env.bimanual_state.begin_operation(env.step_count * env.physics_dt)
    for (arm, label, steps) in ((lock_arm, 'slot', plan['lock_steps']), (key_arm, 'key', plan['key_steps'])):
        for step in steps:
            (position, rotation) = (step['position'], step['rotation'])
            if step['phase'] == 'align_key_prealign':
                (p, q) = env.object_pose('slot')
                (position, rotation) = padlock_insertion_goal(p, q, env.key_bbox)
                position = position + rotation[:, 2] * 0.08
            elif step['phase'] == 'cooperative_key_rotate':
                (p, q) = env.object_pose('slot')
                (pre, key_r) = padlock_insertion_goal(p, q, env.key_bbox)
                position = np.array(env.object_pose('key')[0])
                position[2] = pre[2]
                rotation = key_r
            relative = env._object_in_tool(arm, *env.object_pose(label))
            env._move_object(arm, position, rotation, *relative, phase=step['phase'], seconds=step['seconds'], carried=label)
