"""Validate both pickups, lifts, presentation, insertion and turn before motion."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time
import numpy as np
from .geometry import quaternion_matrix_wxyz
from .cooperative import search, object_tcp
from .route_repair import lift_goal

def select_preflight_pair(env, key_arm, lock_arm, key_choices, lock_choices, limit=6):
    pairs = sorted(((key['cost'] + lock['cost'], key, lock) for key in key_choices for lock in lock_choices), key=lambda x: x[0])
    from .planning_repairs import diverse_pairs
    ordered = diverse_pairs(pairs)
    for (pair_index, (_, key, lock)) in enumerate(ordered[:limit]):
        deadline = getattr(env, 'planning_deadline', None)
        if deadline is not None and time.monotonic() >= deadline:
            env.check_planning_budget('grasp_pair_preflight')
        remaining_pairs = min(limit, len(ordered)) - pair_index
        if deadline is not None:
            env.planning_deadline = min(deadline, time.monotonic() + max(0.0, deadline - time.monotonic()) / remaining_pairs)
        old_parent = getattr(env, 'preflight_pair_parent_deadline', None)
        old_scope = getattr(env, 'planning_budget_scope', 'assignment')
        env.planning_budget_scope = 'grasp_pair'
        env.preflight_pair_parent_deadline = deadline
        env.preflight_order_offset = pair_index % 4
        try:
            preflight_pair(env, key_arm, lock_arm, key, lock)
            return (key, lock)
        except (RuntimeError, TimeoutError) as exc:
            env.result.setdefault('grasp_pair_failures', []).append(dict(key_grasp=key.get('name'), lock_grasp=lock.get('name'), reason=str(exc)))
            env.result['grasp_pair_failures'][-1]['failure_kind'] = 'budget' if isinstance(exc, TimeoutError) else 'route_rejection'
        finally:
            env.planning_deadline = deadline
            env.preflight_pair_parent_deadline = old_parent
            env.planning_budget_scope = old_scope
    raise RuntimeError(f'No complete pickup/lift/insertion/turn route among {min(limit, len(pairs))} grasp pairs')

def _preflight_lock_first(env, key_arm, lock_arm, key_choice, lock_choice, stage_first=False):
    backend = env.curobo_backend
    poses = {label: env.object_pose(label) for label in ('key', 'slot')}
    relatives = {}
    for (label, choice) in [('key', key_choice), ('slot', lock_choice)]:
        (p, q) = poses[label]
        tool = choice['rotation']
        relatives[label] = (tool.T @ (p - choice['grasp_position']), tool.T @ quaternion_matrix_wxyz(q))
    audit = dict(key_arm=key_arm.index, lock_arm=lock_arm.index, passed=False, stage_first=stage_first, key_grasp=key_choice.get('name'), lock_grasp=lock_choice.get('name'), scope='both predicted arms and objects; actual contact and every executed route revalidated')
    try:
        with backend.prediction(attachments=relatives, grips={lock_arm.index: lock_choice['contact_grip_m']}):
            (p, q) = poses['slot']
            r = quaternion_matrix_wxyz(q)
            lock_end = lock_choice['grasp_end']
            lift_height = 0.095 if r[2, 2] < -0.5 else 0.135
            for (height, phase) in [(0.015, 'trial_lift_lock_preflight'), (lift_height, 'clear_table_with_lock_preflight')]:
                lifted = lift_goal(env, lock_arm, 'slot', p, r, height) if height != 0.015 else p + np.array([0.0, 0.0, height])
                (tp, tr) = object_tcp(lifted, r, relatives['slot'])
                lock_end = backend.plan_pose(lock_arm.index, lock_end, tp, tr, phase, 'slot')[-1]
            lock_pose = (lifted, q)
            if stage_first:
                point = staging_goal(lock_arm, lock_pose[0])
                (tp, tr) = object_tcp(point, r, relatives['slot'])
                lock_end = backend.plan_pose(lock_arm.index, lock_end, tp, tr, 'stage_lock_preflight', 'slot')[-1]
                lock_pose = (point, q)
            with backend.prediction(joints={lock_arm.index: lock_end}, lock=(lock_pose[0], r)):
                current = key_arm.robot.get_joint_positions()[key_arm.arm].copy()
                for (position, phase) in [(key_choice['approach_position'], 'approach_key_preflight'), (key_choice['grasp_position'], 'grasp_key_preflight')]:
                    current = backend.plan_pose(key_arm.index, current, position, key_choice['rotation'], phase)[-1]
                (kp, kq) = poses['key']
                kr = quaternion_matrix_wxyz(kq)
                with backend.prediction(grips={key_arm.index: key_choice['contact_grip_m']}):
                    for (height, phase) in [(0.015, 'trial_lift_key_preflight'), (0.115, 'lift_key_preflight')]:
                        lifted_key = lift_goal(env, key_arm, 'key', kp, kr, height) if height != 0.015 else kp + np.array([0.0, 0.0, height])
                        (tp, tr) = object_tcp(lifted_key, kr, relatives['key'])
                        current = backend.plan_pose(key_arm.index, current, tp, tr, phase, 'key')[-1]
                    search(env, key_arm, lock_arm, predicted=dict(lock_pose=lock_pose, key_pose=(lifted_key, kq), lock_relative=relatives['slot'], key_relative=relatives['key'], lock_start=lock_end, key_start=current))
        audit['passed'] = True
        env.result['complete_route_preflight'] = dict(passed=True, insertion=True, clockwise_turn=True, table_setdown=True, both_arms_home=True, execution_replans_from_measurements=True)
    except RuntimeError as exc:
        audit['reason'] = str(exc)
        raise
    finally:
        env.result.setdefault('pair_route_preflights', []).append(audit)

def staging_goal(arm, position):
    point = np.asarray(position, float).copy()
    point[0] = 0.75 * float(arm.kine.base[0, 3])
    point[1] = min(float(point[1]), -0.16)
    return point

def preflight_pair(env, key_arm, lock_arm, key_choice, lock_choice):
    error = None
    orders = [('lock_first', False), ('key_first', False), ('lock_first', True), ('key_first', True)]
    offset = getattr(env, 'preflight_order_offset', 0) % len(orders)
    for (order, staged) in orders[offset:] + orders[:offset]:
        if order == 'key_first' and (not hasattr(key_arm, 'robot') or not hasattr(lock_arm, 'robot')):
            continue
        if staged and (not hasattr(key_arm, 'kine') or not hasattr(lock_arm, 'kine')):
            continue
        function = _preflight_lock_first if order == 'lock_first' else _preflight_key_first
        try:
            function(env, key_arm, lock_arm, key_choice, lock_choice, stage_first=staged)
            key_choice['pickup_order'] = order
            key_choice['stage_first_object'] = staged
            return
        except RuntimeError as exc:
            error = exc
    raise error

def _preflight_key_first(env, key_arm, lock_arm, key_choice, lock_choice, stage_first=False):
    backend = env.curobo_backend
    poses = {label: env.object_pose(label) for label in ('key', 'slot')}
    relatives = {}
    for (label, choice) in [('key', key_choice), ('slot', lock_choice)]:
        (p, q) = poses[label]
        tool = choice['rotation']
        relatives[label] = (tool.T @ (p - choice['grasp_position']), tool.T @ quaternion_matrix_wxyz(q))
    audit = dict(key_arm=key_arm.index, lock_arm=lock_arm.index, passed=False, pickup_order='key_first', stage_first=stage_first, key_grasp=key_choice.get('name'), lock_grasp=lock_choice.get('name'), scope='reverse pickup order with predicted arms and both held objects')
    try:
        with backend.prediction(attachments=relatives, grips={key_arm.index: key_choice['contact_grip_m']}):
            current = key_arm.robot.get_joint_positions()[key_arm.arm].copy()
            for (position, phase) in [(key_choice['approach_position'], 'approach_key_preflight'), (key_choice['grasp_position'], 'grasp_key_preflight')]:
                current = backend.plan_pose(key_arm.index, current, position, key_choice['rotation'], phase)[-1]
            (kp, kq) = poses['key']
            kr = quaternion_matrix_wxyz(kq)
            for (height, phase) in [(0.015, 'trial_lift_key_preflight'), (0.115, 'lift_key_preflight')]:
                lifted_key = lift_goal(env, key_arm, 'key', kp, kr, height) if height != 0.015 else kp + np.array([0.0, 0.0, height])
                (tp, tr) = object_tcp(lifted_key, kr, relatives['key'])
                current = backend.plan_pose(key_arm.index, current, tp, tr, phase, 'key')[-1]
            key_pose = (lifted_key, kq)
            if stage_first:
                point = staging_goal(key_arm, key_pose[0])
                (tp, tr) = object_tcp(point, kr, relatives['key'])
                current = backend.plan_pose(key_arm.index, current, tp, tr, 'stage_key_preflight', 'key')[-1]
                key_pose = (point, kq)
            with backend.prediction(joints={key_arm.index: current}, key=(key_pose[0], kr), grips={lock_arm.index: lock_choice['contact_grip_m']}):
                lock_end = lock_arm.robot.get_joint_positions()[lock_arm.arm].copy()
                for (position, phase) in [(lock_choice['approach_position'], 'approach_lock_preflight'), (lock_choice['grasp_position'], 'grasp_lock_preflight')]:
                    lock_end = backend.plan_pose(lock_arm.index, lock_end, position, lock_choice['rotation'], phase)[-1]
                (lp, lq) = poses['slot']
                lr = quaternion_matrix_wxyz(lq)
                lift_height = 0.095 if lr[2, 2] < -0.5 else 0.135
                for (height, phase) in [(0.015, 'trial_lift_lock_preflight'), (lift_height, 'clear_table_with_lock_preflight')]:
                    lifted = lift_goal(env, lock_arm, 'slot', lp, lr, height) if height != 0.015 else lp + np.array([0.0, 0.0, height])
                    (tp, tr) = object_tcp(lifted, lr, relatives['slot'])
                    lock_end = backend.plan_pose(lock_arm.index, lock_end, tp, tr, phase, 'slot')[-1]
                search(env, key_arm, lock_arm, predicted=dict(lock_pose=(lifted, lq), key_pose=key_pose, lock_relative=relatives['slot'], key_relative=relatives['key'], lock_start=lock_end, key_start=current))
        audit['passed'] = True
        env.result['complete_route_preflight'] = dict(passed=True, insertion=True, clockwise_turn=True, table_setdown=True, both_arms_home=True, pickup_order='key_first', execution_replans_from_measurements=True)
    except RuntimeError as exc:
        audit['reason'] = str(exc)
        raise
    finally:
        env.result.setdefault('pair_route_preflights', []).append(audit)
