"""One physical stem grasp, continuous cuRobo transfer, release, one return."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.asset_paths import asset_root
from core.common.curobo_planning import quaternion
from core.common.x5_grasp_geometry import load_x5_gripper
from pinch_slide_policy import stem_grasp, held_targets, OPEN_GRIP_M, UNLOAD_M

def change_grip(env, arm, target, phase, seconds=0.35):
    arm.mark(phase)
    q = arm.robot.get_joint_positions()[arm.arm].copy()
    start = float(np.mean(arm.robot.get_joint_positions()[arm.grip]))
    count = max(1, round(seconds / env.physics_dt))
    for tick in range(count):
        value = start + (target - start) * min(1.0, (tick + 1) / (0.8 * count))
        arm.command(q, value)
        env.step()
    arm.gripper_target = target

def plan_transfer(env, arm, targets, phase):
    current = arm.robot.get_joint_positions()[arm.arm].copy()
    paths = []
    for (point, rotation) in targets:
        path = env.curobo_backend.plan_pose(arm.index, current, point, rotation, phase, 't')
        paths.append(path if not paths else path[1:])
        current = path[-1]
    return np.vstack(paths)

def transfer(env, arm, goal_p, goal_r, phase):
    (p, r) = env.pose()
    (ep, er) = arm.pose()
    targets = held_targets(p, r, goal_p, goal_r, ep, er)
    path = plan_transfer(env, arm, targets, phase)
    angle = Rotation.from_matrix(goal_r @ r.T).magnitude()
    env.execute(arm.follow(path, max(0.15, np.linalg.norm(goal_p - p) / env.args.transfer_speed, angle / 1.0), phase))

def check_pinch(env, arm):
    (p, r) = env.pose()
    (ep, er) = arm.pose()
    relative = er.T @ (p - ep)
    slip = float(np.linalg.norm(relative - env.pinch_relative_p))
    angle = float(np.degrees(Rotation.from_matrix(er.T @ r @ env.pinch_relative_r.T).magnitude()))
    audit = env.result.setdefault('pinch_tracking', dict(max_slip_m=0.0, max_relative_rotation_deg=0.0))
    audit['max_slip_m'] = max(audit['max_slip_m'], slip)
    audit['max_relative_rotation_deg'] = max(audit['max_relative_rotation_deg'], angle)
    if slip > 0.008 or angle > 10.0:
        raise RuntimeError(f'T stem grip slipped: {slip:.4f} m, {angle:.2f} deg')
    if p[2] > 0.7825:
        raise RuntimeError('T exceeded the official task 10 mm lift limit')

def choose_grasp(env, goal_p, goal_r):
    (p, r) = env.pose()
    gripper = load_x5_gripper(asset_root(env.repo) / 'Robots/x5/X5A.urdf')
    candidates = []
    center = (p + goal_p) / 2
    arms = sorted(env.arms, key=lambda a: np.linalg.norm(center - np.asarray(env.configs[a.index]['default_root_pos'])))
    for arm in arms:
        for along in (0.015, 0.021, 0.012):
            for sign in (1.0, -1.0):
                grasp = stem_grasp(p, r, gripper, sign, along)
                rotation = grasp['rotation']
                point = grasp['contact'] - rotation @ arm.tcp
                above = point + [0.0, 0.0, 0.1]
                current = arm.robot.get_joint_positions()[arm.arm].copy()
                try:
                    for (xyz, rot, phase, carried) in ((above, rotation, 'approach_above_t', None), (point, rotation, 'pinch_descend', None), (point + [0.0, 0.0, UNLOAD_M], rotation, 'pinch_unload', 't')):
                        current = env.curobo_backend.plan_pose(arm.index, current, xyz, rot, phase, carried)[-1]
                    lifted = p + [0.0, 0.0, UNLOAD_M]
                    held_goal = np.r_[goal_p[:2], lifted[2]]
                    targets = held_targets(lifted, r, held_goal, goal_r, point + [0.0, 0.0, UNLOAD_M], rotation)
                    for (xyz, rot) in targets:
                        current = env.curobo_backend.plan_pose(arm.index, current, xyz, rot, 'pinch_transfer', 't')[-1]
                    (final_p, final_r) = targets[-1]
                    current = env.curobo_backend.plan_pose(arm.index, current, final_p - [0.0, 0.0, UNLOAD_M], final_r, 'pinch_lower', 't')[-1]
                    current = env.curobo_backend.plan_pose(arm.index, current, final_p + [0.0, 0.0, 0.1], final_r, 'pinch_retreat', None)[-1]
                    env.curobo_backend.plan_joints(arm.index, current, env.parking[arm.index], 'return_to_origin')
                    candidates.append(dict(arm=arm.index, sign=sign, along=along, passed=True))
                    env.result['pinch_grasp_search'] = candidates
                    env.result['complete_curobo_route_planned'] = True
                    grasp.update(arm=arm.index, point=point, above=above)
                    return (arm, grasp)
                except RuntimeError as exc:
                    candidates.append(dict(arm=arm.index, sign=sign, along=along, passed=False, failure=str(exc)))
    env.result['pinch_grasp_search'] = candidates
    raise RuntimeError('No single-arm cuRobo stem-grasp to target route')

def run_pinch_slide(env, goal_p, goal_r):
    (arm, grasp) = choose_grasp(env, goal_p, goal_r)
    env.result['pinch_grasp'] = {k: v.tolist() if isinstance(v, np.ndarray) else v for (k, v) in grasp.items()}
    if env.args.planning_check:
        env.result.update(planning_check_passed=True, expert_collection_skipped=True)
        return
    env.execute(arm.move(grasp['above'], grasp['rotation'], 0.8, 'approach_above_t'))
    env.execute(arm.move(grasp['point'], grasp['rotation'], 0.6, 'pinch_descend'))
    change_grip(env, arm, grasp['grip'], 'pinch_close')
    actual = arm.robot.get_joint_positions()[arm.grip]
    geometry = load_x5_gripper(asset_root(env.repo) / 'Robots/x5/X5A.urdf')
    opening = geometry.opening(actual)
    env.result['partial_grip_check'] = dict(command_per_finger_m=grasp['grip'], actual_per_finger_m=actual.tolist(), opening_m=opening)
    if not 0.017 <= opening <= 0.024 or np.min(actual) < 0.003:
        raise RuntimeError(f'Stem was not held with a partial opening: {opening:.5f} m')
    (ep, er) = arm.pose()
    (p, r) = env.pose()
    env.pinch_relative_p = er.T @ (p - ep)
    env.pinch_relative_r = er.T @ r
    arm.target = 't'
    env.execute(arm.move(ep + [0.0, 0.0, UNLOAD_M], er, 0.25, 'pinch_unload'))
    check_pinch(env, arm)
    (p, r) = env.pose()
    held_goal = np.r_[goal_p[:2], p[2]]
    transfer(env, arm, held_goal, goal_r, 'pinch_transfer')
    for iteration in range(3):
        (p, r) = env.pose()
        distance = float(np.linalg.norm(p[:2] - goal_p[:2]))
        angle = float(np.degrees(Rotation.from_matrix(goal_r @ r.T).magnitude()))
        env.result.setdefault('pinch_feedback', []).append(dict(iteration=iteration, xy_error_m=distance, orientation_error_deg=angle))
        if distance < 0.002 and angle < 2.0:
            break
        transfer(env, arm, np.r_[goal_p[:2], p[2]], goal_r, 'pinch_align')
    (p, r) = env.pose()
    transfer(env, arm, np.r_[p[:2], 0.7725], r, 'pinch_lower')
    arm.target = None
    change_grip(env, arm, OPEN_GRIP_M, 'pinch_release')
    (ep, er) = arm.pose()
    env.execute(arm.move(ep + [0.0, 0.0, 0.1], er, 0.6, 'pinch_retreat'))
    env.execute(arm.park())
    env.result['complete_curobo_route_executed'] = True
    env.result['return_to_origin_count'] = sum((e['phase'] == 'return_to_origin' for e in env.result['events']))
