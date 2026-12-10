"""Reuse a validated route only as a seed for fresh native cuRobo optimization."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation

def phase_family(phase):
    aliases = {'approach_lock_pregrasp': 'approach_lock', 'approach_key_pregrasp': 'approach_key', 'approach_lock_contact': 'grasp_lock', 'approach_key_contact': 'grasp_key'}
    return aliases.get(phase, phase.removesuffix('_preflight'))

def retain(backend, index, current, position, rotation, phase, carried, path):
    records = getattr(backend, '_validated_route_seeds', [])
    points = np.asarray(path)
    sample = points[np.unique(np.rint(np.linspace(0, len(points) - 1, min(96, len(points)))).astype(int))].copy()
    records.append(dict(index=index, current=np.asarray(current).copy(), position=np.asarray(position).copy(), rotation=np.asarray(rotation).copy(), phase=phase_family(phase), carried=carried, path=sample))
    key = (index, carried, phase_family(phase))
    family = [r for r in records if (r['index'], r['carried'], r['phase']) == key][-12:]
    others = [r for r in records if (r['index'], r['carried'], r['phase']) != key]
    backend._validated_route_seeds = (others + family)[-512:]

def select(backend, index, current, position, rotation, phase, carried):
    choices = []
    for r in getattr(backend, '_validated_route_seeds', []):
        if r['index'] != index or r['carried'] != carried or r['phase'] != phase_family(phase):
            continue
        dq = float(np.max(np.abs(r['current'] - current)))
        dp = float(np.linalg.norm(r['position'] - position))
        angle = float(Rotation.from_matrix(np.asarray(rotation) @ r['rotation'].T).magnitude())
        if dq <= 0.15 and dp <= 0.03 and (angle <= np.radians(15)):
            choices.append((dq + 10 * dp + angle, r))
    if not choices:
        raise RuntimeError('No nearby validated native route seed')
    return min(choices, key=lambda x: x[0])[1]

def replan(backend, index, current, position, rotation, phase, carried):
    import torch
    from core.common.curobo_planning import quaternion
    from utils.transformer import calculate_target_pose
    seed = select(backend, index, current, position, rotation, phase, carried)
    backend.refresh(index, carried, phase)
    planner = backend.planner
    cfg = backend.env.configs[index]
    mount = cfg['default_root_pos'] + cfg['default_root_rot']
    target = calculate_target_pose(mount, planner.robot_origin_pose, np.asarray(position).tolist() + quaternion(rotation))
    (p, q) = planner._trans_from_world_to_base(np.asarray(planner.robot_origin_pose, dtype=np.float32), np.asarray(target, dtype=np.float32))
    p = np.asarray(p) + np.asarray(planner.frame_bias)
    goal = planner._build_goal_pose(p, q)
    state = planner._build_joint_state(current)
    solver = planner.motion_planner.trajopt_solver
    horizon = solver.action_horizon
    old = np.asarray([planner._build_cspace_joint_values(row) for row in seed['path']])
    ticks = np.linspace(0, len(old) - 1, horizon)
    trajectory = np.column_stack([np.interp(ticks, np.arange(len(old)), old[:, j]) for j in range(old.shape[1])])
    trajectory[0] = planner._build_cspace_joint_values(current)
    tensor = torch.as_tensor(trajectory, dtype=torch.float32, device=planner.device_cfg.device).unsqueeze(0)
    result = solver.solve_pose(goal, state, seed_traj=tensor, use_implicit_goal=True, finetune_attempts=3, finetune_dt_scale=0.75)
    if result is None or not planner._is_success(result.success):
        raise RuntimeError('Seeded native cuRobo optimization did not pass its constraints')
    interpolated = result.get_interpolated_plan()
    path = np.asarray(planner._extract_trajectory(interpolated.position, batched=False, traj_joint_names=getattr(interpolated, 'joint_names', None)), float)
    if path.ndim != 2 or path.shape[1] != 6 or (not len(path)) or (not np.isfinite(path).all()) or (np.max(np.abs(path[0] - current)) > 0.03):
        raise RuntimeError('Invalid seeded native cuRobo path')
    end = backend.env.arms[index].kine.fk(path[-1])
    if np.linalg.norm(end[:3, 3] - position) > 0.001 or Rotation.from_matrix(np.asarray(rotation) @ end[:3, :3].T).magnitude() > np.radians(0.5):
        raise RuntimeError('Seeded native path endpoint does not match measured target')
    backend.validate_path(index, path, carried, phase)
    backend.env.result.setdefault('seeded_native_replans', []).append(dict(arm=index, phase=phase, seed_only=True, fresh_world_constraints=True, independent_mesh_guard=True, knots=len(path)))
    return path
