"""cuRobo motor trajectories for the shared X5 arm API, with no planner fallback."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.curobo_planning import resample_path

def episode_backend(episode):
    backend = getattr(episode, 'curobo_backend', None)
    if backend is None:
        if hasattr(episode, 'native_env') and hasattr(episode, 'manager'):
            from core.common.native_curobo import NativeCuroboBackend
            backend = NativeCuroboBackend(episode)
        else:
            from core.common.adapted_curobo import AdaptedCuroboBackend
            backend = AdaptedCuroboBackend(episode)
        episode.curobo_backend = backend
    return backend

def execute_path(arm, path, seconds, grip, settle_steps=36):
    dt = float(getattr(arm.env, 'physics_dt', 1 / 240))
    if not math.isfinite(seconds) or seconds <= 0 or (not math.isfinite(dt)) or (dt <= 0):
        raise ValueError('Motion duration and physics dt must be positive and finite')
    path = resample_path(path, int(math.ceil(seconds / dt)))
    for joints in path:
        arm.command(joints, grip)
        yield
    for _ in range(int(math.ceil(settle_steps / (240 * dt)))):
        arm.command(path[-1], grip)
        yield

def move(arm, pos, rot, seconds=2.0, grip=0.044, cartesian=True):
    backend = episode_backend(arm.env)
    current = arm.robot.get_joint_positions()[arm.arm].copy()
    carried = None
    if grip < 0.035 and arm.target is not None:
        names = getattr(arm.env, 'names', ())
        if isinstance(arm.target, str):
            carried = arm.target
        elif isinstance(arm.target, (int, np.integer)) and 0 <= arm.target < len(names):
            carried = names[arm.target]
    path = backend.plan_pose(arm.index, current, pos, rot, arm.phase, carried)
    yield from execute_path(arm, path, seconds, grip)
    (actual, orientation) = arm.pose()
    error = float(np.linalg.norm(actual - pos))
    angle = float(np.degrees(Rotation.from_matrix(rot @ orientation.T).magnitude()))
    if error > getattr(arm.env, 'tracking_position_tolerance_m', 0.004) or angle > getattr(arm.env, 'tracking_angle_tolerance_deg', 2.0):
        raise RuntimeError(f'arm {arm.index} {arm.phase}: cuRobo motor tracking error {error}m/{angle}deg')

def move_joints(arm, goal, seconds=2.0, grip=0.044):
    if grip < 0.035:
        raise ValueError('Joint return requires an open, empty gripper')
    current = arm.robot.get_joint_positions()[arm.arm].copy()
    goal = np.asarray(goal, float)
    path = episode_backend(arm.env).plan_joints(arm.index, current, goal, arm.phase)
    yield from execute_path(arm, path, seconds, grip, settle_steps=48)
    error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - goal)))
    if error > 0.05:
        raise RuntimeError(f'{arm.phase}: cuRobo joint tracking error {error:.6f}rad')
