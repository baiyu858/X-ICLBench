"""Pure trajectory sampling helpers; importing this module never launches Isaac."""
import numpy as np


def action_targets(positions, physics_dt, fps):
    """Sample a planner trajectory at action rate and always include its endpoint."""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or len(positions) == 0 or not np.isfinite(positions).all():
        raise ValueError('Expected nonempty finite [samples, joints] trajectory')
    if physics_dt <= 0 or fps <= 0:
        raise ValueError('Timesteps must be positive')
    times = np.arange(len(positions)) * physics_dt
    duration = times[-1]
    ticks = np.arange(int(np.ceil(duration * fps)) + 1) / fps
    return np.column_stack([np.interp(np.minimum(ticks, duration), times, col)
                            for col in positions.T])


def plan_joint_with_graph(planner, start, goal):
    """Try the official joint planner, then its cuRobo graph search."""
    direct = planner.plan_joint(start, goal)
    if direct['status'] == 'Success':
        return {**direct, 'mode': 'official_direct'}
    result = planner.motion_planner.plan_cspace(
        current_state=planner._build_joint_state(start),
        goal_state=planner._build_joint_state(goal),
        max_attempts=10, enable_graph_attempt=1)
    if result is None or not planner._is_success(result.success):
        return {'status': 'Fail', 'mode': 'direct_and_graph',
                'diagnostics': direct.get('diagnostics')}
    trajectory = result.get_interpolated_plan()
    names = getattr(trajectory, 'joint_names', None)
    positions = planner._extract_trajectory(
        trajectory.position, batched=False, traj_joint_names=names)
    return {'status': 'Success', 'mode': 'curobo_graph', 'position': positions}
