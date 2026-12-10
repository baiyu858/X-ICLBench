"""Policy-free EE execution through RoboDojo's native cuRobo planner.

This module deliberately lives beside, rather than inside, the XPolicyLab
evaluation path.  A task expert supplies sparse semantic EE targets; RoboDojo's
``CuroboPlanner.plan_path`` turns each target into a dense joint trajectory;
``ControlManager`` and ``TaskEnv`` execute that trajectory while the adapter
checks the measured EE and gripper state.

The first implementation only uses RoboDojo's existing planner world (robot
self-collision plus its configured table).  Synchronising runtime scene objects
and attaching a grasped object are later, explicit extensions.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence
from .execution_adapter import ARM_PREFIXES, ActionContractError, RoboDojoEEExecutionAdapter, _flat_floats
ORIENTATION_HOLD_CONSTRAINT = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)

class MotionPlanningExecutionError(RuntimeError):
    """Raised when planning, trajectory execution, or feedback validation fails."""

@dataclass(frozen=True)
class MotionPlanningReport:
    """Measured result of one planned arm motion."""
    arm_prefix: str
    trajectory_steps: int
    endpoint_hold_steps: int
    endpoint_settle_steps: int
    completion: str
    target_xyz: tuple[float, float, float]
    actual_xyz: tuple[float, float, float]
    actual_minus_target_xyz: tuple[float, float, float]
    downward_progress_m: float
    position_error_history_m: tuple[float, ...]
    position_error_m: float
    orientation_error_rad: float
    constraint_pose: tuple[float, ...] | None

@dataclass(frozen=True)
class JointMotionPlanningReport:
    """Measured result of one collision-free joint-space motion."""
    arm_prefix: str
    trajectory_steps: int
    endpoint_hold_steps: int
    endpoint_settle_steps: int
    target_joints: tuple[float, ...]
    actual_joints: tuple[float, ...]
    maximum_joint_error_rad: float

@dataclass(frozen=True)
class GripperClosureReport:
    """Measured result of a feedback-guarded gripper command."""
    arm_prefix: str
    simulation_steps: int
    commanded_normalized: float
    measured_normalized: float
    settled: bool
    contact_limited: bool

def _matrix(name: str, value: Any) -> list[list[float]]:
    """Convert a tensor/ndarray/list trajectory to a finite 2D float list."""
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    if hasattr(value, 'tolist'):
        value = value.tolist()
    try:
        rows = list(value)
    except TypeError as exc:
        raise MotionPlanningExecutionError(f'{name} must be a 2D trajectory') from exc
    if not rows:
        raise MotionPlanningExecutionError(f'{name} is empty')
    while len(rows) == 1 and isinstance(rows[0], (list, tuple)) and rows[0] and isinstance(rows[0][0], (list, tuple)):
        rows = list(rows[0])
    if not isinstance(rows[0], (list, tuple)):
        rows = [rows]
    try:
        result = [_flat_floats(f'{name}[{index}]', row) for (index, row) in enumerate(rows)]
    except ActionContractError as exc:
        raise MotionPlanningExecutionError(f'{name} is not a finite 2D trajectory') from exc
    width = len(result[0])
    if width == 0 or any((len(row) != width for row in result)):
        raise MotionPlanningExecutionError(f'{name} has inconsistent row widths')
    return result

def _quaternion_error_rad(actual: Sequence[float], target: Sequence[float]) -> float:
    actual_q = _flat_floats('actual quaternion', actual)
    target_q = _flat_floats('target quaternion', target)
    if len(actual_q) != 4 or len(target_q) != 4:
        raise MotionPlanningExecutionError('orientation feedback must contain four values')
    actual_norm = math.sqrt(sum((value * value for value in actual_q)))
    target_norm = math.sqrt(sum((value * value for value in target_q)))
    if actual_norm <= 0.0 or target_norm <= 0.0:
        raise MotionPlanningExecutionError('orientation feedback contains a zero quaternion')
    dot = sum((a * b for (a, b) in zip(actual_q, target_q))) / (actual_norm * target_norm)
    return 2.0 * math.acos(min(1.0, max(-1.0, abs(dot))))

class RoboDojoMotionPlanningAdapter(RoboDojoEEExecutionAdapter):
    """Execute sparse EE goals with RoboDojo's official ``plan_path`` API."""

    def __init__(self, task_env: Any, *, env_idx: int=0, endpoint_hold_steps: int=20, endpoint_settle_max_steps: int=180, endpoint_settle_check_steps: int=10, position_tolerance_m: float=0.025, orientation_tolerance_rad: float=0.2, contact_max_position_error_m: float=0.03, contact_stability_tolerance_m: float=0.0005, contact_min_progress_m: float=0.001) -> None:
        if endpoint_hold_steps < 0:
            raise ValueError('endpoint_hold_steps must be non-negative')
        if endpoint_settle_max_steps < 0:
            raise ValueError('endpoint_settle_max_steps must be non-negative')
        if endpoint_settle_check_steps < 1:
            raise ValueError('endpoint_settle_check_steps must be positive')
        if position_tolerance_m <= 0.0:
            raise ValueError('position_tolerance_m must be positive')
        if orientation_tolerance_rad <= 0.0:
            raise ValueError('orientation_tolerance_rad must be positive')
        if contact_max_position_error_m <= 0.0:
            raise ValueError('contact_max_position_error_m must be positive')
        if contact_stability_tolerance_m <= 0.0:
            raise ValueError('contact_stability_tolerance_m must be positive')
        if contact_min_progress_m <= 0.0:
            raise ValueError('contact_min_progress_m must be positive')
        super().__init__(task_env, env_idx=env_idx, interpolation_steps=1)
        self.endpoint_hold_steps = int(endpoint_hold_steps)
        self.endpoint_settle_max_steps = int(endpoint_settle_max_steps)
        self.endpoint_settle_check_steps = int(endpoint_settle_check_steps)
        self.position_tolerance_m = float(position_tolerance_m)
        self.orientation_tolerance_rad = float(orientation_tolerance_rad)
        self.contact_max_position_error_m = float(contact_max_position_error_m)
        self.contact_stability_tolerance_m = float(contact_stability_tolerance_m)
        self.contact_min_progress_m = float(contact_min_progress_m)

    def execute_path(self, action: Mapping[str, Sequence[float]], *, arm_prefix: str, constraint_pose: Sequence[float] | None=None, position_tolerance_m: float | None=None, allow_contact_limited: bool=False, render: bool=False, on_step: Callable[[], None] | None=None) -> MotionPlanningReport:
        """Plan and execute one arm to a policy-facing absolute EE target."""
        self.prepare()
        validated = self._validate_action(action)
        robot = self._robot(arm_prefix)
        planner = self._planner(robot)
        start_pose = _flat_floats(f'{arm_prefix} starting EE pose', self.robot_manager.get_delta_endpose(robot, env_idx_list=[self.env_idx])[self.env_idx])
        if len(start_pose) != 7:
            raise MotionPlanningExecutionError(f'{arm_prefix} starting EE pose must contain seven values')
        current_joints = _flat_floats(f'{arm_prefix} current joints', self.robot_manager.get_joint(robot, env_idx_list=[self.env_idx])[self.env_idx])
        constraint = None
        if constraint_pose is not None:
            constraint_values = _flat_floats('constraint_pose', constraint_pose)
            if len(constraint_values) != 6:
                raise ActionContractError(f'constraint_pose must have six values, got {len(constraint_values)}')
            constraint = tuple(constraint_values)
        target_pose = list(validated[f'{arm_prefix}_ee_pose'])
        effective_position_tolerance = self.position_tolerance_m if position_tolerance_m is None else float(position_tolerance_m)
        if effective_position_tolerance <= 0.0:
            raise ValueError('position_tolerance_m must be positive')
        try:
            result = planner.plan_path(curr_joint_pos=current_joints, target_ee_pose=target_pose, real_robot_pose=list(robot.entity_origin_pose), constraint_pose=list(constraint) if constraint is not None else None)
        except TypeError as exc:
            raise MotionPlanningExecutionError('RoboDojo CuroboPlanner.plan_path API is incompatible with the pinned adapter; expected curr_joint_pos, target_ee_pose, real_robot_pose, and constraint_pose') from exc
        if not isinstance(result, Mapping) or result.get('status') != 'Success':
            status = result.get('status') if isinstance(result, Mapping) else result
            raise MotionPlanningExecutionError(f'motion planning failed for {arm_prefix} arm at {target_pose}: {status!r}')
        positions = _matrix(f'{arm_prefix} planned positions', result.get('position'))
        try:
            import numpy as np
            from utils.transformer import calculate_target_pose
            real_robot_pose = list(robot.entity_origin_pose)
            planner_target_world = calculate_target_pose(real_robot_pose, planner.robot_origin_pose, target_pose)
            (planner_target_position, planner_target_quaternion) = planner._trans_from_world_to_base(np.asarray(planner.robot_origin_pose, dtype=np.float32), np.asarray(planner_target_world, dtype=np.float32))
            planner_target_position = np.asarray(planner_target_position, dtype=float)
            planner_target_position += np.asarray(planner.frame_bias, dtype=float)
            terminal_state = planner._build_joint_state(positions[-1])
            terminal_kinematics = planner.motion_planner.compute_kinematics(terminal_state)
            terminal_tool = terminal_kinematics.tool_poses.to_dict()[planner.ee_link]
            terminal_position = np.asarray(terminal_tool.position.detach().cpu()).reshape(-1, 3)[0]
            terminal_quaternion = np.asarray(terminal_tool.quaternion.detach().cpu()).reshape(-1, 4)[0]
            terminal_position_error = float(np.linalg.norm(terminal_position - planner_target_position))
            print('[T1 CUROBO PLAN FK] ' + __import__('json').dumps({'arm': arm_prefix, 'target_policy_xyz_wxyz': target_pose, 'real_robot_pose': real_robot_pose, 'planner_robot_origin_pose': planner.robot_origin_pose, 'goal_planner_xyz': planner_target_position.tolist(), 'goal_planner_quaternion_wxyz': np.roll(planner_target_quaternion, 1).tolist(), 'terminal_planner_xyz': terminal_position.tolist(), 'terminal_planner_quaternion_wxyz': terminal_quaternion.tolist(), 'terminal_position_error_m': terminal_position_error, 'terminal_active_joints': positions[-1]}, sort_keys=True), flush=True)
            if terminal_position_error > 0.03:
                raise MotionPlanningExecutionError(f'{arm_prefix} cuRobo reported Success but terminal FK is {terminal_position_error:.4f} m from its transformed goal; goal={planner_target_position.tolist()}, terminal={terminal_position.tolist()}, terminal_joints={positions[-1]}')
        except MotionPlanningExecutionError:
            raise
        except Exception as exc:
            raise MotionPlanningExecutionError(f'could not validate {arm_prefix} cuRobo terminal FK: {type(exc).__name__}: {exc}') from exc
        raw_velocity = result.get('velocity')
        velocities = [[0.0] * len(positions[0]) for _ in positions] if raw_velocity is None else _matrix(f'{arm_prefix} planned velocities', raw_velocity)
        if len(velocities) != len(positions):
            raise MotionPlanningExecutionError(f'planned position/velocity length mismatch for {arm_prefix}: {len(positions)} != {len(velocities)}')
        expected_dof = len(current_joints)
        for (index, (position, velocity)) in enumerate(zip(positions, velocities)):
            if len(position) != expected_dof or len(velocity) != expected_dof:
                raise MotionPlanningExecutionError(f'planned row {index} for {arm_prefix} has invalid DOF; expected {expected_dof}, got position={len(position)} velocity={len(velocity)}')
        sequence = self._trajectory_controls(planned_prefix=arm_prefix, positions=positions, velocities=velocities, action=validated)
        if self.endpoint_hold_steps:
            sequence.extend(self._trajectory_controls(planned_prefix=arm_prefix, positions=[positions[-1]] * self.endpoint_hold_steps, velocities=[[0.0] * expected_dof] * self.endpoint_hold_steps, action=validated))
        self._execute_controls(sequence, render=render, on_step=on_step)
        endpoint_control = self._trajectory_controls(planned_prefix=arm_prefix, positions=[positions[-1]], velocities=[[0.0] * expected_dof], action=validated)[0]
        settle_steps = 0
        position_error_history = []
        completion = 'target_reached'
        while True:
            actual_pose = _flat_floats(f'{arm_prefix} measured EE pose', self.robot_manager.get_delta_endpose(robot, env_idx_list=[self.env_idx])[self.env_idx])
            if len(actual_pose) != 7:
                raise MotionPlanningExecutionError(f'{arm_prefix} measured EE pose must contain seven values')
            position_error = math.sqrt(sum(((actual_pose[index] - target_pose[index]) ** 2 for index in range(3))))
            orientation_error = _quaternion_error_rad(actual_pose[3:], target_pose[3:])
            position_error_history.append(position_error)
            if position_error <= effective_position_tolerance and orientation_error <= self.orientation_tolerance_rad:
                break
            recent_errors = position_error_history[-4:]
            lateral_error = math.hypot(actual_pose[0] - target_pose[0], actual_pose[1] - target_pose[1])
            vertical_shortfall = actual_pose[2] - target_pose[2]
            downward_progress = start_pose[2] - actual_pose[2]
            contact_limited = allow_contact_limited and len(recent_errors) == 4 and (target_pose[2] < start_pose[2]) and (downward_progress >= self.contact_min_progress_m) and (0.0 < vertical_shortfall <= self.contact_max_position_error_m) and (lateral_error <= effective_position_tolerance) and (vertical_shortfall >= 0.8 * position_error) and (max(recent_errors) - min(recent_errors) <= self.contact_stability_tolerance_m) and (orientation_error <= self.orientation_tolerance_rad)
            if contact_limited:
                completion = 'contact_limited'
                break
            if settle_steps >= self.endpoint_settle_max_steps:
                break
            step_count = min(self.endpoint_settle_check_steps, self.endpoint_settle_max_steps - settle_steps)
            self._execute_controls([endpoint_control] * step_count, render=render, on_step=on_step)
            settle_steps += step_count
        position_delta = [actual_pose[index] - target_pose[index] for index in range(3)]
        if position_error > effective_position_tolerance and completion != 'contact_limited':
            raise MotionPlanningExecutionError(f'{arm_prefix} planned motion ended {position_error:.4f} m from the EE target (tolerance={effective_position_tolerance:.4f} m, target_xyz={[round(value, 6) for value in target_pose[:3]]}, actual_xyz={[round(value, 6) for value in actual_pose[:3]]}, actual_minus_target_xyz={[round(value, 6) for value in position_delta]}, extra_settle_steps={settle_steps}, position_error_history_m={[round(value, 6) for value in position_error_history]}, constraint_pose={(list(constraint) if constraint is not None else None)})')
        if orientation_error > self.orientation_tolerance_rad:
            raise MotionPlanningExecutionError(f'{arm_prefix} planned motion ended {orientation_error:.4f} rad from the target orientation (tolerance={self.orientation_tolerance_rad:.4f} rad)')
        return MotionPlanningReport(arm_prefix=arm_prefix, trajectory_steps=len(positions), endpoint_hold_steps=self.endpoint_hold_steps, endpoint_settle_steps=settle_steps, completion=completion, target_xyz=tuple(target_pose[:3]), actual_xyz=tuple(actual_pose[:3]), actual_minus_target_xyz=tuple(position_delta), downward_progress_m=start_pose[2] - actual_pose[2], position_error_history_m=tuple(position_error_history), position_error_m=position_error, orientation_error_rad=orientation_error, constraint_pose=constraint)

    def current_arm_joints(self, arm_prefix: str) -> list[float]:
        """Read one arm's current joint configuration in planner order."""
        robot = self._robot(arm_prefix)
        return _flat_floats(f'{arm_prefix} current joints', self.robot_manager.get_joint(robot, env_idx_list=[self.env_idx])[self.env_idx])

    def execute_joint_path(self, goal_joint_positions: Sequence[float], action: Mapping[str, Sequence[float]], *, arm_prefix: str, joint_tolerance_rad: float=0.03, render: bool=False, on_step: Callable[[], None] | None=None) -> JointMotionPlanningReport:
        """Plan and execute one arm to a known joint-space configuration."""
        if joint_tolerance_rad <= 0.0:
            raise ValueError('joint_tolerance_rad must be positive')
        self.prepare()
        validated = self._validate_action(action)
        robot = self._robot(arm_prefix)
        planner = self._planner(robot)
        if not hasattr(planner, 'plan_joint'):
            raise MotionPlanningExecutionError(f'RoboDojo planner for {robot.robot_name} has no plan_joint API')
        current_joints = self.current_arm_joints(arm_prefix)
        target_joints = _flat_floats(f'{arm_prefix} target joints', goal_joint_positions)
        if len(target_joints) != len(current_joints):
            raise MotionPlanningExecutionError(f'{arm_prefix} joint goal DOF mismatch: current={len(current_joints)} target={len(target_joints)}')
        try:
            result = planner.plan_joint(start_joint_pos=current_joints, goal_joint_pos=target_joints)
        except TypeError as exc:
            raise MotionPlanningExecutionError('RoboDojo CuroboPlanner.plan_joint API is incompatible with the pinned adapter; expected start_joint_pos and goal_joint_pos') from exc
        if not isinstance(result, Mapping) or result.get('status') != 'Success':
            status = result.get('status') if isinstance(result, Mapping) else result
            raise MotionPlanningExecutionError(f'joint-space motion planning failed for {arm_prefix} arm: {status!r}')
        positions = _matrix(f'{arm_prefix} joint-space planned positions', result.get('position'))
        raw_velocity = result.get('velocity')
        velocities = [[0.0] * len(positions[0]) for _ in positions] if raw_velocity is None else _matrix(f'{arm_prefix} joint-space planned velocities', raw_velocity)
        if len(velocities) != len(positions):
            raise MotionPlanningExecutionError(f'joint-space position/velocity length mismatch for {arm_prefix}: {len(positions)} != {len(velocities)}')
        expected_dof = len(current_joints)
        if any((len(row) != expected_dof for row in positions + velocities)):
            raise MotionPlanningExecutionError(f'joint-space trajectory for {arm_prefix} has invalid DOF; expected {expected_dof}')
        sequence = self._trajectory_controls(planned_prefix=arm_prefix, positions=positions, velocities=velocities, action=validated)
        if self.endpoint_hold_steps:
            sequence.extend(self._trajectory_controls(planned_prefix=arm_prefix, positions=[positions[-1]] * self.endpoint_hold_steps, velocities=[[0.0] * expected_dof] * self.endpoint_hold_steps, action=validated))
        self._execute_controls(sequence, render=render, on_step=on_step)
        endpoint_control = self._trajectory_controls(planned_prefix=arm_prefix, positions=[positions[-1]], velocities=[[0.0] * expected_dof], action=validated)[0]
        settle_steps = 0
        while True:
            actual_joints = self.current_arm_joints(arm_prefix)
            maximum_error = max((abs(actual - target) for (actual, target) in zip(actual_joints, target_joints)))
            if maximum_error <= joint_tolerance_rad:
                break
            if settle_steps >= self.endpoint_settle_max_steps:
                raise MotionPlanningExecutionError(f'{arm_prefix} joint-space motion ended {maximum_error:.4f} rad from home (tolerance={joint_tolerance_rad:.4f} rad)')
            step_count = min(self.endpoint_settle_check_steps, self.endpoint_settle_max_steps - settle_steps)
            self._execute_controls([endpoint_control] * step_count, render=render, on_step=on_step)
            settle_steps += step_count
        return JointMotionPlanningReport(arm_prefix=arm_prefix, trajectory_steps=len(positions), endpoint_hold_steps=self.endpoint_hold_steps, endpoint_settle_steps=settle_steps, target_joints=tuple(target_joints), actual_joints=tuple(actual_joints), maximum_joint_error_rad=maximum_error)

    def execute_linear_descent(self, action: Mapping[str, Sequence[float]], *, arm_prefix: str, segments: int, render: bool=False, on_step: Callable[[], None] | None=None) -> list[MotionPlanningReport]:
        """Descend through short, feedback-checked full-pose segments.

        Every segment has the same target quaternion and a progressively lower
        XYZ endpoint.  Passing RoboDojo's orientation-only ``constraint_pose``
        is deliberately avoided because its v2 bridge applies that vector to
        terminal criteria too, removing the terminal XYZ objective.
        """
        if segments < 1:
            raise ValueError('segments must be at least one')
        validated = self._validate_action(action)
        current = self.current_action()
        start_pose = list(current[f'{arm_prefix}_ee_pose'])
        target_pose = list(validated[f'{arm_prefix}_ee_pose'])
        total_distance = math.sqrt(sum(((target_pose[index] - start_pose[index]) ** 2 for index in range(3))))
        segment_distance = total_distance / float(segments)
        segment_tolerance = min(self.position_tolerance_m, max(0.003, 0.25 * segment_distance))
        reports = []
        for segment in range(1, segments + 1):
            alpha = segment / float(segments)
            segment_action = {key: list(value) for (key, value) in validated.items()}
            segment_action[f'{arm_prefix}_ee_pose'] = [start_pose[index] + (target_pose[index] - start_pose[index]) * alpha for index in range(3)] + list(target_pose[3:])
            try:
                report = self.execute_path(segment_action, arm_prefix=arm_prefix, position_tolerance_m=segment_tolerance, allow_contact_limited=True, render=render, on_step=on_step)
            except MotionPlanningExecutionError as exc:
                raise MotionPlanningExecutionError(f'{arm_prefix} linear descent segment {segment}/{segments} failed: {exc}') from exc
            reports.append(report)
            if report.completion == 'contact_limited':
                break
        return reports

    def execute_gripper_closed_loop(self, action: Mapping[str, Sequence[float]], *, arm_prefix: str, command_steps: int=30, max_steps: int=180, stable_steps: int=12, stable_tolerance: float=0.005, render: bool=False, on_step: Callable[[], None] | None=None) -> GripperClosureReport:
        """Command one gripper until its measured opening stops changing.

        Contact with an object may prevent the measured opening from reaching
        the numeric command.  That is accepted when the measurement is stable;
        the later lift check, not command equality, proves a successful grasp.
        """
        if command_steps < 1 or max_steps < command_steps:
            raise ValueError('gripper steps must satisfy 1 <= command_steps <= max_steps')
        if stable_steps < 1 or stable_tolerance <= 0.0:
            raise ValueError('stable_steps and stable_tolerance must be positive')
        self.prepare()
        validated = self._validate_action(action)
        robot = self._robot(arm_prefix)
        target_normalized = float(validated[f'{arm_prefix}_ee_joint_state'][0])
        start_real = _flat_floats(f'{arm_prefix} gripper start', self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[self.env_idx])[self.env_idx])
        target_real = self._map_gripper(robot, target_normalized)
        if len(start_real) != len(target_real):
            raise MotionPlanningExecutionError(f'{arm_prefix} gripper DOF mismatch: measured={len(start_real)} commanded={len(target_real)}')
        previous_normalized = self._normalize_gripper(robot, start_real[0])
        stable_count = 0
        measured_normalized = previous_normalized
        settled = False
        for step in range(max_steps):
            alpha = min(1.0, (step + 1) / float(command_steps))
            commanded_real = [start + (target - start) * alpha for (start, target) in zip(start_real, target_real)]
            control = self._hold_control()
            gripper_key = self.robot_manager.process_name(robot.gripper_name)
            control[gripper_key] = {'position': commanded_real, 'velocity': [0.0] * len(commanded_real)}
            self._execute_controls([control], render=render, on_step=on_step)
            actual_real = _flat_floats(f'{arm_prefix} measured gripper', self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[self.env_idx])[self.env_idx])
            measured_normalized = self._normalize_gripper(robot, actual_real[0])
            if step + 1 >= command_steps:
                if abs(measured_normalized - previous_normalized) <= stable_tolerance:
                    stable_count += 1
                else:
                    stable_count = 0
                if stable_count >= stable_steps:
                    settled = True
                    break
            previous_normalized = measured_normalized
        if not settled:
            raise MotionPlanningExecutionError(f'{arm_prefix} gripper did not settle within {max_steps} simulation steps')
        return GripperClosureReport(arm_prefix=arm_prefix, simulation_steps=step + 1, commanded_normalized=target_normalized, measured_normalized=measured_normalized, settled=True, contact_limited=abs(measured_normalized - target_normalized) > stable_tolerance)

    def _robot(self, arm_prefix: str) -> Any:
        if arm_prefix not in ARM_PREFIXES:
            raise ActionContractError(f'arm_prefix must be one of {ARM_PREFIXES}, got {arm_prefix!r}')
        return self._robots[arm_prefix]

    def _planner(self, robot: Any) -> Any:
        planners = getattr(self.robot_manager, 'planner', None)
        planner = planners.get(robot.robot_name) if isinstance(planners, Mapping) else None
        if planner is None or not hasattr(planner, 'plan_path'):
            raise MotionPlanningExecutionError(f'RoboDojo planner is unavailable for {robot.robot_name}; ensure the robot config has need_planner=true')
        return planner

    def _trajectory_controls(self, *, planned_prefix: str, positions: Sequence[Sequence[float]], velocities: Sequence[Sequence[float]], action: Mapping[str, Sequence[float]]) -> list[dict[str, dict[str, list[float]]]]:
        held = self._hold_control(action)
        robot = self._robot(planned_prefix)
        arm_key = self.robot_manager.process_name(robot.arm_name)
        sequence = []
        for (position, velocity) in zip(positions, velocities):
            control = {key: {'position': list(value['position']), 'velocity': list(value['velocity'])} for (key, value) in held.items()}
            control[arm_key] = {'position': list(position), 'velocity': list(velocity)}
            sequence.append(control)
        return sequence

    def _hold_control(self, action: Mapping[str, Sequence[float]] | None=None) -> dict[str, dict[str, list[float]]]:
        control: dict[str, dict[str, list[float]]] = {}
        for prefix in ARM_PREFIXES:
            robot = self._robots[prefix]
            arm = _flat_floats(f'{prefix} held arm', self.robot_manager.get_joint(robot, env_idx_list=[self.env_idx])[self.env_idx])
            if action is None:
                gripper = _flat_floats(f'{prefix} held gripper', self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[self.env_idx])[self.env_idx])
            else:
                gripper = self._map_gripper(robot, float(action[f'{prefix}_ee_joint_state'][0]))
            control[self.robot_manager.process_name(robot.arm_name)] = {'position': arm, 'velocity': [0.0] * len(arm)}
            control[self.robot_manager.process_name(robot.gripper_name)] = {'position': list(gripper), 'velocity': [0.0] * len(gripper)}
        return control

    def _execute_controls(self, sequence: Sequence[dict[str, dict[str, list[float]]]], *, render: bool, on_step: Callable[[], None] | None) -> None:
        manager = self.robot_manager.control_manager
        manager.push([self.env_idx], [list(sequence)])
        for _ in sequence:
            meta_control_list = manager.pop([self.env_idx])
            self.task_env.step(meta_control_list=meta_control_list)
            self.task_env.sim_step(render=render)
            if on_step is not None:
                on_step()
            reward_manager = getattr(self.task_env, 'reward_manager', None)
            if reward_manager is not None and hasattr(reward_manager, 'step'):
                reward_manager.step(env_idx_list=[self.env_idx])
__all__ = ['GripperClosureReport', 'JointMotionPlanningReport', 'MotionPlanningExecutionError', 'MotionPlanningReport', 'ORIENTATION_HOLD_CONSTRAINT', 'RoboDojoMotionPlanningAdapter']
