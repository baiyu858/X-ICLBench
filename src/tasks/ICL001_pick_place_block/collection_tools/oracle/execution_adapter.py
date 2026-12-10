"""Policy-free dual-X5 EE execution through RoboDojo's native control path.

The adapter intentionally mirrors ``EvalEnv.take_action`` without creating an
EvalEnv, policy client, or checkpoint.  A frozen 16D action is split into the
official bimanual action dictionary, converted to arm joints with
``RobotManager.solve_ik``, interpolated in joint space, queued through
``ControlManager``, and applied by ``TaskEnv.step``.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence
POSE_DIM = 7
FLAT_ACTION_DIM = 16
ARM_PREFIXES = ('left', 'right')

class ActionContractError(ValueError):
    """Raised when an oracle command violates the frozen 16D EE contract."""

class IKExecutionError(RuntimeError):
    """Raised when RoboDojo cannot solve an EE waypoint for one X5 arm."""

@dataclass(frozen=True)
class ExecutionReport:
    """Result of applying one dual-arm EE waypoint."""
    interpolation_steps: int
    arm_joint_targets: dict[str, tuple[float, ...]]

def _flat_floats(name: str, value: Any) -> list[float]:
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    if hasattr(value, 'tolist'):
        value = value.tolist()
    try:
        items = list(value)
    except TypeError as exc:
        raise ActionContractError(f'{name} must be a 1D vector') from exc
    if any((isinstance(item, (list, tuple)) for item in items)):
        raise ActionContractError(f'{name} must be a 1D vector')
    try:
        result = [float(item) for item in items]
    except (TypeError, ValueError) as exc:
        raise ActionContractError(f'{name} contains a non-numeric value') from exc
    if not all((math.isfinite(item) for item in result)):
        raise ActionContractError(f'{name} contains a non-finite value')
    return result

def _vector(name: str, value: Any, expected_size: int) -> list[float]:
    vector = _flat_floats(name, value)
    if len(vector) != expected_size:
        raise ActionContractError(f'{name} must be a 1D vector of length {expected_size}, got length {len(vector)}')
    return vector

class RoboDojoEEExecutionAdapter:
    """Execute absolute bimanual EE waypoints on a reset RoboDojo TaskEnv.

    ``interpolation_steps`` is explicit because the policy-free TaskEnv has no
    ObsManager from which EvalEnv normally obtains ``collect_interval``.
    """

    def __init__(self, task_env: Any, *, env_idx: int=0, interpolation_steps: int, interpolation_fraction: float=0.8) -> None:
        if interpolation_steps < 1:
            raise ValueError('interpolation_steps must be at least 1')
        if not 0.0 < interpolation_fraction <= 1.0:
            raise ValueError('interpolation_fraction must be in (0, 1]')
        if env_idx < 0 or env_idx >= int(task_env.num_envs):
            raise ValueError(f'env_idx {env_idx} is outside [0, {int(task_env.num_envs)})')
        self.task_env = task_env
        self.robot_manager = task_env.robot_manager
        self.env_idx = int(env_idx)
        self.interpolation_steps = int(interpolation_steps)
        self.interpolation_fraction = float(interpolation_fraction)
        self._robots = self._target_robots()
        self._prepared = False

    def _target_robots(self) -> dict[str, Any]:
        robots: dict[str, Any] = {}
        for robot in self.robot_manager.robot_list:
            if getattr(robot, 'type', 'target') != 'target':
                continue
            prefix = str(robot.arm_name).split('_', 1)[0]
            if prefix in ARM_PREFIXES:
                robots[prefix] = robot
        if set(robots) != set(ARM_PREFIXES):
            raise ActionContractError(f'dual_x5 must expose exactly one left and one right target arm; found {sorted(robots)}')
        return robots

    def prepare(self) -> None:
        """Initialize the robot and reward state used by the oracle episode."""
        if self._prepared:
            return
        self.robot_manager.set_origin_endpose()
        self.robot_manager.set_robot_init_state()
        reward_manager = getattr(self.task_env, 'reward_manager', None)
        if reward_manager is not None and hasattr(reward_manager, 'init_state'):
            reward_manager.init_state()
        self._prepared = True

    @staticmethod
    def flat_to_action(action: Sequence[float]) -> dict[str, list[float]]:
        """Convert frozen ``left 8D + right 8D`` form to RoboDojo keys."""
        values = _vector('action', action, FLAT_ACTION_DIM)
        return {'left_ee_pose': values[0:7], 'left_ee_joint_state': values[7:8], 'right_ee_pose': values[8:15], 'right_ee_joint_state': values[15:16]}

    def current_action(self) -> dict[str, list[float]]:
        """Read the current dual-X5 state in the policy-facing EE contract."""
        action: dict[str, list[float]] = {}
        for prefix in ARM_PREFIXES:
            robot = self._robots[prefix]
            pose = self.robot_manager.get_delta_endpose(robot, env_idx_list=[self.env_idx])[self.env_idx]
            gripper = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[self.env_idx])[self.env_idx]
            action[f'{prefix}_ee_pose'] = _vector(f'{prefix}_ee_pose', pose, POSE_DIM)
            action[f'{prefix}_ee_joint_state'] = [self._normalize_gripper(robot, _flat_floats(f'{prefix}_gripper', gripper)[0])]
        return action

    def execute_flat(self, action: Sequence[float], *, render: bool=False, on_step: Callable[[], None] | None=None) -> ExecutionReport:
        return self.execute(self.flat_to_action(action), render=render, on_step=on_step)

    def execute(self, action: Mapping[str, Sequence[float]], *, render: bool=False, on_step: Callable[[], None] | None=None) -> ExecutionReport:
        """Apply one absolute bimanual EE waypoint and advance simulation."""
        self.prepare()
        validated = self._validate_action(action)
        (target_control, arm_targets) = self._solve_targets(validated)
        control_sequence = self._interpolate(target_control)
        manager = self.robot_manager.control_manager
        manager.push([self.env_idx], [control_sequence])
        for _ in control_sequence:
            meta_control_list = manager.pop([self.env_idx])
            self.task_env.step(meta_control_list=meta_control_list)
            self.task_env.sim_step(render=render)
            if on_step is not None:
                on_step()
            reward_manager = getattr(self.task_env, 'reward_manager', None)
            if reward_manager is not None and hasattr(reward_manager, 'step'):
                reward_manager.step(env_idx_list=[self.env_idx])
        return ExecutionReport(interpolation_steps=len(control_sequence), arm_joint_targets=arm_targets)

    def _validate_action(self, action: Mapping[str, Sequence[float]]) -> dict[str, list[float]]:
        expected = {'left_ee_pose': POSE_DIM, 'left_ee_joint_state': 1, 'right_ee_pose': POSE_DIM, 'right_ee_joint_state': 1}
        missing = set(expected) - set(action)
        extra = set(action) - set(expected)
        if missing or extra:
            raise ActionContractError(f'EE action keys mismatch; missing={sorted(missing)}, extra={sorted(extra)}')
        result = {key: _vector(key, action[key], size) for (key, size) in expected.items()}
        for prefix in ARM_PREFIXES:
            gripper_key = f'{prefix}_ee_joint_state'
            value = float(result[gripper_key][0])
            if not 0.0 <= value <= 1.0:
                raise ActionContractError(f'{gripper_key} must be normalized to [0, 1], got {value}')
        return result

    def _solve_targets(self, action: Mapping[str, list[float]]) -> tuple[dict[str, dict[str, list[float]]], dict[str, tuple[float, ...]]]:
        control: dict[str, dict[str, list[float]]] = {}
        arm_targets: dict[str, tuple[float, ...]] = {}
        for prefix in ARM_PREFIXES:
            robot = self._robots[prefix]
            result = self.robot_manager.solve_ik(target_pose=list(action[f'{prefix}_ee_pose']), env_idx=self.env_idx, robot=robot)
            if not isinstance(result, Mapping) or result.get('status') != 'Success':
                status = result.get('status') if isinstance(result, Mapping) else result
                raise IKExecutionError(f"IK failed for {prefix} arm at {action[f'{prefix}_ee_pose']}: {status!r}")
            try:
                joint_target = _flat_floats(f'{prefix}_ik_joint_value', result['joint_value'])
            except (KeyError, ActionContractError) as exc:
                raise IKExecutionError(f'IK returned invalid joints for {prefix} arm') from exc
            arm_key = self.robot_manager.process_name(robot.arm_name)
            gripper_key = self.robot_manager.process_name(robot.gripper_name)
            gripper_target = self._map_gripper(robot, float(action[f'{prefix}_ee_joint_state'][0]))
            control[arm_key] = {'position': list(joint_target), 'velocity': [0.0] * len(joint_target)}
            control[gripper_key] = {'position': list(gripper_target), 'velocity': [0.0] * len(gripper_target)}
            arm_targets[prefix] = tuple(joint_target)
        return (control, arm_targets)

    def _interpolate(self, target_control: Mapping[str, Mapping[str, Sequence[float]]]) -> list[dict[str, dict[str, list[float]]]]:
        starts: dict[str, list[float]] = {}
        for prefix in ARM_PREFIXES:
            robot = self._robots[prefix]
            arm_key = self.robot_manager.process_name(robot.arm_name)
            gripper_key = self.robot_manager.process_name(robot.gripper_name)
            starts[arm_key] = _flat_floats(arm_key, self.robot_manager.get_joint(robot, env_idx_list=[self.env_idx])[self.env_idx])
            starts[gripper_key] = _flat_floats(gripper_key, self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[self.env_idx])[self.env_idx])
        moving_steps = int(math.floor(self.interpolation_steps * self.interpolation_fraction))
        sequence = []
        for step in range(self.interpolation_steps):
            if step < moving_steps:
                alpha = (step + 1) / float(moving_steps + 1)
            else:
                alpha = 1.0
            item: dict[str, dict[str, list[float]]] = {}
            for (key, target) in target_control.items():
                target_position = _flat_floats(key, target['position'])
                if len(starts[key]) != len(target_position):
                    raise ActionContractError(f'Control size mismatch for {key}: current={len(starts[key])}, target={len(target_position)}')
                position = [start + (target_value - start) * alpha for (start, target_value) in zip(starts[key], target_position)]
                item[key] = {'position': position, 'velocity': [0.0] * len(position)}
            sequence.append(item)
        return sequence

    @staticmethod
    def _map_gripper(robot: Any, normalized_value: float) -> list[float]:
        (low, high) = (float(value) for value in robot.gripper_scale)
        if high <= low:
            raise ActionContractError(f'Invalid gripper_scale for {robot.robot_name}: {robot.gripper_scale}')
        value = min(max(float(normalized_value), 0.0), 1.0)
        primary = value * (high - low) + low if robot.gripper_move['sign'] == 1 else (1.0 - value) * (high - low) + low
        mimic = robot.gripper_move['mimic']
        return [primary, primary * float(mimic[1]) + float(mimic[2])]

    @staticmethod
    def _normalize_gripper(robot: Any, real_value: float) -> float:
        (low, high) = (float(value) for value in robot.gripper_scale)
        if high <= low:
            raise ActionContractError(f'Invalid gripper_scale for {robot.robot_name}: {robot.gripper_scale}')
        fraction = (float(real_value) - low) / (high - low)
        if robot.gripper_move['sign'] != 1:
            fraction = 1.0 - fraction
        return min(max(float(fraction), 0.0), 1.0)
__all__ = ['ActionContractError', 'ExecutionReport', 'IKExecutionError', 'RoboDojoEEExecutionAdapter']
