"""Run the first policy-free dual-X5 pick-and-place Oracle in RoboDojo.

This script is intentionally an SSH-side data-generation entry point, not an
evaluation client.  It uses the same saved-layout lifecycle as ``smoke_scene``
and can execute either the legacy EE -> IK path or RoboDojo's native cuRobo
``plan_path`` trajectory.  No policy server or checkpoint participates.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import sys as _shared_sys
from pathlib import Path as _SharedPath
_shared_sys.path.insert(0, str(_SharedPath(__file__).resolve().parents[3]))
import argparse
from dataclasses import asdict, replace
import faulthandler
import json
import math
import os
from pathlib import Path
import sys
import threading
import traceback
from typing import Any

def _pin_requested_physical_gpu_before_cuda_imports() -> int | None:
    """Expose only the requested physical GPU before importing Isaac/Torch."""
    physical = os.environ.get('T1_PHYSICAL_GPU')
    requested_device = None
    for (index, value) in enumerate(sys.argv):
        if value == '--device' and index + 1 < len(sys.argv):
            requested_device = sys.argv[index + 1]
        elif value.startswith('--device='):
            requested_device = value.split('=', 1)[1]
    if physical is None and requested_device and requested_device.startswith('cuda:'):
        physical = requested_device.split(':', 1)[1]
    if physical is None:
        return None
    if not physical.isdigit():
        raise ValueError(f'T1_PHYSICAL_GPU must be a nonnegative GPU index, got {physical!r}')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    from core.common.gpu_identity import resolve_gpu_selection
    selection = resolve_gpu_selection(int(physical))
    os.environ['CUDA_VISIBLE_DEVICES'] = selection['cuda_visible_devices']
    os.environ['T1_GRAPHICS_GPU'] = str(selection['graphics_gpu'])
    print('[T1 GPU IDENTITY] ' + json.dumps(selection), flush=True)
    os.environ['T1_PHYSICAL_GPU'] = physical
    return int(physical)
T1_PHYSICAL_GPU = _pin_requested_physical_gpu_before_cuda_imports()
from t1_video_capture import T1VideoRecorder as RGBVideoRecorder, close_persistent_cameras
from scene_helpers.fruit_assets import X5_MAX_OPENING_M, fruit_gripper_command
from oracle.embodiment import GRIPPER_CENTER_IN_LINK6_M, FINGER_COLLISION_X_LINK6_M
from oracle.execution_adapter import RoboDojoEEExecutionAdapter
from oracle.grasp_planner import DEFAULT_JAW_YAWS_DEG, CubeGraspCandidate, generate_cube_top_grasps, jaw_yaw_from_orientation, link6_position_for_gripper_center, rotate_wxyz, screen_cube_grasps_with_ik
from oracle.motion_planning_adapter import RoboDojoMotionPlanningAdapter
from oracle.transport_guard import TargetTransportGuard, TransportSample
from smoke_scene import CONFIG_NAME, DEFAULT_LAYOUT_GROUP_SEED, TASK_NAME, _build_pose_report as _build_task_pose_report, _find_labeled_rigid, _jsonable, _numeric_vector, _runtime_rigid, _validate_runtime_pose_report, create_saved_layout_task_env
ACTIVE_ARM_PREFIX = 'right'
TARGET_EXTENTS_XY_M = None
FRUIT_GRASP = False

def _build_pose_report(*args, **kwargs):
    return _build_task_pose_report(*args, arm_prefix=ACTIVE_ARM_PREFIX, **kwargs)
PREGRASP_HEIGHT_M = 0.1
GRASP_EE_HEIGHT_M = 0.0
LIFT_HEIGHT_M = 0.12
RELEASE_HEIGHT_M = 0.1
TRANSPORT_CLEARANCE_M = 0.14
TOP_DOWN_ORIENTATION_WXYZ = [-0.188932, 0.681399, -0.188933, -0.681399]
OPEN_GRIPPER = 1.0
GRASP_GRIPPER = 0.5
MIN_TARGET_LIFT_M = 0.025
MAX_TRANSPORT_OFFSET_DRIFT_M = 0.04
TRANSPORT_CHECK_EVERY_STEPS = 10
TARGET_SIZE_M = 0.05
SUPPORT_SURFACE_Z_M = 0.765
CONTAINER_HORIZONTAL_RADIUS_M = 0.085
TARGET_LINEAR_SPEED_MAX_MPS = 0.08
TARGET_ANGULAR_SPEED_MAX_RADPS = 0.8
GRIPPER_OPEN_THRESHOLD = 0.8
REACHABILITY_TARGET_Y_M = [0.05, 0.0, -0.05, -0.1, -0.15]
RECORDING_RENDER_SETTINGS = {'/isaaclab/render/rtx_sensors': True, '/physics/updateToUsd': True}

def _configure_recording_render_sync() -> dict[str, dict[str, Any]]:
    """Enable the USD/RTX transform path used by RoboDojo video capture.

    RoboDojo's default CPU TaskEnv does not use Fabric.  Its headless Kit
    experience also disables PhysX-to-USD updates, which leaves Hydra rendering
    the initial robot transforms even while physics and motion planning advance.
    These settings must be applied after AppLauncher starts Kit but before the
    TaskEnv creates its SimulationContext.
    """
    import carb
    settings = carb.settings.get_settings()
    report: dict[str, dict[str, Any]] = {}
    for (path, required_value) in RECORDING_RENDER_SETTINGS.items():
        previous_value = settings.get(path)
        settings.set_bool(path, required_value)
        report[path] = {'before': previous_value, 'after': settings.get(path)}
    return report

def _runtime_render_sync_report(task_env: Any) -> dict[str, Any]:
    """Read the Isaac Lab/Fabric/Hydra flags that govern camera transforms."""

    def runtime_flag(owner: Any, name: str) -> Any:
        value = getattr(owner, name, None)
        if value is None:
            return None
        try:
            return bool(value() if callable(value) else value)
        except Exception as exc:
            return f'error:{type(exc).__name__}:{exc}'
    sim_wrapper = getattr(task_env, 'sim', None)
    sim_context = getattr(sim_wrapper, 'sim', None)
    report: dict[str, Any] = {'task_env_use_fabric': runtime_flag(task_env, 'use_fabric'), 'sim_has_gui': runtime_flag(sim_context, 'has_gui'), 'sim_has_rtx_sensors': runtime_flag(sim_context, 'has_rtx_sensors')}
    try:
        import carb
        settings = carb.settings.get_settings()
        for path in ('/isaaclab/cameras_enabled', '/isaaclab/render/rtx_sensors', '/app/hydra/renderSettings/useFabricAttributes', '/rtx/hydra/readTransformsFromFabricInRenderDelegate', '/physics/fabricUpdateTransformations', '/physics/updateToUsd'):
            report[path] = settings.get(path)
    except Exception as exc:
        report['carb_settings_error'] = f'{type(exc).__name__}: {exc}'
    return report

def _return_home_actions(initial_action: dict[str, list[float]], safe_retreat_action: dict[str, list[float]]) -> list[tuple[str, dict[str, list[float]]]]:
    """Reuse a proven transport pose before restoring the initial right EE pose."""
    retreat_action = {key: [float(value) for value in values] for (key, values) in safe_retreat_action.items()}
    home_action = {key: [float(value) for value in values] for (key, values) in initial_action.items()}
    retreat_pose = retreat_action[f'{ACTIVE_ARM_PREFIX}_ee_pose']
    if len(retreat_pose) != 7 or len(home_action[f'{ACTIVE_ARM_PREFIX}_ee_pose']) != 7:
        raise ValueError('right EE home and retreat poses must contain seven values')
    retreat_action[f'{ACTIVE_ARM_PREFIX}_ee_joint_state'] = [OPEN_GRIPPER]
    home_action[f'{ACTIVE_ARM_PREFIX}_ee_joint_state'] = [OPEN_GRIPPER]
    return [('retreat_to_transport_clearance', retreat_action), ('return_home', home_action)]

class ResetWatchdog:
    """Dump Python stacks once when saved-layout reset takes too long."""

    def __init__(self, seconds: int) -> None:
        self._seconds = seconds
        self._timer: threading.Timer | None = None

    def start(self) -> None:
        if self._seconds <= 0:
            return
        self._timer = threading.Timer(self._seconds, self._dump)
        self._timer.daemon = True
        self._timer.start()

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _dump(self) -> None:
        print(f'[ORACLE WATCHDOG] saved-layout reset has not returned after {self._seconds}s; Python thread stacks follow', file=sys.stderr, flush=True)
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)

def _parser() -> argparse.ArgumentParser:
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description='Execute a guarded policy-free Oracle phase for P00.')
    from t1_hard import add_arguments
    add_arguments(parser)
    parser.add_argument('robodojo_root', type=Path)
    parser.add_argument('--layout-id', type=int, default=0)
    parser.add_argument('--seed', type=int, help='Background seed; omitted uses fresh entropy per episode')
    parser.add_argument('--randomization-config', type=Path, help='T12-compatible background configuration')
    parser.add_argument('--layout-file', type=Path, help='Replay an exact previously recorded T1 layout without resampling object poses')
    parser.add_argument('--audit-only', action='store_true', help='Check live coordinates and native pick/place IK without executing actions')
    parser.add_argument('--arm', choices=('auto', 'left', 'right'), default='auto', help='Pick/place arm; auto uses the target side of the table')
    parser.add_argument('--layout-group-seed', type=int, default=DEFAULT_LAYOUT_GROUP_SEED)
    parser.add_argument('--phase', choices=('approach', 'grasp', 'place'), default='approach', help='approach=move above the target; grasp=approach, descend, close, lift; place=grasp then release above the bowl')
    parser.add_argument('--execution-mode', choices=('ik', 'motion-plan'), default='ik', help='ik preserves the legacy solve_ik + interpolation baseline; motion-plan uses RoboDojo CuroboPlanner.plan_path without XPolicyLab (default: ik).')
    parser.add_argument('--check-reachability', action='store_true', help='Only probe top-down IK for progressively closer target Y positions; do not move the robot or modify the saved layout.')
    parser.add_argument('--steps-per-waypoint', type=int, default=120, help='Native joint-space interpolation steps per waypoint (default: 120).')
    parser.add_argument('--descent-segments', type=int, default=4, help='Short feedback-checked full-pose segments for the grasp descent.')
    parser.add_argument('--endpoint-hold-steps', type=int, default=20, help='Physics steps holding each planned trajectory endpoint.')
    parser.add_argument('--endpoint-settle-max-steps', type=int, default=180, help='Additional closed-loop endpoint hold steps when measured EE feedback has not converged.')
    parser.add_argument('--endpoint-settle-check-steps', type=int, default=10, help='EE feedback polling interval during endpoint settling.')
    parser.add_argument('--ee-position-tolerance', type=float, default=0.025, help='Maximum measured EE endpoint position error in metres.')
    parser.add_argument('--ee-orientation-tolerance-rad', type=float, default=0.2, help='Maximum measured EE endpoint orientation error in radians.')
    parser.add_argument('--descent-contact-max-error', type=float, default=0.03, help='Maximum vertical-dominant residual accepted as guarded contact.')
    parser.add_argument('--descent-contact-stability', type=float, default=0.0005, help='Maximum error range across four polls for guarded contact.')
    parser.add_argument('--descent-contact-min-progress', type=float, default=0.001, help='Minimum measured downward motion before guarded contact is valid.')
    parser.add_argument('--gripper-command-steps', type=int, default=30, help='Steps over which the closed-loop gripper command is ramped.')
    parser.add_argument('--gripper-max-steps', type=int, default=180, help='Maximum physics steps allowed for the gripper to settle.')
    parser.add_argument('--gripper-stable-steps', type=int, default=12, help='Consecutive stable gripper readings required before stopping.')
    parser.add_argument('--gripper-stable-tolerance', type=float, default=0.005, help='Normalized per-step gripper change considered stable.')
    parser.add_argument('--settle-steps', type=int, default=180, help='Physics steps after the final waypoint (default: 180).')
    parser.add_argument('--batch-count', type=int, default=1, help='Run multiple episodes with one Isaac Sim app')
    parser.add_argument('--target-successes', type=int, default=None)
    parser.add_argument('--record', type=Path, default=None, help='Optional MP4 output path; captures the configured head camera and automatically enables off-screen camera rendering.')
    parser.add_argument('--record-fps', type=int, default=30)
    parser.add_argument('--record-every', type=int, default=8)
    parser.add_argument('--record-camera', default='cam_head')
    parser.add_argument('--record-all-cameras', action='store_true', help='Synchronously record head, left wrist and right wrist RGB')
    parser.add_argument('--reset-watchdog-seconds', type=int, default=0, help='Dump Python thread stacks if saved-layout reset exceeds this many seconds; 0 disables the watchdog (default).')
    AppLauncher.add_app_launcher_args(parser)
    return parser

def _waypoint(action: dict[str, list[float]], xyz: list[float], gripper: float, orientation_wxyz: list[float]):
    result = {key: list(value) for (key, value) in action.items()}
    result[f'{ACTIVE_ARM_PREFIX}_ee_pose'] = [*xyz, *orientation_wxyz]
    result[f'{ACTIVE_ARM_PREFIX}_ee_joint_state'] = [float(gripper)]
    return result

def _rotate_wxyz(vector: list[float], quaternion: list[float]) -> list[float]:
    """Rotate one 3D vector by a normalized wxyz quaternion."""
    return rotate_wxyz(vector, quaternion)

def _link6_position_for_gripper_center(gripper_center_xyz: list[float], orientation_wxyz: list[float]) -> list[float]:
    return list(link6_position_for_gripper_center(gripper_center_xyz, orientation_wxyz, GRIPPER_CENTER_IN_LINK6_M))

def _plan(action: dict[str, list[float]], report: dict, phase: str, *, orientation_wxyz: list[float] | tuple[float, ...] | None=None):
    target = report['objects']['target']['actual_pose_env_xyz_wxyz'][:3]
    bowl = report['objects']['green_plate']['actual_pose_env_xyz_wxyz'][:3]
    orientation = list(orientation_wxyz or TOP_DOWN_ORIENTATION_WXYZ)
    above_target = _link6_position_for_gripper_center([target[0], target[1], target[2] + PREGRASP_HEIGHT_M], orientation)
    grasp = _link6_position_for_gripper_center([target[0], target[1], target[2] + GRASP_EE_HEIGHT_M], orientation)
    lift = _link6_position_for_gripper_center([target[0], target[1], target[2] + LIFT_HEIGHT_M], orientation)
    transport_height = max(target[2] + LIFT_HEIGHT_M, bowl[2] + TRANSPORT_CLEARANCE_M)
    transport_above_bowl = _link6_position_for_gripper_center([bowl[0], bowl[1], transport_height], orientation)
    lower_to_bowl = _link6_position_for_gripper_center([bowl[0], bowl[1], bowl[2] + RELEASE_HEIGHT_M], orientation)
    plan = [('above_target', above_target, OPEN_GRIPPER)]
    if phase in ('grasp', 'place'):
        plan.extend([('grasp_target', grasp, OPEN_GRIPPER), ('close_gripper', grasp, GRASP_GRIPPER), ('lift_target', lift, GRASP_GRIPPER)])
    if phase == 'place':
        plan.extend([('transport_above_bowl', transport_above_bowl, GRASP_GRIPPER), ('lower_to_bowl', lower_to_bowl, GRASP_GRIPPER), ('release_target', lower_to_bowl, OPEN_GRIPPER)])
    return [(name, _waypoint(action, xyz, gripper, orientation)) for (name, xyz, gripper) in plan]

def _select_runtime_grasp_candidate(task_env: Any, report: dict, *, require_place: bool=False) -> tuple[CubeGraspCandidate, list[CubeGraspCandidate]]:
    """Generate geometry-ranked cube grasps and reject IK-infeasible poses."""
    target_report = report['objects']['target']
    target_pose = target_report['actual_pose_env_xyz_wxyz']
    target_category = target_report.get('category')
    neighbor_xy = []
    for (label, object_report) in report['objects'].items():
        if label == 'target' or not label.startswith('distractor_'):
            continue
        neighbor_pose = object_report['actual_pose_env_xyz_wxyz']
        neighbor_xy.append(neighbor_pose[:2])
    candidate_yaws = [math.radians(value) for value in DEFAULT_JAW_YAWS_DEG]
    candidate_yaws.append(jaw_yaw_from_orientation(TOP_DOWN_ORIENTATION_WXYZ))
    generated = generate_cube_top_grasps(target_pose_xyz_wxyz=target_pose, neighbor_xy=neighbor_xy, target_size_m=TARGET_SIZE_M, target_extents_xy_m=TARGET_EXTENTS_XY_M, max_opening_m=X5_MAX_OPENING_M if FRUIT_GRASP else None, gripper_center_in_link6_m=GRIPPER_CENTER_IN_LINK6_M, pregrasp_height_m=PREGRASP_HEIGHT_M, grasp_height_m=GRASP_EE_HEIGHT_M, lift_height_m=LIFT_HEIGHT_M, candidate_jaw_yaws_rad=candidate_yaws)
    active_robot = task_env.robot_manager.get_robot_by_arm_name(f'{ACTIVE_ARM_PREFIX}_arm')
    (_, screened) = screen_cube_grasps_with_ik(generated, robot_manager=task_env.robot_manager, robot=active_robot, env_idx=0)
    if require_place:
        place_screened = []
        for candidate in screened:
            statuses = list(candidate.ik_status)
            reachable = candidate.reachable
            if reachable:
                place_actions = dict(_plan({'left_ee_pose': [0.0] * 7, 'left_ee_joint_state': [OPEN_GRIPPER], 'right_ee_pose': [0.0] * 7, 'right_ee_joint_state': [OPEN_GRIPPER]}, report, 'place', orientation_wxyz=candidate.orientation_wxyz))
                for name in ('transport_above_bowl', 'lower_to_bowl'):
                    result = task_env.robot_manager.solve_ik(target_pose=list(place_actions[name][f'{ACTIVE_ARM_PREFIX}_ee_pose']), env_idx=0, robot=active_robot)
                    status = result.get('status') if isinstance(result, dict) else type(result).__name__
                    statuses.append((name, str(status)))
                    reachable = reachable and status == 'Success'
            place_screened.append(replace(candidate, ik_status=tuple(statuses), reachable=reachable))
        screened = place_screened
    selected = next((item for item in screened if item.reachable), None)
    if selected is None:
        diagnostics = [{'candidate_id': item.candidate_id, 'jaw_yaw_deg': round(math.degrees(item.jaw_yaw_rad), 3), 'ik_status': dict(item.ik_status)} for item in screened]
        current_pose = task_env.robot_manager.get_real_endpose(active_robot, env_idx_list=[0], is_relative=True)[0]
        current_ik = task_env.robot_manager.solve_ik(target_pose=_numeric_vector(current_pose, expected_length=7, name='current EE'), env_idx=0, robot=active_robot)
        planner = task_env.robot_manager.ik_solver[active_robot.robot_name]
        failure_report = {'active_arm': ACTIVE_ARM_PREFIX, 'target': target_report, 'current_ee_pose': _jsonable(current_pose), 'current_pose_ik': _jsonable(current_ik), 'entity_origin_pose': _jsonable(active_robot.entity_origin_pose), 'base_link_origin_pose': _jsonable(active_robot.base_link_origin_pose), 'planner_config_path': str(getattr(planner, 'yml_path', 'unknown')), 'planner_scene': _jsonable(getattr(planner, 'scene_model', {})), 'candidates': diagnostics}
        failure_path = getattr(task_env, 'oracle_diagnostics_dir', None)
        if failure_path is not None:
            (Path(failure_path) / 'ik_failure.json').write_text(json.dumps(failure_report, indent=2) + '\n')
        print('[T1 IK FAILURE] ' + json.dumps(failure_report), flush=True)
        raise RuntimeError(f'No cube grasp candidate has a reachable required route poses: {diagnostics}')
    if FRUIT_GRASP:
        global GRASP_GRIPPER
        GRASP_GRIPPER = fruit_gripper_command(selected.projected_target_width_m)
    return (selected, screened)

def _check_top_down_reachability(task_env: Any, action: dict[str, list[float]], report: dict, *, candidate_y_positions: list[float] | None=None) -> dict:
    """Probe the complete top-down path without changing simulation state."""
    if candidate_y_positions is None:
        candidate_y_positions = REACHABILITY_TARGET_Y_M
    active_robot = task_env.robot_manager.get_robot_by_arm_name(f'{ACTIVE_ARM_PREFIX}_arm')
    required_waypoints = {'above_target', 'grasp_target', 'lift_target', 'transport_above_bowl', 'lower_to_bowl'}
    candidates = []
    for candidate_y in candidate_y_positions:
        probe_report = {**report, 'objects': {**report['objects']}}
        target_report = dict(report['objects']['target'])
        target_pose = list(target_report['actual_pose_env_xyz_wxyz'])
        target_pose[1] = float(candidate_y)
        target_report['actual_pose_env_xyz_wxyz'] = target_pose
        probe_report['objects']['target'] = target_report
        waypoint_results = []
        for (name, waypoint_action) in _plan(action, probe_report, 'place'):
            if name not in required_waypoints:
                continue
            pose = waypoint_action[f'{ACTIVE_ARM_PREFIX}_ee_pose']
            result = task_env.robot_manager.solve_ik(target_pose=list(pose), env_idx=0, robot=active_robot)
            status = result.get('status') if isinstance(result, dict) else None
            waypoint_results.append({'name': name, 'pose_xyz_wxyz': list(pose), 'status': status or type(result).__name__, 'reachable': status == 'Success'})
        candidates.append({'target_y_m': float(candidate_y), 'all_waypoints_reachable': all((item['reachable'] for item in waypoint_results)), 'waypoints': waypoint_results})
    reachable = [item['target_y_m'] for item in candidates if item['all_waypoints_reachable']]
    return {'mode': 'ik_only_no_motion', 'orientation_wxyz': list(TOP_DOWN_ORIENTATION_WXYZ), 'original_target_y_m': float(report['objects']['target']['actual_pose_env_xyz_wxyz'][1]), 'recommended_target_y_m': reachable[0] if reachable else None, 'candidates': candidates}

def _runtime_state(task_env: Any, runtime_layout: dict, *, layout_id: int) -> dict:
    """Read the feedback needed to diagnose one Oracle waypoint."""
    report = _build_pose_report(task_env, runtime_layout, layout_id=layout_id)
    active_robot = task_env.robot_manager.get_robot_by_arm_name(f'{ACTIVE_ARM_PREFIX}_arm')
    return {'target_pose_env_xyz_wxyz': report['objects']['target']['actual_pose_env_xyz_wxyz'], 'container_pose_env_xyz_wxyz': report['objects']['green_plate']['actual_pose_env_xyz_wxyz'], f'{ACTIVE_ARM_PREFIX}_ee_link_pose_env_xyz_wxyz': report[f'{ACTIVE_ARM_PREFIX}_arm']['ee_link_pose_env_xyz_wxyz'], f'{ACTIVE_ARM_PREFIX}_ee_policy_pose_env_xyz_wxyz': report[f'{ACTIVE_ARM_PREFIX}_arm']['ee_pose_policy_env_xyz_wxyz'], f'{ACTIVE_ARM_PREFIX}_arm_joint_positions': _jsonable(task_env.robot_manager.get_joint(active_robot, env_idx_list=[0])[0]), f'{ACTIVE_ARM_PREFIX}_gripper_joint_positions': report[f'{ACTIVE_ARM_PREFIX}_arm']['gripper_joint_positions']}

def _validate_target_lift(initial: dict, checkpoint: dict) -> float:
    """Require the target rigid body, not only the gripper, to move upward."""
    start_z = float(initial['objects']['target']['actual_pose_env_xyz_wxyz'][2])
    current_z = float(checkpoint['target_pose_env_xyz_wxyz'][2])
    lift_m = current_z - start_z
    if lift_m < MIN_TARGET_LIFT_M:
        raise RuntimeError(f'Target did not lift with the gripper (required_lift_m={MIN_TARGET_LIFT_M:.4f}, actual_lift_m={lift_m:.4f}, start_z={start_z:.4f}, current_z={current_z:.4f})')
    return lift_m

def _transport_sample(task_env: Any, runtime_layout: dict, *, layout_id: int) -> TransportSample:
    """Read target and gripper-centre positions for carried-object feedback."""
    state = _runtime_state(task_env, runtime_layout, layout_id=layout_id)
    ee_pose = state[f'{ACTIVE_ARM_PREFIX}_ee_policy_pose_env_xyz_wxyz']
    gripper_offset = rotate_wxyz(GRIPPER_CENTER_IN_LINK6_M, ee_pose[3:])
    gripper_center = [float(ee_pose[index]) + gripper_offset[index] for index in range(3)]
    return TransportSample.from_values(state['target_pose_env_xyz_wxyz'][:3], gripper_center)

def _compose_step_callbacks(*callbacks):
    active = [callback for callback in callbacks if callback is not None]
    if not active:
        return None

    def callback() -> None:
        for item in active:
            item()
    return callback

def _runtime_rigid_velocity(task_env: Any, runtime_layout: dict, label: str) -> tuple[list[float], list[float]]:
    """Read one rigid object's world linear and angular velocity."""
    (_, instance) = _find_labeled_rigid(runtime_layout, label)
    runtime_object = _runtime_rigid(task_env.scene_manager, instance)
    getters = []
    for kind in ('linear', 'angular'):
        getter = getattr(runtime_object, f'get_{kind}_velocity', None)
        if not callable(getter):
            raise RuntimeError(f'Runtime rigid object {label!r} has no get_{kind}_velocity()')
        getters.append(_numeric_vector(getter(), expected_length=3, name=f'{label} {kind} velocity'))
    return (getters[0], getters[1])

def _validate_target_over_container(checkpoint: dict) -> dict[str, float]:
    target = checkpoint['target_pose_env_xyz_wxyz'][:3]
    container = checkpoint['container_pose_env_xyz_wxyz'][:3]
    distance_xy = math.hypot(target[0] - container[0], target[1] - container[1])
    if distance_xy >= CONTAINER_HORIZONTAL_RADIUS_M:
        raise RuntimeError(f'Target is not centered over the container before release (required_distance_xy_lt={CONTAINER_HORIZONTAL_RADIUS_M:.4f}, actual_distance_xy={distance_xy:.4f})')
    if target[2] < SUPPORT_SURFACE_Z_M + MIN_TARGET_LIFT_M:
        raise RuntimeError(f'Target is no longer safely lifted before release (required_z={SUPPORT_SURFACE_Z_M + MIN_TARGET_LIFT_M:.4f}, actual_z={target[2]:.4f})')
    return {'target_container_distance_xy_m': distance_xy, 'target_z_m': float(target[2])}

def _validate_final_place(final_report: dict, *, target_linear_velocity: list[float], target_angular_velocity: list[float], final_action: dict[str, list[float]]) -> dict[str, Any]:
    """Apply the frozen P00 ground-truth placement contract."""
    target = final_report['objects']['target']['actual_pose_env_xyz_wxyz'][:3]
    container = final_report['objects']['green_plate']['actual_pose_env_xyz_wxyz'][:3]
    distance_xy = math.hypot(target[0] - container[0], target[1] - container[1])
    wrong_inside = []
    for (label, object_report) in final_report['objects'].items():
        if label in {'target', 'green_plate'}:
            continue
        position = object_report['actual_pose_env_xyz_wxyz'][:3]
        if math.hypot(position[0] - container[0], position[1] - container[1]) < CONTAINER_HORIZONTAL_RADIUS_M:
            wrong_inside.append(label)
    linear_speed = math.sqrt(sum((float(value) ** 2 for value in target_linear_velocity)))
    angular_speed = math.sqrt(sum((float(value) ** 2 for value in target_angular_velocity)))
    left_open = float(final_action['left_ee_joint_state'][0]) >= GRIPPER_OPEN_THRESHOLD
    right_open = float(final_action['right_ee_joint_state'][0]) >= GRIPPER_OPEN_THRESHOLD
    diagnostics = {'target_container_distance_xy_m': distance_xy, 'target_height_above_support_surface_m': float(target[2]) - SUPPORT_SURFACE_Z_M, 'target_linear_speed_mps': linear_speed, 'target_angular_speed_radps': angular_speed, 'wrong_objects_inside_container': sorted(wrong_inside), 'left_gripper_open': left_open, 'right_gripper_open': right_open}
    failures = []
    if distance_xy >= CONTAINER_HORIZONTAL_RADIUS_M:
        failures.append('target_outside_container_radius')
    if target[2] <= SUPPORT_SURFACE_Z_M:
        failures.append('target_not_above_support_surface')
    if wrong_inside:
        failures.append('wrong_object_inside_container')
    if linear_speed >= TARGET_LINEAR_SPEED_MAX_MPS:
        failures.append('target_linear_speed_above_threshold')
    if angular_speed >= TARGET_ANGULAR_SPEED_MAX_RADPS:
        failures.append('target_angular_speed_above_threshold')
    if not left_open:
        failures.append('left_gripper_not_open')
    if not right_open:
        failures.append('right_gripper_not_open')
    diagnostics['failure_reasons'] = failures
    if failures:
        raise RuntimeError('Final placement does not satisfy the P00 success contract: ' + json.dumps(diagnostics, sort_keys=True))
    return diagnostics

def _oracle_parameters(task_env: Any, initial: dict, initial_action: dict[str, list[float]], *, layout_path: Path, args: argparse.Namespace, grasp_candidate: CubeGraspCandidate | None=None) -> dict:
    """Return the frozen and runtime parameters needed for one P00 execution."""
    scene_config_path = Path(__file__).resolve().parents[1] / 'p00_pick_place_object_scene.json'
    scene_config = _public_loads(scene_config_path.read_text(encoding='utf-8'))
    active_robot = task_env.robot_manager.get_robot_by_arm_name(f'{ACTIVE_ARM_PREFIX}_arm')
    robot_parameters = dict(initial[f'{ACTIVE_ARM_PREFIX}_arm'])
    robot_parameters['arm_joint_positions'] = _jsonable(task_env.robot_manager.get_joint(active_robot, env_idx_list=[0])[0])
    return {'schema': 'ego2sim.robodojo_oracle_parameters.v1', 'task_name': TASK_NAME, 'config_name': CONFIG_NAME, 'layout_path': str(layout_path), 'layout_id': args.layout_id, 'frames': initial['frames'], 'environment': initial['environment'], 'objects': {label: value['actual_pose_env_xyz_wxyz'] for (label, value) in initial['objects'].items()}, 'robot': robot_parameters, 'initial_policy_action': initial_action, 'geometry': {'target_size_m': TARGET_SIZE_M, 'target_extents_xy_m': TARGET_EXTENTS_XY_M, 'fruit_grasp_calibration': 'pending_GPU_physics' if FRUIT_GRASP else None, 'support_surface_z_m': SUPPORT_SURFACE_Z_M, 'finger_collision_x_relative_to_link6_m': FINGER_COLLISION_X_LINK6_M, 'gripper_center_in_link6_m': GRIPPER_CENTER_IN_LINK6_M}, 'oracle': {'execution_mode': args.execution_mode, 'pregrasp_height_m': PREGRASP_HEIGHT_M, 'grasp_ee_height_m': GRASP_EE_HEIGHT_M, 'top_down_orientation_wxyz': TOP_DOWN_ORIENTATION_WXYZ, 'selected_grasp_candidate': asdict(grasp_candidate) if grasp_candidate is not None else None, 'lift_height_m': LIFT_HEIGHT_M, 'release_height_m': RELEASE_HEIGHT_M, 'open_gripper': OPEN_GRIPPER, 'grasp_gripper': GRASP_GRIPPER, 'minimum_lift_m': MIN_TARGET_LIFT_M, 'steps_per_waypoint': args.steps_per_waypoint, 'settle_steps': args.settle_steps, 'descent_segments': args.descent_segments, 'endpoint_hold_steps': args.endpoint_hold_steps, 'endpoint_settle_max_steps': args.endpoint_settle_max_steps, 'endpoint_settle_check_steps': args.endpoint_settle_check_steps, 'ee_position_tolerance_m': args.ee_position_tolerance, 'ee_orientation_tolerance_rad': args.ee_orientation_tolerance_rad, 'descent_contact_max_error_m': args.descent_contact_max_error, 'descent_contact_stability_m': args.descent_contact_stability, 'descent_contact_min_progress_m': args.descent_contact_min_progress, 'gripper_command_steps': args.gripper_command_steps, 'gripper_max_steps': args.gripper_max_steps, 'gripper_stable_steps': args.gripper_stable_steps, 'gripper_stable_tolerance': args.gripper_stable_tolerance, 'simulation_dt_s': _jsonable(getattr(task_env, 'dt', None))}, 'success_contract': scene_config['success']}

def _install_curobo_version_fallback(root: Path) -> None:
    """Use cuRobo's no-tag version when its nested git pointer is stale."""
    import setuptools_scm
    expected_root = (root / 'third_party' / 'curobo').resolve()
    original_get_version = getattr(setuptools_scm, '_t1_original_get_version', None)
    if original_get_version is None:
        original_get_version = setuptools_scm.get_version
        setattr(setuptools_scm, '_t1_original_get_version', original_get_version)

    def get_version_with_curobo_fallback(*args, **kwargs):
        try:
            return original_get_version(*args, **kwargs)
        except LookupError:
            requested_root = Path(kwargs.get('root', '.')).resolve()
            if requested_root == expected_root:
                return 'v0.8.0-no-tag'
            raise
    setuptools_scm.get_version = get_version_with_curobo_fallback

def _run_single_episode(args: argparse.Namespace, simulation_app) -> int:
    from core.common.asset_paths import asset_root
    global ACTIVE_ARM_PREFIX, TARGET_EXTENTS_XY_M, FRUIT_GRASP, TARGET_SIZE_M, GRASP_GRIPPER, RELEASE_HEIGHT_M
    if not hasattr(args, 'experience'):
        args.experience = None
    root = args.robodojo_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'RoboDojo root does not exist: {root}')
    if args.record is not None and args.headless and (not args.experience):
        rendering_experience = root / 'third_party' / 'IsaacLab' / 'apps' / 'isaaclab.python.headless.rendering.kit'
        if not rendering_experience.is_file():
            raise FileNotFoundError(f'Headless recording requires the Isaac Lab rendering experience: {rendering_experience}')
        args.experience = str(rendering_experience)
    selected_layout_path = asset_root(root) / 'Eval_Layout/RoboDojo' / CONFIG_NAME / str(args.layout_group_seed) / f'{TASK_NAME}_{args.layout_id}.json'
    selected_layout = _public_loads(selected_layout_path.read_text())
    from t1_background_randomization import load_background_config, prepare_background
    background_config = load_background_config(args.randomization_config)
    if args.seed is None:
        import secrets
        args.seed = secrets.randbits(63)
    if args.seed < 0:
        raise ValueError('background seed must be non-negative')
    background_output = args.record.resolve().parent if args.record is not None else Path(__file__).resolve().parents[1] / 'reports/randomization' / str(args.seed)
    from t1_layout_sampling import load_position_config, sample_layout, distractor_template
    from scene_helpers.fruit_assets import CATEGORIES, dimensions, release_height
    if args.layout_file is not None:
        selected_layout = _public_loads(args.layout_file.read_text())
        layout_sampling = {'task': 'pick_red_cube_place_in_green_plate', 'source': 'replayed_layout_file', 'layout_file': str(args.layout_file.resolve()), 'seed': args.seed, 'positions': {'enabled': False}, 'objects': {}}
    else:
        selected_layout = distractor_template(selected_layout)
        (selected_layout, layout_sampling) = sample_layout(args.seed, selected_layout, load_position_config(args.randomization_config), root)
    background_output.mkdir(parents=True, exist_ok=True)
    randomized_layout_path = background_output / 'layout.json'
    randomized_layout_path.write_text(json.dumps(selected_layout, indent=2) + '\n')
    (background_output / 'layout_sampling.json').write_text(json.dumps(layout_sampling, indent=2) + '\n')
    print('[T1 LAYOUT] ' + json.dumps(layout_sampling, sort_keys=True), flush=True)
    (target_category, target_instance) = _find_labeled_rigid(selected_layout, 'target')
    FRUIT_GRASP = target_category in CATEGORIES
    TARGET_EXTENTS_XY_M = dimensions(target_category, target_instance['scale'])[:2] if FRUIT_GRASP else None
    TARGET_SIZE_M = min(TARGET_EXTENTS_XY_M) if FRUIT_GRASP else 0.05
    RELEASE_HEIGHT_M = release_height(target_category, target_instance['scale']) if FRUIT_GRASP else 0.1
    ACTIVE_ARM_PREFIX = args.arm if args.arm != 'auto' else 'left' if target_instance['default_pos'][0] < 0 else 'right'
    print(f'[T1 ACTIVE ARM] {ACTIVE_ARM_PREFIX}', flush=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    task_env = None
    recorder = None
    episode_writer = None
    hard_context = None
    hard_quality_sensor = None
    reset_watchdog = ResetWatchdog(args.reset_watchdog_seconds)
    stage = 'starting_app_launcher'
    process_exit_code = 0
    try:
        print(f"[ORACLE STAGE] starting Isaac Lab AppLauncher headless={args.headless} enable_cameras={args.enable_cameras} experience={args.experience or 'auto'}", flush=True)
        from core.common.gpu_launch import select_runtime_cuda_device
        print('[T1 CUDA CURRENT] ' + json.dumps(select_runtime_cuda_device(args.device)), flush=True)
        if args.record is not None:
            stage = 'configuring_recording_render_sync'
            print('[ORACLE RENDER CONFIG] ' + json.dumps(_configure_recording_render_sync(), sort_keys=True), flush=True)

        def report_oracle_stage(message: str) -> None:
            nonlocal stage
            stage = message.replace(' ', '_')
            print(f'[ORACLE STAGE] {message}', flush=True)
            if message in ('resetting saved layout', 'resetting object poses in existing scene'):
                reset_watchdog.start()
        stage = 'preparing_background'
        (background_scene, appearance) = prepare_background(args.seed, background_config, background_output)
        print('[T1 BACKGROUND] ' + json.dumps(appearance, sort_keys=True), flush=True)
        _install_curobo_version_fallback(root)
        print('[T1 CUROBO VERSION] missing git metadata will use v0.8.0-no-tag only for this checkout', flush=True)
        stage = 'creating_saved_layout_task_env'
        existing_env = getattr(simulation_app, '_t1_task_env', None)
        if existing_env is not None:
            from core.common.hard_scene import clear_hard_scene
            clear_hard_scene(existing_env)
            existing_env._t1_hard_guard = None
        if existing_env is not None:
            print('[T1 ENV REUSE] updating object poses; keeping scene and cameras', flush=True)
        (_, task_env, runtime_layout, layout_path) = create_saved_layout_task_env(root, simulation_app, layout_id=args.layout_id, layout_group_seed=args.layout_group_seed, on_stage=report_oracle_stage, background_scene=background_scene, layout_override=selected_layout, layout_override_path=randomized_layout_path, compute_device=args.device if args.device != 'cuda' else 'cuda:0', capture_depth=bool(args.record_all_cameras and args.record is not None), existing_env=existing_env)
        simulation_app._t1_task_env = task_env
        reset_watchdog.close()
        if args.hard:
            stage = 'applying_shared_hard_scene'
            from t1_hard import apply_scene
            (hard_context, hard_quality_sensor) = apply_scene(task_env, runtime_layout, background_output, args)
        from core.common.gpu_launch import verify_runtime_gpu_devices
        verify_runtime_gpu_devices(task_env, args.device if args.device != 'cuda' else 'cuda:0', background_output)
        task_env.oracle_diagnostics_dir = background_output

        def report_pose_stage(message: str) -> None:
            nonlocal stage
            stage = message.replace(' ', '_')
            print(f'[ORACLE STAGE] {message}', flush=True)
        report_pose_stage('reading initial runtime poses')
        initial = _build_pose_report(task_env, runtime_layout, layout_id=args.layout_id, on_stage=report_pose_stage)
        (background_output / 'initial_poses.json').write_text(json.dumps(initial, indent=2) + '\n')
        stage = 'auditing_runtime_coordinates'
        from t1_coordinate_audit import audit_runtime_coordinates
        audit_runtime_coordinates(task_env, initial, background_output / 'coordinate_audit.json')
        _validate_runtime_pose_report(initial)
        official_reward_registered = False
        if args.phase == 'place':
            reward_manager = getattr(task_env, 'reward_manager', None)
            run_reward = getattr(task_env, 'run_reward', None)
            if reward_manager is None or not callable(run_reward):
                raise RuntimeError('phase=place requires TaskEnv.run_reward and RewardManager')
            check_list = getattr(reward_manager, 'check_list', None)
            if not isinstance(check_list, list) or not check_list:
                raise RuntimeError('RewardManager has no per-environment check list')
            if not check_list[0]:
                run_reward()
            official_reward_registered = bool(check_list[0])
            if not official_reward_registered:
                raise RuntimeError('TaskEnv.run_reward registered no placement checks')
        if args.execution_mode == 'motion-plan':
            adapter = RoboDojoMotionPlanningAdapter(task_env, endpoint_hold_steps=args.endpoint_hold_steps, endpoint_settle_max_steps=args.endpoint_settle_max_steps, endpoint_settle_check_steps=args.endpoint_settle_check_steps, position_tolerance_m=args.ee_position_tolerance, orientation_tolerance_rad=args.ee_orientation_tolerance_rad, contact_max_position_error_m=args.descent_contact_max_error, contact_stability_tolerance_m=args.descent_contact_stability, contact_min_progress_m=args.descent_contact_min_progress)
        else:
            adapter = RoboDojoEEExecutionAdapter(task_env, interpolation_steps=args.steps_per_waypoint)
        initial_action = adapter.current_action()
        initial_arm_joints = adapter.current_arm_joints(ACTIVE_ARM_PREFIX) if args.execution_mode == 'motion-plan' else None
        grasp_candidate = None
        screened_grasp_candidates = []
        if args.execution_mode == 'motion-plan' and args.phase in ('grasp', 'place') and (not args.check_reachability) and (not args.hard_smoke_seconds):
            stage = 'selecting_grasp_candidate'
            (grasp_candidate, screened_grasp_candidates) = _select_runtime_grasp_candidate(task_env, initial, require_place=args.phase == 'place')
            print('[ORACLE GRASP CANDIDATES] ' + json.dumps({'selected': grasp_candidate.candidate_id, 'candidates': [{'candidate_id': item.candidate_id, 'jaw_yaw_deg': round(math.degrees(item.jaw_yaw_rad), 3), 'projected_target_width_m': round(item.projected_target_width_m, 6), 'nearest_neighbor_distance_m': round(item.nearest_neighbor_distance_m, 6) if item.nearest_neighbor_distance_m is not None else None, 'neighbor_alignment': round(item.neighbor_alignment, 6), 'geometric_score_m': round(item.geometric_score_m, 6), 'reachable': item.reachable, 'ik_status': dict(item.ik_status)} for item in screened_grasp_candidates]}, sort_keys=True), flush=True)
        if args.audit_only:
            result = {'coordinate_audit_passed': True, 'native_pick_place_ik_verified': grasp_candidate is not None, 'physical_pick_place_verified': False, 'selected_grasp': asdict(grasp_candidate) if grasp_candidate else None}
            (background_output / 'audit_result.json').write_text(json.dumps(result, indent=2) + '\n')
            print('[T1 AUDIT COMPLETE] ' + json.dumps(result), flush=True)
            return 0
        plan = _plan(initial_action, initial, args.phase, orientation_wxyz=grasp_candidate.orientation_wxyz if grasp_candidate is not None else None)
        if args.execution_mode == 'motion-plan':
            if args.phase == 'approach':
                allowed = {'above_target'}
            elif args.phase == 'grasp':
                allowed = {'above_target', 'grasp_target', 'close_gripper', 'lift_target'}
            else:
                allowed = {'above_target', 'grasp_target', 'close_gripper', 'lift_target', 'transport_above_bowl', 'lower_to_bowl', 'release_target'}
            plan = [(name, action) for (name, action) in plan if name in allowed]
        print('[ORACLE PARAMETERS]', flush=True)
        print(json.dumps(_oracle_parameters(task_env, initial, initial_action, layout_path=layout_path, args=args, grasp_candidate=grasp_candidate), indent=2, sort_keys=True), flush=True)
        if args.check_reachability:
            stage = 'checking_top_down_reachability'
            result = _check_top_down_reachability(task_env, initial_action, initial)
            print('[ORACLE REACHABILITY]', flush=True)
            print(json.dumps(result, indent=2, sort_keys=True), flush=True)
            if result['recommended_target_y_m'] is None:
                raise RuntimeError('No tested target Y position makes every top-down waypoint reachable')
            print(f"[ORACLE REACHABILITY PASS] recommended_target_y_m={result['recommended_target_y_m']}", flush=True)
            return 0
        if args.record is not None:
            from t1_episode_writer import EpisodeWriter
            episode_writer = EpisodeWriter(task_env, runtime_layout, background_output, seed=args.seed, sampling=layout_sampling, video_fps=args.record_fps)
            render_sync_report = _runtime_render_sync_report(task_env)
            print('[ORACLE RENDER SYNC] ' + json.dumps(render_sync_report, sort_keys=True), flush=True)
            invalid_render_settings = {path: render_sync_report.get(path) for path in RECORDING_RENDER_SETTINGS if render_sync_report.get(path) is not True}
            if render_sync_report.get('sim_has_rtx_sensors') is not True:
                invalid_render_settings['sim_has_rtx_sensors'] = render_sync_report.get('sim_has_rtx_sensors')
            if invalid_render_settings:
                raise RuntimeError('Recording render synchronization was not enabled before TaskEnv startup: ' + json.dumps(invalid_render_settings, sort_keys=True))
            recorder = RGBVideoRecorder(task_env, args.record, camera_name=args.record_camera, fps=args.record_fps, every_steps=args.record_every, episode_writer=episode_writer, all_cameras=args.record_all_cameras, include_third_person=args.record_all_cameras)
            print(f'[ORACLE VIDEO] armed={recorder.output_path}; priming the official RoboDojo tiled RGB path', flush=True)
            stage = 'warming_video_renderer'
            recorder.warmup()
            if args.hard:
                stage = 'validating_hard_layout'
                try:
                    hard_context['hard_layout_quality'] = hard_quality_sensor.measure()
                except ValueError:
                    quality_file = background_output / 'hard_layout_quality.json'
                    if not args.hard_smoke_seconds or not quality_file.is_file():
                        raise
                    from core.common.distractor_assets import file_sha256
                    evidence = _public_loads(quality_file.read_text())
                    hard_context['hard_layout_quality'] = dict(passed=False, file=quality_file.name, sha256=file_sha256(quality_file), assessment=evidence['assessment'])
                episode_writer.metadata.update(hard_context)
                if args.hard_smoke_seconds:
                    hard_context.update(hard_smoke_test=True, expert_collection_skipped=True)
                    for _ in range(math.ceil(args.hard_smoke_seconds / episode_writer.physics_dt)):
                        task_env.sim_step(render=True)
                        recorder.capture()
                    from t1_hard import finalize_recording
                    finalize_recording(recorder, episode_writer, hard_context, success=False, stage='hard_smoke_completed' if hard_context['hard_layout_quality']['passed'] else 'hard_smoke_quality_rejected')
                    recorder = None
                    return 0
        print(f'[ORACLE PLAN] phase={args.phase} execution_mode={args.execution_mode} layout={layout_path} waypoints={[name for (name, _) in plan]}', flush=True)
        stage = 'executing_waypoints'
        transport_guard = None
        for (name, action) in plan:
            if episode_writer is not None:
                episode_writer.phase = name
            target = action[f'{ACTIVE_ARM_PREFIX}_ee_pose'][:3]
            gripper = action[f'{ACTIVE_ARM_PREFIX}_ee_joint_state'][0]
            print(f'[ORACLE WAYPOINT] name={name} {ACTIVE_ARM_PREFIX}_xyz={target} gripper={gripper:.3f}', flush=True)
            if args.execution_mode == 'motion-plan':
                if name == 'above_target':
                    motion_report = adapter.execute_path(action, arm_prefix=ACTIVE_ARM_PREFIX, render=recorder is not None, on_step=recorder.capture if recorder is not None else None)
                    print('[ORACLE MOTION] ' + json.dumps(asdict(motion_report), sort_keys=True), flush=True)
                elif name == 'grasp_target':
                    descent_reports = adapter.execute_linear_descent(action, arm_prefix=ACTIVE_ARM_PREFIX, segments=args.descent_segments, render=recorder is not None, on_step=recorder.capture if recorder is not None else None)
                    print('[ORACLE MOTION DESCENT] ' + json.dumps([asdict(report) for report in descent_reports], sort_keys=True), flush=True)
                elif name == 'close_gripper':
                    gripper_report = adapter.execute_gripper_closed_loop(action, arm_prefix=ACTIVE_ARM_PREFIX, command_steps=args.gripper_command_steps, max_steps=args.gripper_max_steps, stable_steps=args.gripper_stable_steps, stable_tolerance=args.gripper_stable_tolerance, render=recorder is not None, on_step=recorder.capture if recorder is not None else None)
                    print('[ORACLE GRIPPER] ' + json.dumps(asdict(gripper_report), sort_keys=True), flush=True)
                elif name == 'lift_target':
                    motion_report = adapter.execute_path(action, arm_prefix=ACTIVE_ARM_PREFIX, render=recorder is not None, on_step=recorder.capture if recorder is not None else None)
                    print('[ORACLE MOTION LIFT] ' + json.dumps(asdict(motion_report), sort_keys=True), flush=True)
                elif name == 'transport_above_bowl':
                    if transport_guard is None:
                        raise RuntimeError('Transport started before the grasp was verified')
                    transport_callback = _compose_step_callbacks(recorder.capture if recorder is not None else None, transport_guard.on_step)
                    motion_report = adapter.execute_path(action, arm_prefix=ACTIVE_ARM_PREFIX, render=recorder is not None, on_step=transport_callback)
                    transport_guard.check_now()
                    print('[ORACLE MOTION TRANSPORT] ' + json.dumps(asdict(motion_report), sort_keys=True), flush=True)
                elif name == 'lower_to_bowl':
                    if transport_guard is None:
                        raise RuntimeError('Container descent started before the grasp was verified')
                    transport_callback = _compose_step_callbacks(recorder.capture if recorder is not None else None, transport_guard.on_step)
                    descent_reports = adapter.execute_linear_descent(action, arm_prefix=ACTIVE_ARM_PREFIX, segments=args.descent_segments, render=recorder is not None, on_step=transport_callback)
                    transport_guard.check_now()
                    print('[ORACLE MOTION PLACE DESCENT] ' + json.dumps([asdict(report) for report in descent_reports], sort_keys=True), flush=True)
                elif name == 'release_target':
                    gripper_report = adapter.execute_gripper_closed_loop(action, arm_prefix=ACTIVE_ARM_PREFIX, command_steps=args.gripper_command_steps, max_steps=args.gripper_max_steps, stable_steps=args.gripper_stable_steps, stable_tolerance=args.gripper_stable_tolerance, render=recorder is not None, on_step=recorder.capture if recorder is not None else None)
                    print('[ORACLE GRIPPER RELEASE] ' + json.dumps(asdict(gripper_report), sort_keys=True), flush=True)
                else:
                    raise RuntimeError(f'Unsupported motion-plan waypoint: {name}')
            else:
                adapter.execute(action, render=recorder is not None, on_step=recorder.capture if recorder is not None else None)
            checkpoint = _runtime_state(task_env, runtime_layout, layout_id=args.layout_id)
            print('[ORACLE STATE] ' + json.dumps({'name': name, 'command': {f'{ACTIVE_ARM_PREFIX}_ee_pose': action[f'{ACTIVE_ARM_PREFIX}_ee_pose'], f'{ACTIVE_ARM_PREFIX}_gripper': action[f'{ACTIVE_ARM_PREFIX}_ee_joint_state']}, 'actual': checkpoint}, sort_keys=True), flush=True)
            if name == 'lift_target':
                measured_lift_m = _validate_target_lift(initial, checkpoint)
                print(f'[ORACLE GRASP VERIFIED] target_lift_m={measured_lift_m:.6f}', flush=True)
                if args.execution_mode == 'motion-plan' and args.phase == 'place':
                    baseline = _transport_sample(task_env, runtime_layout, layout_id=args.layout_id)
                    transport_guard = TargetTransportGuard(lambda : _transport_sample(task_env, runtime_layout, layout_id=args.layout_id), baseline=baseline, minimum_target_z_m=float(initial['objects']['target']['actual_pose_env_xyz_wxyz'][2]) + MIN_TARGET_LIFT_M, maximum_offset_drift_m=MAX_TRANSPORT_OFFSET_DRIFT_M, check_every_steps=TRANSPORT_CHECK_EVERY_STEPS)
            elif name == 'lower_to_bowl':
                pre_release = _validate_target_over_container(checkpoint)
                print('[ORACLE PLACE PRE-RELEASE] ' + json.dumps(pre_release, sort_keys=True), flush=True)
        for _ in range(args.settle_steps):
            task_env.sim_step(render=recorder is not None)
            if recorder is not None:
                recorder.capture()
            reward_manager = getattr(task_env, 'reward_manager', None)
            if reward_manager is not None and hasattr(reward_manager, 'step'):
                reward_manager.step(env_idx_list=[0])
        final = _build_pose_report(task_env, runtime_layout, layout_id=args.layout_id)
        print('[ORACLE FINAL POSES]')
        print(json.dumps(final, indent=2, sort_keys=True))
        if args.phase == 'place':
            (target_linear, target_angular) = _runtime_rigid_velocity(task_env, runtime_layout, 'target')
            final_action = adapter.current_action()
            place_diagnostics = _validate_final_place(final, target_linear_velocity=target_linear, target_angular_velocity=target_angular, final_action=final_action)
            official_reward = task_env.reward_manager.get_reward()[0]
            if not official_reward_registered or float(official_reward) < 1.0 - 0.001:
                raise RuntimeError(f'RoboDojo RewardManager rejected the final placement (reward={official_reward!r})')
            if args.execution_mode == 'motion-plan':
                if transport_guard is None:
                    raise RuntimeError('Motion-planned placement completed without a transport guard')
                print('[ORACLE TRANSPORT VERIFIED] ' + json.dumps(asdict(transport_guard.report()), sort_keys=True), flush=True)
            print('[ORACLE PLACE VERIFIED] ' + json.dumps({**place_diagnostics, 'robodojo_reward': float(official_reward)}, sort_keys=True), flush=True)
            if args.execution_mode == 'motion-plan':
                stage = f'returning_{ACTIVE_ARM_PREFIX}_arm_home'
                home_reports = []
                safe_retreat_action = next((action for (name, action) in plan if name == 'transport_above_bowl'), None)
                if safe_retreat_action is None:
                    raise RuntimeError('Cannot return home without the verified transport-above-bowl waypoint')
                for (home_name, home_action) in _return_home_actions(initial_action, safe_retreat_action):
                    print(f"[ORACLE HOME WAYPOINT] name={home_name} {ACTIVE_ARM_PREFIX}_xyz={home_action[f'{ACTIVE_ARM_PREFIX}_ee_pose'][:3]} gripper={home_action[f'{ACTIVE_ARM_PREFIX}_ee_joint_state'][0]:.3f}", flush=True)
                    if home_name == 'return_home':
                        if initial_arm_joints is None:
                            raise RuntimeError('Initial active-arm joints were not captured for homing')
                        home_report = adapter.execute_joint_path(initial_arm_joints, home_action, arm_prefix=ACTIVE_ARM_PREFIX, render=recorder is not None, on_step=recorder.capture if recorder is not None else None)
                    else:
                        home_report = adapter.execute_path(home_action, arm_prefix=ACTIVE_ARM_PREFIX, render=recorder is not None, on_step=recorder.capture if recorder is not None else None)
                    home_reports.append({'name': home_name, **asdict(home_report)})
                print('[ORACLE HOME VERIFIED] ' + json.dumps(home_reports, sort_keys=True), flush=True)
        if recorder is not None:
            stage = 'validating_recording'
            print(f'[ORACLE VIDEO] frames={recorder.frame_count} changed_frames={recorder.changed_frame_count} identical_frames={recorder.identical_frame_count} path={recorder.output_path}')
            if recorder.frame_count == 0:
                raise RuntimeError('Recording was requested but the camera produced zero RGB frames')
            if recorder.frame_count > 1 and recorder.changed_frame_count == 0:
                raise RuntimeError('Recording produced a frozen RGB stream: every captured frame was identical')
        completion = 'above_target' if args.execution_mode == 'motion-plan' and args.phase == 'approach' else 'verified_object_in_container' if args.execution_mode == 'motion-plan' and args.phase == 'place' else 'verified_target_lift' if args.execution_mode == 'motion-plan' else 'legacy_phase_complete'
        print(f'[ORACLE PASS] phase={args.phase} execution_mode={args.execution_mode} completion={completion} layout_id={args.layout_id}')
        if episode_writer is not None:
            if args.hard:
                from t1_hard import finalize_recording
                stage = 'validating_hard_dataset'
                finalize_recording(recorder, episode_writer, hard_context, success=True, stage=completion)
                recorder = None
            else:
                episode_writer.result(success=args.phase == 'place' and args.execution_mode == 'motion-plan', stage=completion)
        return 0
    except Exception as exc:
        process_exit_code = 1
        if episode_writer is not None:
            episode_writer.result(success=False, stage=stage, error=f'{type(exc).__name__}: {exc}')
        elif args.record is not None:
            result_path = Path(args.record).parent / 'result.json'
            result_path.write_text(json.dumps({'success': False, 'stage': stage, 'error': f'{type(exc).__name__}: {exc}', 'seed': args.seed, 'frames': 0}, indent=2) + '\n')
        print(f'[ORACLE ERROR] stage={stage} exception={type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1
    finally:
        reset_watchdog.close()
        try:
            try:
                if recorder is not None:
                    recorder.close()
            finally:
                if episode_writer is not None:
                    episode_writer.close()
        finally:
            if hard_quality_sensor is not None:
                hard_quality_sensor.close()
            if task_env is not None:
                print('[T1 ENV REUSE] retaining TaskEnv for the next layout', flush=True)
        if process_exit_code:
            print(f'[ORACLE PROCESS EXIT] code={process_exit_code}', file=sys.stderr, flush=True)
            sys.stdout.flush()
            sys.stderr.flush()

def main() -> int:
    from core.common.asset_paths import asset_root
    global ACTIVE_ARM_PREFIX, TARGET_EXTENTS_XY_M, FRUIT_GRASP, TARGET_SIZE_M, GRASP_GRIPPER, RELEASE_HEIGHT_M
    import hashlib
    import inspect
    import smoke_scene
    print('[T1 CODE] ' + json.dumps({'oracle_file': str(Path(__file__).resolve()), 'scene_builder_file': str(Path(smoke_scene.__file__).resolve()), 'scene_builder_sha256': hashlib.sha256(Path(smoke_scene.__file__).read_bytes()).hexdigest()[:16], 'stability_function_line': smoke_scene._finalize_saved_layout.__code__.co_firstlineno, 'stability_diagnostics_enabled': 'diagnostics_path' in inspect.signature(smoke_scene._finalize_saved_layout).parameters}), flush=True)
    from isaaclab.app import AppLauncher
    args = _parser().parse_args()
    from t1_hard import validate_arguments
    validate_arguments(args)
    if not hasattr(args, 'experience'):
        args.experience = None
    if T1_PHYSICAL_GPU is None:
        raise RuntimeError('T1 must be launched with --device cuda:<physical GPU> or T1_PHYSICAL_GPU')
    args.device = 'cuda:0'
    from core.common.gpu_launch import configure_single_gpu_launch
    configure_single_gpu_launch(args, graphics_gpu=int(os.environ['T1_GRAPHICS_GPU']) if T1_PHYSICAL_GPU is not None else None)
    args.kit_args = ((args.kit_args or '') + f" --/renderer/activeGpu={os.environ['T1_GRAPHICS_GPU']} --/physics/cudaDevice=0").strip()
    if args.record is not None:
        args.enable_cameras = True
        if args.headless and (not args.experience):
            args.experience = str(args.robodojo_root / 'third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit')
        required_extensions = ('isaacsim.replicator.behavior', 'isaacsim.sensors.camera')
        kit_args = args.kit_args or ''
        for extension_name in required_extensions:
            enable_arg = f'--enable {extension_name}'
            if enable_arg not in kit_args:
                kit_args = f'{kit_args} {enable_arg}'.strip()
        args.kit_args = kit_args
    if args.layout_id < 0 or args.layout_group_seed < 0:
        raise ValueError('layout ids and group seeds must be non-negative')
    if args.steps_per_waypoint < 1 or args.settle_steps < 0 or args.reset_watchdog_seconds < 0 or (args.descent_segments < 1) or (args.endpoint_hold_steps < 0) or (args.endpoint_settle_max_steps < 0) or (args.endpoint_settle_check_steps < 1) or (args.ee_position_tolerance <= 0.0) or (args.ee_orientation_tolerance_rad <= 0.0) or (args.descent_contact_max_error <= 0.0) or (args.descent_contact_stability <= 0.0) or (args.descent_contact_min_progress <= 0.0) or (args.gripper_command_steps < 1) or (args.gripper_max_steps < args.gripper_command_steps) or (args.gripper_stable_steps < 1) or (args.gripper_stable_tolerance <= 0.0):
        raise ValueError('invalid execution limits: step counts/tolerances must be positive, endpoint/settle/watchdog steps non-negative, and gripper-max-steps must be at least gripper-command-steps')
    if args.audit_only and (args.phase != 'place' or args.execution_mode != 'motion-plan'):
        raise ValueError('--audit-only requires --phase place --execution-mode motion-plan')
    if args.record is not None and (args.record_fps < 1 or args.record_every < 1):
        raise ValueError('record-fps and record-every must be positive')
    if args.record is not None:
        from scene_helpers.pick_place_t12_scene import load_profile
        (profile, _) = load_profile()
        expected_fps = 1 / profile['physics_dt_s'] / args.record_every
        if not math.isclose(expected_fps, args.record_fps, rel_tol=1e-06):
            raise ValueError(f'record-fps={args.record_fps} conflicts with record-every={args.record_every}; expected {expected_fps:g} FPS')
    root = args.robodojo_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'RoboDojo root does not exist: {root}')
    if args.batch_count < 1:
        raise ValueError('--batch-count must be positive')
    if args.batch_count > 1 and args.record is None:
        raise ValueError('--batch-count > 1 requires --record')
    if args.seed is None:
        import secrets
        args.seed = secrets.randbits(63)
    batch_root = None
    if args.record is not None and args.record.parent.name == 'episode_000':
        batch_root = args.record.parent.parent
    if args.batch_count > 1:
        if args.record.parent.name != 'episode_000':
            raise ValueError('For batch mode --record must be <batch>/episode_000/video.mp4')
    try:
        simulation_app = AppLauncher(vars(args).copy()).app
    except BaseException as exc:
        print(f'[ORACLE APP LAUNCH EXCEPTION] {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1
    try:
        from contextlib import redirect_stderr, redirect_stdout
        batch_status = 0
        success_count = 0
        from t1_collection_status import recorded_success
        for index in range(args.batch_count):
            episode_args = argparse.Namespace(**vars(args))
            episode_args.seed = args.seed + index
            batch_exception = False
            if batch_root is not None:
                episode_dir = batch_root / f'episode_{index:03d}'
                episode_dir.mkdir(parents=True, exist_ok=True)
                episode_args.record = episode_dir / 'video.mp4'
                print(f'[ORACLE BATCH] episode={index:03d}/{args.batch_count:03d} seed={episode_args.seed}', flush=True)
                with (episode_dir / 'run.log').open('w') as episode_log:
                    with redirect_stdout(episode_log), redirect_stderr(episode_log):
                        try:
                            status = _run_single_episode(episode_args, simulation_app)
                        except BaseException as exc:
                            status = 1
                            batch_exception = True
                            print(f'[ORACLE BATCH EXCEPTION] episode={index:03d} {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
                            traceback.print_exc()
            else:
                try:
                    status = _run_single_episode(episode_args, simulation_app)
                except BaseException as exc:
                    status = 1
                    batch_exception = True
                    print(f'[ORACLE BATCH EXCEPTION] episode={index:03d} {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
                    traceback.print_exc()
            from isaaclab.sim import SimulationContext
            if SimulationContext.instance() is not None and getattr(simulation_app, '_t1_task_env', None) is None:
                status = 1
                batch_exception = True
                print('[ORACLE CLEANUP ERROR] simulation context survived close; stopping batch', flush=True)
            print(f'[ORACLE BATCH] episode={index:03d} exit={status}', flush=True)
            batch_status = max(batch_status, int(bool(status)))
            if batch_root is not None and status == 0 and recorded_success(episode_dir):
                success_count += 1
            if batch_root is not None:
                progress = {'attempts': index + 1, 'successes': success_count, 'target_successes': args.target_successes, 'max_attempts': args.batch_count}
                (batch_root / 'progress.json').write_text(json.dumps(progress, indent=2) + '\n')
                print('[T1 COLLECTION PROGRESS] ' + json.dumps(progress), flush=True)
            if args.target_successes is not None and success_count >= args.target_successes:
                print('[T1 COLLECTION COMPLETE] target reached', flush=True)
                return 0
            if batch_exception:
                print(f'[ORACLE BATCH STOP] stopping after episode={index:03d} because its execution failed; later episodes were not run', file=sys.stderr, flush=True)
                break
        return int(success_count < args.target_successes) if args.target_successes is not None else batch_status
    finally:

        def shutdown_deadline():
            print('[T1 SHUTDOWN TIMEOUT] recordings finalized; exiting worker', flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0 if args.target_successes is not None and success_count >= args.target_successes else batch_status)
        shutdown_timer = threading.Timer(60, shutdown_deadline)
        shutdown_timer.daemon = True
        shutdown_timer.start()
        try:
            retained_env = getattr(simulation_app, '_t1_task_env', None)
            if retained_env is not None:
                close_persistent_cameras(retained_env)
                retained_env.close()
            simulation_app.close()
        except SystemExit:
            pass
        finally:
            shutdown_timer.cancel()
if __name__ == '__main__':
    exit_code = main()
    print(f'[ORACLE PROCESS EXIT] code={exit_code}', file=sys.stderr if exit_code else sys.stdout, flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
