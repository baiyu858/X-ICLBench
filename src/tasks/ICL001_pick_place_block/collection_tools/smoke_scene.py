"""Launch one saved RoboDojo layout without a policy server.

This is the smallest SSH-side runtime check for the first Ego2Sim twin task.
It follows RoboDojo's official config assembly, injects one saved eval layout,
resets the TaskEnv once, validates the expected scene inventory, and exits.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import sys as _shared_sys
from pathlib import Path as _SharedPath
_shared_sys.path.insert(0, str(_SharedPath(__file__).resolve().parents[3]))
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import traceback
from typing import Callable
TASK_NAME = 'pick_place_object_twin'
CONFIG_NAME = 'arx_x5'
DEFAULT_LAYOUT_GROUP_SEED = 0
POSE_REPORT_SCHEMA = 'ego2sim.robodojo_runtime_poses.v1'
OFFICIAL_SETTLING_STEPS = 200
MAX_RUNTIME_POSITION_DRIFT_M = 0.02

def _parser() -> argparse.ArgumentParser:
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description='Load one Ego2Sim RoboDojo layout and reset it once.')
    parser.add_argument('robodojo_root', type=Path, help='Path to the pinned RoboDojo checkout.')
    parser.add_argument('--layout-id', type=int, default=0, help='Numbered layout inside the installed layout group (default: 0).')
    parser.add_argument('--layout-group-seed', type=int, default=DEFAULT_LAYOUT_GROUP_SEED, help='Installed Eval_Layout group seed (default: 0).')
    parser.add_argument('--dump-poses', action='store_true', help='Print settled target, bowl, and right-arm runtime poses as JSON without sending a control command.')
    AppLauncher.add_app_launcher_args(parser)
    return parser

def _load_json(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as stream:
        return _public_load(stream)

def _validate_layout(layout: dict, path: Path) -> None:
    geometry = layout.get('Geometry', {})
    rigid = layout.get('Rigid', {})
    problems = []
    if len(geometry.get('ego2sim_tablecloth', [])) != 1 and layout.get('Table', {}).get('ego2sim_support_surface_z_m') != 0.765:
        problems.append('expected one ego2sim_tablecloth')
    if len(rigid.get('bowl', [])) != 1:
        problems.append('expected one bowl')
    cubes = rigid.get('small_cube', [])
    if not cubes:
        problems.append('expected a red small_cube target')
    targets = [(category, item) for (category, instances) in rigid.items() for item in instances if item.get('label') == 'target']
    if len(targets) != 1 or targets[0][0] != 'small_cube':
        problems.append('expected exactly one small_cube target')
    elif not (targets[0][1].get('visual', {}).get('color', [0, 0, 0])[0] > 0.8 and max(targets[0][1].get('visual', {}).get('color', [1, 1, 1])[1:]) < 0.2):
        problems.append('target must be red')
    labels = {item.get('label') for instances in rigid.values() for item in instances if isinstance(item, dict)}
    expected_labels = {'green_plate', 'target', 'distractor_0', 'distractor_1', 'distractor_2'}
    missing_labels = expected_labels - labels
    if missing_labels:
        problems.append(f'missing labels: {sorted(missing_labels)}')
    if problems:
        raise RuntimeError(f"Invalid smoke layout {path}: {'; '.join(problems)}")

def _jsonable(value):
    """Convert tensors, arrays, OmegaConf values, and containers to JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for (key, item) in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    converted = value
    for method_name in ('detach', 'cpu'):
        method = getattr(converted, method_name, None)
        if callable(method):
            converted = method()
    tolist = getattr(converted, 'tolist', None)
    if callable(tolist):
        return _jsonable(tolist())
    item = getattr(converted, 'item', None)
    if callable(item):
        return _jsonable(item())
    items = getattr(converted, 'items', None)
    if callable(items):
        return {str(key): _jsonable(value) for (key, value) in items()}
    if not isinstance(converted, (str, bytes)):
        try:
            return [_jsonable(value) for value in iter(converted)]
        except TypeError:
            pass
    return str(converted)

def _numeric_vector(value, *, expected_length: int, name: str) -> list[float]:
    converted = _jsonable(value)
    while isinstance(converted, list) and len(converted) == 1 and isinstance(converted[0], list):
        converted = converted[0]
    if not isinstance(converted, list) or len(converted) != expected_length:
        raise RuntimeError(f'Expected {name} to contain {expected_length} values, got {converted!r}')
    return [float(item) for item in converted]

def _find_labeled_rigid(runtime_layout: dict, label: str) -> tuple[str, dict]:
    for (category, instances) in runtime_layout.get('Rigid', {}).items():
        for instance in instances:
            if callable(getattr(instance, 'get', None)) and instance.get('label') == label:
                return (category, instance)
    raise RuntimeError(f'Runtime layout has no rigid object labeled {label!r}')

def _rigid_labels(runtime_layout: dict) -> list[str]:
    labels = []
    for instances in runtime_layout.get('Rigid', {}).values():
        for instance in instances:
            if not callable(getattr(instance, 'get', None)):
                continue
            label = instance.get('label')
            if label:
                labels.append(str(label))
    if len(labels) != len(set(labels)):
        raise RuntimeError(f'Runtime layout has duplicate rigid labels: {labels}')
    return sorted(labels)

def _runtime_rigid(scene_manager, instance: dict):
    instance_name = instance.get('inst_name')
    if not instance_name:
        raise RuntimeError(f"Runtime object {instance.get('label')!r} has no resolved inst_name")
    objects = scene_manager.get_objects(env_ids=[0], object_name=instance_name, object_type='rigid')
    if len(objects) != 1:
        raise RuntimeError(f'Expected one runtime rigid object named {instance_name!r}, found {sorted(objects)}')
    return next(iter(objects.values()))

def _object_pose_report(scene_manager, runtime_layout: dict, label: str, env_origin):
    (category, instance) = _find_labeled_rigid(runtime_layout, label)
    runtime_object = _runtime_rigid(scene_manager, instance)
    (local_position, local_orientation) = runtime_object.get_local_pose()
    (world_position, world_orientation) = runtime_object.get_world_pose()
    local_position = _numeric_vector(local_position, expected_length=3, name=f'{label} local position')
    local_orientation = _numeric_vector(local_orientation, expected_length=4, name=f'{label} local orientation')
    world_position = _numeric_vector(world_position, expected_length=3, name=f'{label} world position')
    world_orientation = _numeric_vector(world_orientation, expected_length=4, name=f'{label} world orientation')
    env_position = [world_position[index] - env_origin[index] for index in range(3)]
    return {'label': label, 'category': category, 'category_idx': _jsonable(instance.get('category_idx')), 'instance_name': _jsonable(instance.get('inst_name')), 'prim_path': _jsonable(instance.get('prim_path')), 'declared_pose_env_xyz_wxyz': _numeric_vector(instance.get('default_pos', []), expected_length=3, name=f'{label} declared position') + _numeric_vector(instance.get('default_ori', []), expected_length=4, name=f'{label} declared orientation'), 'actual_pose_env_xyz_wxyz': env_position + world_orientation, 'actual_pose_world_xyz_wxyz': world_position + world_orientation, 'actual_pose_prim_local_xyz_wxyz': local_position + local_orientation}

def _build_pose_report(task_env, runtime_layout: dict, *, layout_id: int, arm_prefix: str='right', on_stage: Callable[[str], None] | None=None) -> dict:

    def report(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage)
    robot_manager = task_env.robot_manager
    scene_manager = task_env.scene_manager
    report('reading environment origin')
    env_origin = _numeric_vector(robot_manager.scene.env_origins[0], expected_length=3, name='environment origin')
    report('locating right arm')
    right_robot = robot_manager.get_robot_by_arm_name(f'{arm_prefix}_arm')
    report('reading right EE pose in environment')
    real_pose_env = robot_manager.get_real_endpose(right_robot, env_idx_list=[0], is_relative=True)[0]
    report('reading right EE pose in world')
    real_pose_world = robot_manager.get_real_endpose(right_robot, env_idx_list=[0], is_relative=False)[0]
    report('reading right policy EE pose')
    policy_pose_env = robot_manager.get_delta_endpose(right_robot, env_idx_list=[0])[0]
    report('reading right gripper joints')
    gripper_joint_positions = robot_manager.get_end_effector_real_val(right_robot, env_idx_list=[0])[0]
    object_reports = {}
    for label in _rigid_labels(runtime_layout):
        report(f'reading rigid pose {label}')
        object_reports[label] = _object_pose_report(scene_manager, runtime_layout, label, env_origin)
    for required_label in ('target', 'green_plate'):
        if required_label not in object_reports:
            raise RuntimeError(f'Runtime pose report is missing required object {required_label!r}')
    return {'schema': POSE_REPORT_SCHEMA, 'task_name': TASK_NAME, 'config_name': CONFIG_NAME, 'layout_id': layout_id, 'quaternion_order': 'wxyz', 'frames': {'object_env': 'world position minus IsaacLab env origin; orientation unchanged', 'ee_policy_env': 'RoboDojo get_delta_endpose; env-relative and adjusted by the robot EE delta matrix', 'ee_link_env': 'physical EE link pose relative to the IsaacLab env origin', 'world': 'Isaac Sim world frame'}, 'environment': {'env_id': 0, 'origin_world_xyz': env_origin}, 'objects': object_reports, f'{arm_prefix}_arm': {'arm_name': _jsonable(right_robot.arm_name), 'gripper_name': _jsonable(right_robot.gripper_name), 'robot_name': _jsonable(right_robot.robot_name), 'ee_link_name': _jsonable(right_robot.ee_link_name), 'entity_origin_pose_xyz_wxyz': _jsonable(right_robot.entity_origin_pose), 'base_link_pose_env_xyz_wxyz': _jsonable(right_robot.base_link_origin_pose), 'ee_pose_policy_env_xyz_wxyz': _numeric_vector(policy_pose_env, expected_length=7, name='right policy EE pose'), 'ee_link_pose_env_xyz_wxyz': _numeric_vector(real_pose_env, expected_length=7, name='right physical EE pose'), 'ee_link_pose_world_xyz_wxyz': _numeric_vector(real_pose_world, expected_length=7, name='right world EE pose'), 'gripper_joint_positions': _jsonable(gripper_joint_positions), 'gripper_scale': _jsonable(right_robot.gripper_scale), 'gripper_move': _jsonable(right_robot.gripper_move)}}

def _validate_runtime_pose_report(report: dict) -> None:
    """Reject objects that fell or were launched away from the saved layout."""
    for (label, object_report) in report['objects'].items():
        declared = object_report['declared_pose_env_xyz_wxyz'][:3]
        actual = object_report['actual_pose_env_xyz_wxyz'][:3]
        drift = math.dist(declared, actual)
        if not math.isfinite(drift) or drift > MAX_RUNTIME_POSITION_DRIFT_M:
            raise RuntimeError(f'Runtime object {label!r} drifted {drift:.6f} m from its declared position (limit={MAX_RUNTIME_POSITION_DRIFT_M:.3f} m): declared={declared}, actual={actual}')

def _stability_snapshot(task_env):
    manager = task_env.scene_manager
    config = getattr(manager, 'config', {})
    layout = config.get('env0', {})
    objects = {}
    for (category, instances) in layout.get('Rigid', {}).items():
        for item in instances:
            label = item['label']
            obj = _runtime_rigid(manager, item)
            (position, rotation) = obj.get_local_pose()
            objects[label] = {'category': category, 'inst_name': item.get('inst_name'), 'position': _numeric_vector(position, expected_length=3, name=f'{label} stability position'), 'quaternion_wxyz': _numeric_vector(rotation, expected_length=4, name=f'{label} stability orientation'), 'declared_position': _jsonable(item['default_pos']), 'physics': _jsonable(item.get('physics', {}))}
            for (key, getter) in (('linear_velocity', 'get_linear_velocity'), ('angular_velocity', 'get_angular_velocity')):
                method = getattr(obj, getter, None)
                if callable(method):
                    objects[label][key] = _numeric_vector(method(), expected_length=3, name=f'{label} {key}')
    return objects

def _stability_diagnostics(before, after):
    objects = {}
    for label in before.keys() & after.keys():
        (first, last) = (before[label], after[label])
        delta = [b - a for (a, b) in zip(first['position'], last['position'])]
        (q1, q2) = (first['quaternion_wxyz'], last['quaternion_wxyz'])
        norm = math.sqrt(sum((v * v for v in q1)) * sum((v * v for v in q2)))
        cosine = min(1.0, abs(sum((a * b for (a, b) in zip(q1, q2)))) / norm) if norm else 0.0
        angle = math.degrees(2 * math.acos(cosine))
        reasons = []
        if max((abs(v) for v in delta)) > 0.04:
            reasons.append('moved_over_40mm_from_check_start')
        if angle > 30:
            reasons.append('rotated_over_30deg_from_check_start')
        if last['position'][2] < 0.715:
            reasons.append('fell_below_support_minus_50mm')
        objects[label] = {'before': first, 'after': last, 'delta_xyz_m': delta, 'rotation_change_deg': angle, 'failure_indicators': reasons}
    return objects

def _finalize_saved_layout(task_env, *, on_stage: Callable[[str], None] | None=None, diagnostics_path: Path | None=None, apply_saved_poses: bool=True) -> None:
    """Mirror RoboDojo EvalEnv's post-reset scene and state initialization."""

    def report(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage)
    task_env.success = [True] * int(task_env.num_envs)
    task_env.end_flag = [False] * int(task_env.num_envs)
    report('applying saved poses')
    if apply_saved_poses:
        task_env.scene_manager.apply_saved_poses(env_idx_list=[0])
    report('checking layout stability')
    before = _stability_snapshot(task_env)
    (stable, unstable_envs) = task_env.scene_manager.layout_manager.check_layout_stability(task_env)
    diagnostics = {'stable': bool(stable), 'unstable_envs': _jsonable(unstable_envs), 'objects': _stability_diagnostics(before, _stability_snapshot(task_env)), 'limitations': 'Endpoint snapshots may miss a transient motion during the native 300-step stability check.'}
    if diagnostics_path is not None:
        diagnostics_path.write_text(json.dumps(diagnostics, indent=2) + '\n')
    if not stable or 0 in {int(env_idx) for env_idx in unstable_envs}:
        print('[T1 STABILITY FAILURE] ' + json.dumps(diagnostics), flush=True)
        detail = f'; diagnostics: {diagnostics_path}' if diagnostics_path is not None else ''
        raise RuntimeError('Saved layout 0 is unstable after applying saved poses' + detail)
    report('settling physics')
    for _ in range(OFFICIAL_SETTLING_STEPS):
        task_env.sim_step(render=False)
    report('setting origin end pose')
    task_env.robot_manager.set_origin_endpose()
    report('setting robot init state')
    task_env.robot_manager.set_robot_init_state()
    report('initializing reward state')
    task_env.reward_manager.init_state()

def create_saved_layout_task_env(root: Path, simulation_app, *, layout_id: int, layout_group_seed: int, on_stage: Callable[[str], None] | None=None, background_scene: Path | None=None, layout_override: dict | None=None, layout_override_path: Path | None=None, compute_device: str | None=None, capture_depth: bool=False, existing_env=None):
    """Create and reset the one-layout environment used by smoke and Oracle.

    Keeping this lifecycle in one place prevents the policy-free Oracle from
    subtly diverging from the already-verified smoke path.
    """

    def report(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage)
    if existing_env is not None:
        from t1_soft_reset import reset_fixed_layout
        layout_path = layout_override_path or root / 'Assets' / 'Eval_Layout' / 'RoboDojo' / CONFIG_NAME / str(layout_group_seed) / f'{TASK_NAME}_{layout_id}.json'
        layout = layout_override if layout_override is not None else _load_json(layout_path)
        _validate_layout(layout, layout_path)
        report('resetting object poses in existing scene')
        reset_fixed_layout(existing_env, layout, seed=layout_id, runtime_rigid=_runtime_rigid)
        (layout_path.parent / 'soft_reset.json').write_text(json.dumps(existing_env._t1_soft_reset_report, indent=2) + '\n')
        _finalize_saved_layout(existing_env, on_stage=on_stage, diagnostics_path=layout_path.parent / 'scene_stability.json', apply_saved_poses=False)
        return (TASK_NAME, existing_env, existing_env.scene_manager.config['env0'], layout_path)
    report('importing RoboDojo modules')
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization
    from core.common.official_environment import configure_cameras, reset_official_environment
    from scene_helpers.pick_place_object_twin import pick_place_object_twin
    from scene_helpers.pick_place_t12_scene import adapt_layout, validate_interaction_scene
    report('assembling config')
    env_cfg_root = root / 'env_cfg'
    eval_cfg = load_yaml(str(env_cfg_root / f'{CONFIG_NAME}.yml'))
    eval_cfg['task_name'] = TASK_NAME
    eval_cfg['num_envs'] = 1
    eval_cfg['seed'] = layout_id
    config_names = eval_cfg['config']
    env_cfg = OmegaConf.create({'sim': load_yaml(str(env_cfg_root / 'sim' / f"{config_names['sim']}.yml")), 'scene': load_yaml(str(env_cfg_root / 'scene' / f"{config_names['scene']}.yml")), 'camera': load_yaml(str(env_cfg_root / 'camera' / f"{config_names['camera']}.yml")), 'robot': load_yaml(str(env_cfg_root / 'robot' / f"{config_names['robot']}.yml")), 'task_env': load_yaml(str(root / 'task' / 'RoboDojo' / 'config' / f'{TASK_NAME}.yml')), 'eval_cfg': eval_cfg})
    if capture_depth:
        for camera_name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            OmegaConf.update(env_cfg, f'camera.annotator.{camera_name}.distance_to_image_plane_capture.type', 'distance_to_image_plane', force_add=True)
            OmegaConf.update(env_cfg, f'camera.annotator.{camera_name}.distance_to_image_plane_capture.device', 'cpu', force_add=True)
    OmegaConf.update(env_cfg, 'sim.scene.num_envs', 1, force_add=True)
    OmegaConf.update(env_cfg, 'sim.seed', [layout_id], force_add=True)
    env_cfg = process_randomization(env_cfg)
    (env_cfg, _) = process_config(env_cfg, task_name=TASK_NAME)
    env_cfg.robot.planner_override_path = str(root / 'task/RoboDojo/tasks/t1_curobo.yml')
    OmegaConf.update(env_cfg, 'camera.default_frequency', eval_cfg['observation'].get('collect_freq', 0), force_add=True)
    env_cfg = configure_cameras(env_cfg)
    if capture_depth:
        for camera_name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            OmegaConf.update(env_cfg, f'camera.annotator.{camera_name}.distance_to_image_plane_capture.type', 'distance_to_image_plane', force_add=True)
            OmegaConf.update(env_cfg, f'camera.annotator.{camera_name}.distance_to_image_plane_capture.device', 'cpu', force_add=True)
    if compute_device is not None:
        if not compute_device.startswith('cuda:') or not compute_device[5:].isdigit():
            raise ValueError('compute_device requires cuda:N')
        OmegaConf.update(env_cfg, 'robot.planner_device', compute_device, force_add=True)
        OmegaConf.update(env_cfg, 'camera.annotator.capture_device', compute_device, force_add=True)
    layout_path = root / 'Assets' / 'Eval_Layout' / 'RoboDojo' / CONFIG_NAME / str(layout_group_seed) / f'{TASK_NAME}_{layout_id}.json'
    if layout_override_path is not None:
        layout_path = layout_override_path
    layout = layout_override if layout_override is not None else _load_json(layout_path)
    _validate_layout(layout, layout_path)
    report(f'creating TaskEnv from {layout_path}')
    task_env = pick_place_object_twin(env_cfg, simulation_app)
    reset_completed = False
    try:
        task_env.background_scene = background_scene
        camera_config = getattr(task_env, 'camera_config', None)
        sim_config = getattr(task_env, 'sim_config', None)
        if camera_config is not None and sim_config is not None:
            print('[T1 CAMERA CONFIG] ' + json.dumps({'main_loop_hz': sim_config.get('frequency_settings', {}).get('/app/runLoops/main/rateLimitFrequency'), 'camera_hz': camera_config.default_frequency, 'physics_dt_s': sim_config.dt, 'render_interval': sim_config.render_interval, 'camera_type': camera_config.cam_head.camera.type}), flush=True)
        report('resetting saved layout')
        task_env.table_visual_report = reset_official_environment(task_env, adapt_layout(layout), layout_id)
        reset_completed = True
        manager = task_env.scene_manager
        task_env._t1_source_layout = deepcopy(manager.layout_manager.saved_layouts[0])
        task_env.tabletop_interaction_report = validate_interaction_scene(
            manager.stage, manager.env_roots[0], manager.config['env0'])
        report('finalizing saved layout')
        _finalize_saved_layout(task_env, on_stage=on_stage,
                               diagnostics_path=layout_path.parent / 'scene_stability.json',
                               apply_saved_poses=False)
        print('[T1 TABLETOP INTERACTION] ' + json.dumps(task_env.tabletop_interaction_report), flush=True)
        runtime_layout = task_env.scene_manager.config.get('env0')
        if runtime_layout is None:
            raise RuntimeError('Scene reset completed without an env0 layout')
        return (TASK_NAME, task_env, runtime_layout, layout_path)
    except BaseException:
        if reset_completed:
            simulation_app._t1_task_env = task_env
        else:
            try:
                task_env.close()
            except BaseException:
                traceback.print_exc()
        raise

def main() -> int:
    from isaaclab.app import AppLauncher
    args = _parser().parse_args()
    root = args.robodojo_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'RoboDojo root does not exist: {root}')
    if args.layout_id < 0 or args.layout_group_seed < 0:
        raise ValueError('layout ids and group seeds must be non-negative')
    os.chdir(root)
    sys.path.insert(0, str(root))
    simulation_app = None
    task_env = None
    stage = 'starting_app_launcher'
    try:
        print('[SMOKE STAGE] starting Isaac Lab AppLauncher', flush=True)
        app_launcher = AppLauncher(args)
        simulation_app = app_launcher.app

        def report_smoke_stage(message: str) -> None:
            nonlocal stage
            stage = message.replace(' ', '_')
            print(f'[SMOKE STAGE] {message}', flush=True)
        (resolved_name, task_env, runtime_layout, _) = create_saved_layout_task_env(root, simulation_app, layout_id=args.layout_id, layout_group_seed=args.layout_group_seed, on_stage=report_smoke_stage)
        robot_count = len(task_env.robot_manager.robot_list)
        if robot_count != 2:
            raise RuntimeError(f'Expected dual_x5 to create 2 robots, found {robot_count}')
        rigid_categories = sorted(runtime_layout.get('Rigid', {}).keys())
        geometry_categories = sorted(runtime_layout.get('Geometry', {}).keys())
        print('[SMOKE STAGE] validating runtime poses', flush=True)
        stage = 'validating_runtime_poses'
        pose_report = _build_pose_report(task_env, runtime_layout, layout_id=args.layout_id)
        _validate_runtime_pose_report(pose_report)
        if args.dump_poses:
            print('[RUNTIME POSES]')
            print(json.dumps(pose_report, indent=2, sort_keys=True))
        print(f'[SMOKE PASS] task={resolved_name} config={CONFIG_NAME} layout_group_seed={args.layout_group_seed} layout_id={args.layout_id} robots={robot_count}')
        print(f'[SMOKE PASS] rigid_categories={rigid_categories}')
        print(f'[SMOKE PASS] geometry_categories={geometry_categories}')
        return 0
    except BaseException as exc:
        print(f'[SMOKE ERROR] stage={stage} exception={type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1
    finally:
        if task_env is not None:
            try:
                task_env.close()
            except SystemExit:
                pass
        if simulation_app is not None:
            try:
                simulation_app.close()
            except SystemExit:
                pass
if __name__ == '__main__':
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
