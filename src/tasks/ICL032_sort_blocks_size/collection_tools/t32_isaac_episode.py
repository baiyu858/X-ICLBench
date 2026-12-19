"""Isaac Sim runtime for T32 using the official native scene and cuRobo."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy, json, os, sys, traceback
from collections import deque
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
ROOT = Path(__file__).resolve().parents[1]
from tasks.ICL032_sort_blocks_size.collection_tools.t32_dataset import T32Modalities, capture_due, SCHEMA_VERSION

def official_layout(layout):
    rigid = {}
    for b in layout['blocks']:
        idx = int(b['asset'].split('/')[-1])
        (x, y) = b['initial_xy']
        ext = b['effective_extents_m']
        z = 0.765 + float(ext[2]) / 2
        rigid.setdefault('block', []).append({'category': 'block', 'category_idx': idx, 'group': None, 'xlim': [x, x], 'ylim': [y, y], 'zlim': None, 'qpos': [1, 0, 0, 0], 'rotate_deg': 0, 'rotate_rand': False, 'relative_plane': 'Table', 'place_tag': None, 'margin': 0.005, 'check_mode': 'bbox', 'need_check_stable': True, 'label': b['name'], 'default_pos': [x, y, z], 'default_ori': [1, 0, 0, 0], 'scale': b['scale'], 'physics': {'mass': 0.2, 'friction': 0.3, 'type': 'rigid'}, 'visual': {'color': b['color']}})
    return {'Rigid': rigid, 'ProhibitedArea': []}

def run_episode(args, output, layout, routes, gpu_selection=None, session=None):
    import os
    import site
    last_stage = 'runtime_entered'

    def persist(name, value):
        target = Path(output) / name
        with target.open('w') as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())

    def mark(stage):
        nonlocal last_stage
        last_stage = stage
        print(f'[T32 DIAG] {stage}', flush=True)
    mark('python_runtime_entered')
    import isaacsim
    for base in site.getsitepackages():
        for ext in Path(base).glob('isaacsim/exts/isaacsim.core.*'):
            package_root = ext / 'isaacsim'
            if package_root.is_dir() and str(package_root) not in list(isaacsim.__path__):
                isaacsim.__path__.append(str(package_root))
    repo = Path(args.robodojo_root or _PublicPath(_public_path('${ROBODOJO_ROOT}'))).resolve()
    cache_root = Path('/tmp/t32_isaac_cache')
    for name in ('OMNI_KIT_CACHE_PATH', 'OMNI_KIT_DATA_PATH', 'ISAACSIM_CACHE_DIR', 'CARB_APP_CACHE_PATH'):
        os.environ.setdefault(name, str(cache_root / name.lower()))
    cache_root.mkdir(parents=True, exist_ok=True)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from core.common.official_launch import launch_official_app
    from core.common.official_environment import load_official_config
    from core.common.official_scene import create_official_scene
    from tasks.ICL032_sort_blocks_size.collection_tools.t32_persistent import T32Session, reset_layout, recorder_type
    owns_session = session is None
    session = session or T32Session()
    if session.broken:
        raise RuntimeError('T32 persistent session is unhealthy; refusing to start another episode')
    app = session.app
    env = session.env
    recorder = None
    stream = None
    frame_index = None
    writer = None
    result = {'collection_status': 'isaac_running', 'success': False, 'failure_reasons': [], 'planner_backend': 'shared_runtime.NativeCuroboBackend', 'success_contract_version': 't32_sort_blocks_size_curobo_v2'}
    try:
        if app is None:
            mark('before_kit_launch')
            sdk = Path(os.environ.get('ROBODOJO_ISAACLAB_ROOT', _public_path('${ROBODOJO_ROOT}/third_party/IsaacLab')))
            sdk_options = {'isaaclab_root': sdk} if (sdk / 'apps/isaaclab.python.headless.rendering.kit').is_file() else {}
            result['isaaclab_sdk_root'] = str(sdk) if sdk_options else str(repo / 'third_party/IsaacLab')
            app = launch_official_app(repo, gpu_selection['physical_gpu'] if gpu_selection else args.render_gpu,
                                      isolate_cuda=bool(gpu_selection), gpu_selection=gpu_selection,
                                      extra_kit_args='--/validate/p2p/enabled=false', **sdk_options)
            session.app = app
            mark('kit_launch_returned')
            for _ in range(8):
                app.update()
            mark('kit_warmup_complete')
        else:
            mark('reuse_existing_kit')
        if env is None:
            mark('loading_official_config')
            cfg = load_official_config(repo, 'sort_nesting_dolls_by_size', args.render_gpu, args.seed, capture_depth=True)
        else:
            cfg = session.cfg
        mark('import_native_x5')
        from core.common.native_x5 import NativeX5Arm, NativeJointView, numpy_value
        mark('import_native_curobo')
        from core.common.native_curobo import NativeCuroboBackend
        from core.common.curobo_planning import resample_path
        mark('import_video_recorder')
        RGBVideoRecorder = recorder_type()
        mark('import_meta_control')
        from env.robot_manager.control_manager import MetaControl
        mark('import_official_task')
        from task.RoboDojo.tasks.sort_nesting_dolls_by_size import SortNestingDollsBySizeCommon
        from env.environment.task_env import TaskEnv

        class T32Task(SortNestingDollsBySizeCommon, TaskEnv):

            def run_reward(self):
                return None

            def gen_instruction(self, env_idx):
                return ['Arrange five blocks from smallest to largest in a row.']
        mark('loading_official_config')
        from core.common.render_sync import configure_render_sync, render_sync_diagnostics
        incoming = official_layout(layout)
        if env is None:
            configure_render_sync(cfg)
            mark('official_config_loaded')
            (env, cfg, visuals) = create_official_scene(repo, 'sort_nesting_dolls_by_size', args.render_gpu, args.seed, app, incoming, native_config=cfg, task_factory=T32Task, capture_depth=True)
            (session.env, session.cfg, session.visuals) = (env, cfg, visuals)
            session.layout = copy.deepcopy(incoming)
            result['scene_reset'] = {'mode': 'initial_creation', 'scene_rebuilt': True, 'cameras_rebuilt': True}
        else:
            (cfg, visuals) = (session.cfg, copy.deepcopy(session.visuals))
            from core.common.hard_scene import clear_hard_scene
            if getattr(args, 'hard', False):
                clear_hard_scene(env)
            result['scene_reset'] = reset_layout(env, session.layout, incoming, session.episode.native_objects, args.seed)
            session.layout = copy.deepcopy(incoming)
            mark('pose_only_reset_complete')
        if getattr(args, 'hard', False):
            from tasks.ICL032_sort_blocks_size.collection_tools.t32_hard import apply
            from core.common.clutter_selection import episode_split
            hard = apply(env, output, args.seed, args.hard_episode_index, args.hard_batch_seed, args.clutter_pool)
            visuals = dict(visuals, hard_scene=hard)
            result.update(hard_scene=hard, hard_episode_index=args.hard_episode_index, dataset_split=episode_split(args.hard_episode_index))
        result['render_sync'] = render_sync_diagnostics(env)
        persist('render_sync.json', json.dumps(result['render_sync'], indent=2) + '\n')
        mark('official_scene_created')
        manager = env.robot_manager
        manager.set_origin_endpose()
        manager.set_robot_init_state()
        env.reward_manager.init_state()
        physics_dt = float(cfg.sim.dt)
        robots = [NativeJointView(k) for k in manager.robot_key]

        class Episode:
            pass
        ep = session.episode or Episode()
        ep.native_env = env
        ep.manager = manager
        ep.robots = robots
        ep.repo = repo
        ep.physics_dt = physics_dt
        ep.result = result
        ep.layout = layout
        ep.active_block = None
        ep.args = copy.copy(args)
        ep.args.output_dir = Path(output)
        ep.configs = []
        ep.pending_controls = {}
        ep.tracking_position_tolerance_m = 0.02
        ep.tracking_angle_tolerance_deg = 12
        from omegaconf import OmegaConf
        ep.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
        ep.stage = env.scene_manager.stage
        if session.episode is None:
            ep.arms = [NativeX5Arm(ep, i) for i in range(len(robots))]
        for arm in ep.arms:
            joints = arm.robot.get_joint_positions()
            arm.command(joints[arm.arm], float(joints[arm.grip[0]]))
        mark('native_arms_ready')
        objects = {b['name']: obj for obj in env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values() for b in layout['blocks'] if str(obj.instance_config.get('label')) == b['name']}
        if len(objects) != 5:
            raise RuntimeError(f'Expected five block objects, found {sorted(objects)}')
        ep.native_objects = objects
        from core.common.x5_grasp_geometry import load_x5_gripper
        from core.common.asset_paths import asset_root
        ep.gripper_geometry = load_x5_gripper(str(asset_root(repo) / 'Robots/x5/X5A.urdf'))
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_physics import configure_block_contacts
        result['contact_numerics'] = configure_block_contacts(ep.stage, objects)

        class T32Backend(NativeCuroboBackend):
            payload = None

            def plan_pose(self, index, current, position, orientation, phase, carried=None):
                path = super().plan_pose(index, current, position, orientation, phase, carried)
                from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import check_native_finger_path
                check_native_finger_path(ep, index, path, carried)
                if carried is not None and self.payload is not None:
                    from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import check_payload_path
                    obstacles = [(p['object'], np.asarray(p['world_low_m']), np.asarray(p['world_high_m'])) for p in ep.result['native_collision_proxies'][str(index)].values() if p['object'] != carried]
                    (offset, local_rotation, extents) = self.payload
                    check_payload_path(path, ep.arms[index].kine.fk, offset, local_rotation, extents, obstacles, phase)
                return path

            def plan_joints(self, index, current, goal, phase):
                path = super().plan_joints(index, current, goal, phase)
                from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import check_native_finger_path
                check_native_finger_path(ep, index, path, seconds=3.0)
                return path

            def scene(self, index, carried, phase=None):
                self.planning_arm = index
                return super().scene(index, carried, phase)

            def planning_bounds(self, name, low, high):
                from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import measured_box_bounds, repose_bounds
                if name in objects:
                    (p, q) = objects[name].get_world_pose()
                    rotation = Rotation.from_quat(np.roll(numpy_value(q).reshape(4), -1)).as_matrix()
                    block = next((b for b in ep.layout['blocks'] if b['name'] == name))
                    return measured_box_bounds(numpy_value(p).reshape(3), rotation, block['effective_extents_m'])
                if name.startswith('other_arm/'):
                    from pxr import Usd, UsdGeom
                    other = 1 - self.planning_arm
                    link = name.split('/', 1)[1]
                    body_names = manager.robot_key[other].body_names
                    anchor = link if link in body_names else 'link6' if link in ('camera', 'camera_base') else None
                    if anchor is None:
                        raise RuntimeError(f'Missing physical collision anchor for {name}')
                    old = np.array(UsdGeom.Xformable(ep.stage.GetPrimAtPath(ep.arms[other].root_path + '/' + anchor)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                    pose = manager.get_link_pose(manager.robot_list[other], anchor, env_idx_list=[0], is_relative=False)[0]
                    actual = np.eye(4)
                    actual[:3, 3] = pose[:3]
                    actual[:3, :3] = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
                    return repose_bounds(low, high, old, actual)
                return (low, high)

            def exclude_obstacle(self, name, carried, phase):
                return name == carried
        if session.episode is None:
            ep.curobo_backend = T32Backend(ep)
            session.episode = ep
        else:
            ep.curobo_backend.payload = None
            ep.curobo_backend._pose_cache = []
            result.update(planner_backend='curobo', planner_instance='native RobotManager.planner', planner_reused=True)
            ep.curobo_backend.scene(0, None)
        result['simulator_lifecycle'] = 'persistent_app_scene_cameras_planner_pose_only_reset'
        frame_index = (output / 'video_frames.jsonl').open('w')
        stream = (output / 'trajectory.jsonl').open('w')
        ep.video_index = frame_index
        ep.trajectory = stream
        ep.previous_ee_pose = {}
        ep.step_count = 0
        ep.frame_count = 0
        ep.stability_samples = deque(maxlen=122)

        def state_frame():
            frame = {'blocks': {}, 'joints_rad': [a.robot.get_joint_positions()[a.arm].tolist() for a in ep.arms], 'commanded_joints_rad': [a.commanded[a.arm].tolist() for a in ep.arms], 'fingers_m': [a.robot.get_joint_positions()[a.grip].tolist() for a in ep.arms], 'gripper_open': all((float(a.robot.get_joint_positions()[a.grip].min()) > 0.04 for a in ep.arms)), 'gripper_retreated': getattr(ep, 'final_retreat_complete', False)}
            for b in layout['blocks']:
                obj = objects[b['name']]
                p = numpy_value(obj.get_world_pose()[0]).reshape(3)
                q = numpy_value(obj.get_world_pose()[1]).reshape(4)
                frame['blocks'][b['name']] = {'position': p.tolist(), 'quaternion_wxyz': q.tolist(), 'velocity': numpy_value(obj.get_linear_velocity()).reshape(3).tolist(), 'angular_velocity': numpy_value(obj.get_angular_velocity()).reshape(3).tolist()}
            return frame
        ep.snapshot = state_frame
        ep.final_retreat_complete = False
        writer = T32Modalities(ep)
        recorder = RGBVideoRecorder(env, output / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True, episode_writer=writer)
        writer.configure()
        recorder.warmup(render_frames=10)
        mark('camera_warmup_complete')
        result.update(environment='official', task='ICL032_sort_blocks_size', physics_dt_s=physics_dt, camera_profile=visuals.get('camera_profile'), camera_videos=recorder.camera_videos, visual_overrides=visuals, asset_root=layout['asset_root'], dataset_schema_version=SCHEMA_VERSION)

        def step():
            env.step([MetaControl(copy.deepcopy(ep.pending_controls))])
            env.sim_step(render=False)
            ep.step_count += 1
            if capture_due(ep.step_count, recorder.frame_count, physics_dt):
                recorder.capture(force=True)
        for _ in range(round(1 / physics_dt)):
            step()
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import route_candidates, TCP, OPEN, preflight_route, plan_transfer, fatal_runtime_error
        recovery_home = [a.robot.get_joint_positions()[a.arm].copy() for a in ep.arms]
        completed_blocks = []
        for route in routes['routes']:
            mark(f"route_start:{route['block']}")
            name = route['block']
            ep.active_block = name
            block = next((b for b in layout['blocks'] if b['name'] == name))
            source = numpy_value(objects[name].get_world_pose()[0]).reshape(3)
            destination = np.r_[block['target_xy'], 0.765 + block['effective_extents_m'][2] / 2]
            source = source + np.array([0.0, 0.0, 0.004])
            destination = destination + np.array([0.0, 0.0, 0.004])
            chosen = None
            errors = []
            reach_checks = []
            result.setdefault('reachability_checks', {})[name] = reach_checks
            persist('last_route_checkpoint.json', json.dumps({'kind': 'measured_diagnostic_checkpoint', 'block': name, 'completed_blocks': completed_blocks, 'step': ep.step_count, 'state': state_frame(), 'joint_positions': [a.robot.get_joint_positions().tolist() for a in ep.arms], 'joint_velocities': [a.robot.get_joint_velocities().tolist() for a in ep.arms]}, indent=2) + '\n')

            def find_route(extended=False):
                measured_q = numpy_value(objects[name].get_world_pose()[1]).reshape(4)
                measured_rotation = Rotation.from_quat(np.roll(measured_q, -1)).as_matrix()
                for (candidate, rotation, pitch) in route_candidates(ep.arms, source, destination, reach_checks, extended=extended, gripper_geometry=ep.gripper_geometry, block_extents=block['effective_extents_m'], block_rotation=measured_rotation):
                    try:
                        current = candidate.robot.get_joint_positions()[candidate.arm].copy()
                        block_q = numpy_value(objects[name].get_world_pose()[1]).reshape(4)
                        block_rotation = Rotation.from_quat(np.roll(block_q, -1)).as_matrix()
                        ep.curobo_backend.payload = (TCP - rotation.T @ np.array([0.0, 0.0, 0.004]), rotation.T @ block_rotation, block['effective_extents_m'])

                        def check_path(q, point, phase, carried):
                            return ep.curobo_backend.plan_pose(candidate.index, q, np.asarray(point) - rotation @ TCP, rotation, phase, name if carried else None)
                        (actual_p, actual_r) = candidate.pose()
                        path = preflight_route(check_path, current, source, destination, approach_origin=actual_p + actual_r @ TCP)
                    except RuntimeError as exc:
                        reach_checks[-1].update(route_passed=False, route_error=str(exc)[:2000])
                        if len(reach_checks) % 8 == 0:
                            persist('reachability_checks.json', json.dumps(result['reachability_checks'], indent=2) + '\n')
                        if fatal_runtime_error(exc):
                            raise
                        errors.append(str(exc))
                        continue
                    reach_checks[-1]['route_passed'] = True
                    return (candidate, rotation, pitch, path)
                return None
            chosen = find_route()
            if chosen is None:
                mark(f'recovery:{name}:extra_orientations')
                chosen = find_route(extended=True)
            if chosen is None:
                for parked in ep.arms:
                    mark(f'recovery:{name}:park_arm{parked.index}')
                    event = {'block': name, 'arm': parked.index, 'action': 'park_then_replan'}
                    result.setdefault('recovery_attempts', []).append(event)
                    positions = {n: numpy_value(o.get_world_pose()[0]).reshape(3).copy() for (n, o) in objects.items()}
                    try:
                        current = parked.robot.get_joint_positions()[parked.arm].copy()
                        path = ep.curobo_backend.plan_joints(parked.index, current, recovery_home[parked.index], 'recovery_park')
                    except RuntimeError as exc:
                        if fatal_runtime_error(exc):
                            raise
                        event.update(status='planning_failed', error=str(exc))
                        continue
                    for joints in resample_path(path, max(1, round(3.0 / physics_dt))):
                        parked.command(joints, OPEN)
                        step()
                    measured = parked.robot.get_joint_positions()[parked.arm]
                    joint_error = float(np.max(np.abs(measured - recovery_home[parked.index])))
                    displacement = max((float(np.linalg.norm(numpy_value(objects[n].get_world_pose()[0]).reshape(3) - p)) for (n, p) in positions.items()))
                    event.update(joint_error_rad=joint_error, max_block_displacement_m=displacement)
                    if joint_error > 0.03 or displacement > 0.005:
                        event['status'] = 'execution_failed'
                        raise RuntimeError('Recovery park failed tracking or disturbed a block; see motion_progress.json')
                    event['status'] = 'parked'
                    source = numpy_value(objects[name].get_world_pose()[0]).reshape(3) + [0, 0, 0.004]
                    chosen = find_route()
                    if chosen is None:
                        chosen = find_route(extended=True)
                    event['route_found'] = chosen is not None
                    persist('motion_progress.json', json.dumps(result, indent=2) + '\n')
                    if chosen is not None:
                        break
            persist('reachability_checks.json', json.dumps(result['reachability_checks'], indent=2) + '\n')
            if chosen is None:
                raise RuntimeError(f"{name}: no collision-aware reachable grasp; IK checks={len(reach_checks)}, reachable={sum((c['reachable'] for c in reach_checks))}; cuRobo errors={errors[-2:]}; see reachability_checks.json")
            (arm, orientation, pitch, first_path) = chosen
            result.setdefault('selected_routes', []).append({'block': name, 'arm': arm.index, 'tool_pitch_deg': pitch, 'tool_yaw_deg': float(np.degrees(np.arctan2(-orientation[0, 1], orientation[1, 1]))), 'source_tcp': source.tolist(), 'destination_tcp': destination.tolist()})
            persist('motion_progress.json', json.dumps(result, indent=2) + '\n')

            def hold(grip, seconds):
                q = arm.commanded[arm.arm].copy()
                for _ in range(max(1, round(seconds / physics_dt))):
                    arm.command(q, grip)
                    step()

            def move(point, phase, grip, carried=None, planned=None):
                mark(f'motion:{name}:arm{arm.index}:{phase}')
                current = arm.robot.get_joint_positions()[arm.arm].copy()
                target = np.asarray(point) - orientation @ TCP
                if planned is not None:
                    path = planned
                elif phase == 'transfer':
                    path = plan_transfer(lambda q, p, ph: ep.curobo_backend.plan_pose(arm.index, q, p, orientation, ph, carried), current, arm.pose()[0], target)
                else:
                    path = ep.curobo_backend.plan_pose(arm.index, current, target, orientation, phase, carried)
                before = current.copy()
                before_frame = recorder.frame_count
                for joints in resample_path(path, max(1, round(2.0 / physics_dt))):
                    arm.command(joints, grip)
                    step()
                hold(grip, 0.15)
                (actual_p, actual_r) = arm.pose()
                error = float(np.linalg.norm(actual_p - target))
                angle = float(np.degrees(Rotation.from_matrix(orientation @ actual_r.T).magnitude()))
                measured = arm.robot.get_joint_positions()[arm.arm].copy()
                report = {'phase': phase, 'block': name, 'arm': arm.index, 'position_error_m': error, 'angle_error_deg': angle, 'measured_joint_change_rad': float(np.max(np.abs(measured - before))), 'commanded_joint_target_rad': path[-1].tolist(), 'measured_joints_rad': measured.tolist(), 'max_joint_error_rad': float(np.max(np.abs(measured - path[-1]))), 'video_frames_added': recorder.frame_count - before_frame, 'primary_changed_frames': recorder.changed_frame_count}
                result.setdefault('motion_checks', []).append(report)
                persist('motion_progress.json', json.dumps(result, indent=2) + '\n')
                print('[T32 MOTION] ' + json.dumps(report), flush=True)
                if error > 0.02 or angle > 12:
                    raise RuntimeError(f'{name}:{phase}: measured tracking error {error:.4f} m/{angle:.2f} deg')
            move(source + [0, 0, 0.08], 'approach', OPEN, planned=first_path)
            move(source, 'grasp', OPEN)
            hold(-0.005, 0.5)
            initial = numpy_value(objects[name].get_world_pose()[0]).reshape(3).copy()
            move(source + [0, 0, 0.02], 'trial_lift', -0.005, name)
            lifted = numpy_value(objects[name].get_world_pose()[0]).reshape(3)
            if lifted[2] - initial[2] < 0.01:
                hold(-0.005, 0.5)
                move(source + [0, 0, 0.03], 'trial_lift_retry', -0.005, name)
                lifted = numpy_value(objects[name].get_world_pose()[0]).reshape(3)
            if lifted[2] - initial[2] < 0.01:
                raise RuntimeError(f'{name}: physical grasp failed 20 mm trial lift; block rose {lifted[2] - initial[2]:.4f} m')
            (actual_p, _) = arm.pose()
            relative = lifted - actual_p
            actual_rotation = arm.pose()[1]
            block_q = numpy_value(objects[name].get_world_pose()[1]).reshape(4)
            ep.curobo_backend.payload = (actual_rotation.T @ relative, actual_rotation.T @ Rotation.from_quat(np.roll(block_q, -1)).as_matrix(), block['effective_extents_m'])

            def object_tcp(center):
                return np.asarray(center) - relative + orientation @ TCP
            high = max(source[2], destination[2]) + 0.08
            move(object_tcp([lifted[0], lifted[1], high]), 'lift', -0.005, name)
            move(object_tcp([destination[0], destination[1], high]), 'transfer', -0.005, name)
            move(object_tcp(destination), 'place', -0.005, name)
            hold(OPEN, 0.5)
            move(object_tcp(destination + [0, 0, 0.08]), 'retreat', OPEN)
            completed_blocks.append(name)
            result['completed_blocks'] = completed_blocks.copy()
            ep.active_block = None
            if getattr(args, 'camera_smoke', False):
                break
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_success import evaluate_sorting
        for empty_arm in ep.arms:
            empty_arm.command(empty_arm.commanded[empty_arm.arm].copy(), OPEN)
        ep.final_retreat_complete = True
        contract = {}
        for settle_step in range(max(1, round(12 / physics_dt))):
            step()
            if settle_step >= round(4 / physics_dt) and settle_step % max(1, round(0.25 / physics_dt)) == 0:
                contract = evaluate_sorting(list(ep.stability_samples), layout=layout, table_z=0.765)
                if contract['success']:
                    break
        if not contract:
            contract = evaluate_sorting(list(ep.stability_samples), layout=layout, table_z=0.765)
        mark('success_contract_evaluated')
        result.update(success=bool(contract['success']), success_contract=contract, collection_status='completed', steps_completed=ep.step_count, video_frames=recorder.frame_count)
        if getattr(args, 'camera_smoke', False):
            result.update(success=False, collection_status='camera_smoke_completed', failure_reasons=['diagnostic_only_not_a_complete_sorting_episode'])
        writer.close()
        result['storage_profile'] = SCHEMA_VERSION
        result['dataset_files'] = ['trajectory.jsonl', 'joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet', 'camera_pose.jsonl', 'modalities.json']
        persist('runtime_result.json', json.dumps(result, indent=2) + '\n')
        return result
    except BaseException as exc:
        detail = traceback.format_exc()
        result.update(success=False, collection_status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'runtime_failed', failure_stage=last_stage, traceback=detail, failure_reasons=[f'{type(exc).__name__}: {exc}'])
        persist('runtime_exception.log', detail)
        persist('runtime_result.json', json.dumps(result, indent=2) + '\n')
        print(f'[T32 ERROR] stage={last_stage}\n{detail}', file=sys.stderr, flush=True)
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_motion import fatal_runtime_error
        if fatal_runtime_error(exc) or session.episode is None:
            session.broken = True
        raise
    finally:
        cleanup_errors = []
        if writer is not None and (not writer.closed):
            try:
                writer.close()
            except Exception as export_error:
                persist('storage_exception.log', str(export_error) + '\n')
                cleanup_errors.append(str(export_error))
        mark('cleanup_entered')
        for item in (stream, frame_index, recorder):
            if item is not None:
                try:
                    item.close()
                except Exception as error:
                    cleanup_errors.append(str(error))
        if cleanup_errors:
            session.broken = True
            result.update(success=False, collection_status='cleanup_failed', cleanup_errors=cleanup_errors)
            persist('runtime_result.json', json.dumps(result, indent=2) + '\n')
        if owns_session:
            session.close()
        if cleanup_errors:
            raise RuntimeError('T32 recording cleanup failed: ' + '; '.join(cleanup_errors))
