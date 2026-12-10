"""Motor-only three-block stacking in the original TaskEnv and dual-X5 scene."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.native_recording import NativeRecording
from core.common.native_x5 import NativeX5Arm, NativeJointView, numpy_value
from core.common.native_curobo import NativeCuroboBackend
from core.common.curobo_planning import quaternion
from core.common.motion_quality import timed_path
TCP = np.array([0.151, 0.0, -0.000244])
(OPEN, CLOSED) = (0.044, -0.005)

class Backend(NativeCuroboBackend):

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        try:
            return super().plan_pose(index, current, position, orientation, phase, carried)
        except RuntimeError as original:
            if 'cuRobo pose planning failed' not in str(original):
                raise
            arm = self.env.arms[index]
            diagnostics = []
            for seed in (current, self.env.parking[index]):
                try:
                    goal = arm.kine.solve(position, orientation, seed)
                except RuntimeError as exc:
                    diagnostics.append(dict(error=str(exc)))
                    continue
                self.refresh(index, carried, phase)
                solved = self.planner.plan_joint(current, goal)
                diagnostics.append(dict(status=solved.get('status'), diagnostics=solved.get('diagnostics')))
                if solved.get('status') != 'Success':
                    continue
                path = np.asarray(solved['position'], float)
                if path.ndim != 2 or path.shape[1] != 6 or (not len(path)) or (not np.isfinite(path).all()) or (np.max(np.abs(path[0] - current)) > 0.03):
                    continue
                end = arm.kine.fk(path[-1])
                if np.linalg.norm(end[:3, 3] - position) > 0.001 or Rotation.from_matrix(end[:3, :3] @ orientation.T).magnitude() > 0.01:
                    continue
                self.env.result.setdefault('planning_recoveries', []).append(dict(arm=index, phase=phase, method='curobo_joint_goal_with_verified_fk', carried_object=carried))
                return path
            self.env.result.setdefault('planning_recovery_failures', []).append(dict(arm=index, phase=phase, attempts=diagnostics))
            raise original

    def scene(self, index, carried, phase=None):
        self.planning_arm = index
        model = super().scene(index, carried, phase)
        base = self.env.arms[index].kine.base
        for (key, proxy) in self.env.result['native_collision_proxies'][str(index)].items():
            name = proxy['object']
            if name not in self.env.native_objects:
                continue
            (p, r) = getattr(self.env, 'planning_object_poses', {}).get(name, self.env.pose(name))
            center = base[:3, :3].T @ (p - base[:3, 3])
            if self.exclude_obstacle(name, carried, phase):
                center = np.array([100.0, 100.0, 100.0])
            model['cuboid'][key] = dict(dims=self.env.dimensions[name].tolist(), pose=center.tolist() + quaternion(base[:3, :3].T @ r))
        return model

    def planning_bounds(self, name, low, high):
        if name.startswith('other_arm/'):
            from pxr import Usd, UsdGeom
            from itertools import product
            other = 1 - self.planning_arm
            link = name.split('/', 1)[1]
            key = self.env.manager.robot_key[other]
            anchor = link if link in key.body_names else 'link6'
            path = self.env.arms[other].root_path + '/' + anchor
            usd = np.array(UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            pose = self.env.manager.get_link_pose(self.env.manager.robot_list[other], anchor, env_idx_list=[0], is_relative=False)[0]
            measured = np.eye(4)
            measured[:3, 3] = pose[:3]
            measured[:3, :3] = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
            points = np.c_[np.asarray(list(product(*zip(low, high)))), np.ones(8)]
            points = (measured @ np.linalg.inv(usd) @ points.T).T[:, :3]
            return (points.min(0), points.max(0))
        return (low, high)

    def exclude_obstacle(self, name, carried, phase):
        return name == carried

class Episode(NativeRecording):

    def __init__(self, args, app, result, layout, provenance):
        (self.args, self.repo, self.result) = (args, args.robodojo_root, result)
        self.native_env = self.stream = self.video_index = self.recorder = self.depth_writer = None
        self.step_count = self.frame_count = 0
        self.dimensions = {k: np.asarray(v) for (k, v) in provenance['dimensions_m'].items()}
        self.motion_limits = dict(joint_speed=0.8, ee_speed=0.12)
        self.release_clearance_m = 0.0003 if getattr(args, 'reference_session', None) == 39 else 0.002
        if getattr(args, 'reference_session', None) == 39:
            result['placement_policy'] = 'measured_0p3mm_clearance_slow_descent_progressive_release_v1'
        self.closed = False
        from core.common.official_environment import load_official_config
        from core.common.official_scene import create_official_scene
        from core.common.hard_scene import apply_hard_scene
        from core.common.render_sync import configure_render_sync, render_sync_diagnostics
        from core.common.x5_grasp_geometry import load_x5_gripper
        from core.common.asset_paths import asset_root
        from omegaconf import OmegaConf
        from scene import placement, config_for_slot, sample_scene
        cfg = load_official_config(self.repo, 'stack_blocks', args.cuda_gpu, args.seed, capture_depth=True)
        configure_render_sync(cfg)
        (self.native_env, cfg, visuals) = create_official_scene(self.repo, 'stack_blocks', args.cuda_gpu, args.seed, app, layout, native_config=cfg, task_factory=self.task_factory(), capture_depth=True)
        self.stage = self.native_env.scene_manager.stage
        self.manager = self.native_env.robot_manager
        self.manager.set_origin_endpose()
        self.manager.set_robot_init_state()
        self.native_env.reward_manager.init_state()
        self.physics_dt = float(cfg.sim.dt)
        self.tabletop_z = float(layout['Table']['default_pos'][2] + layout['Table']['scale'][2] / 2)
        self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
        self.pending_controls = {}
        self.robots = [NativeJointView(k) for k in self.manager.robot_key]
        self.native_objects = {str(o.instance_config['label']): o for o in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()}
        if set(self.native_objects) != set(self.dimensions):
            raise RuntimeError('Native scene does not contain exactly the official three blocks')
        geometry = self.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry')
        stands = [o for o in geometry.values() if o.instance_config.get('label') == 'camera_stand']
        if len(stands) != 1 or not self.stage.GetPrimAtPath(stands[0].prim_path).IsValid():
            raise RuntimeError('Official camera stand was not actually loaded')
        from pxr import UsdGeom
        if UsdGeom.Imageable(self.stage.GetPrimAtPath(stands[0].prim_path)).ComputeVisibility() == 'invisible':
            raise RuntimeError('Official camera stand is invisible')
        result['camera_stand'] = dict(path=stands[0].prim_path, loaded=True, visible=True)
        self.arms = [NativeX5Arm(self, i) for i in range(2)]
        self.parking = [a.robot.get_joint_positions()[a.arm].copy() for a in self.arms]
        for arm in self.arms:
            arm.command(self.parking[arm.index], OPEN)
        self.gripper_geometry = load_x5_gripper(str(asset_root(self.repo) / 'Robots/x5/X5A.urdf'))
        from robot_mesh_safety import RobotMeshSafety
        self.robot_mesh_safety = RobotMeshSafety(asset_root(self.repo) / 'Robots/x5/X5A.urdf')
        hard = apply_hard_scene(self.native_env, args.output_dir, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, config=config_for_slot(args.hard_episode_index), scene_sampler=sample_scene, **placement(layout)) if args.hard else None
        result.update(hard_scene=hard, render_sync=render_sync_diagnostics(self.native_env), physics_dt_s=self.physics_dt, camera_profile=visuals['camera_profile'], visual_overrides=visuals, robot_configs=self.configs, environment='official_stack_blocks', layout_provenance=provenance)
        (args.output_dir / 'official_scene.json').write_text(json.dumps(dict(config=OmegaConf.to_container(cfg, resolve=True), visuals=visuals), indent=2) + '\n')
        self.open_recording()

    @staticmethod
    def task_factory():
        from task.RoboDojo.tasks.stack_blocks import stack_blocks
        return stack_blocks

    def pose(self, label):
        (p, q) = self.native_objects[label].get_world_pose()
        return (numpy_value(p).reshape(3), Rotation.from_quat(np.roll(numpy_value(q).reshape(4), -1)).as_matrix())

    def state(self, label):
        obj = self.native_objects[label]
        (p, r) = self.pose(label)
        return dict(position_m=p.tolist(), quaternion_wxyz=quaternion(r), linear_velocity_m_s=numpy_value(obj.get_linear_velocity()).reshape(3).tolist(), angular_velocity_rad_s=numpy_value(obj.get_angular_velocity()).reshape(3).tolist())

    def step(self):
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        self.capture_after_step()
        if self.step_count * self.physics_dt > 100:
            raise RuntimeError('Episode exceeds 100 simulation seconds')

    def hold(self, arm, grip, seconds):
        q = arm.commanded[arm.arm].copy()
        for _ in range(round(seconds / self.physics_dt)):
            arm.command(q, grip)
            self.step()

    def follow(self, arm, path, phase, grip):
        if phase in ('return_to_origin', 'smoke_out', 'smoke_return'):
            self.robot_mesh_safety.check_path(path, grip)
        arm.mark(phase)
        (self.args.output_dir / 'progress.json').write_text(json.dumps(dict(phase=phase, arm=arm.index, target=arm.target, step=self.step_count, frame_count=self.frame_count), indent=2) + '\n')
        limits = dict(joint_speed=0.35, ee_speed=0.035) if phase == 'place' else dict(joint_speed=0.5, ee_speed=0.08) if phase == 'transfer' else self.motion_limits
        if phase == 'place' and getattr(self.args, 'reference_session', None) == 39:
            limits = dict(joint_speed=0.25, ee_speed=0.01)
        for q in timed_path(path, arm.kine, self.physics_dt, round(0.6 / self.physics_dt), **limits):
            arm.command(q, grip)
            self.step()
        self.hold(arm, grip, 0.18)
        error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
        for _ in range(8):
            if error <= 0.008:
                break
            self.hold(arm, grip, 0.15)
            error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
        self.result.setdefault('joint_tracking_checks', []).append(dict(arm=arm.index, phase=phase, error_rad=error, measured_joints_rad=arm.robot.get_joint_positions()[arm.arm].tolist(), goal_joints_rad=np.asarray(path[-1]).tolist()))
        if error > 0.04:
            raise RuntimeError(f'{phase}: joint tracking error {error}')

    def boxes(self, exclude=()):
        return [(n, *getattr(self, 'planning_object_poses', {}).get(n, self.pose(n)), self.dimensions[n]) for n in self.native_objects if n not in exclude]

    def plan(self, arm, point, rotation, phase, carried=None, current=None):
        current = arm.robot.get_joint_positions()[arm.arm] if current is None else current
        path = self.curobo_backend.plan_pose(arm.index, current, np.asarray(point) - rotation @ TCP, rotation, phase, carried)
        self.robot_mesh_safety.check_path(path, CLOSED if carried else OPEN)
        self.gripper_geometry.check_path(path, arm.kine.fk, CLOSED if carried else OPEN, self.boxes(exclude=(carried,) if carried else ()), minimum_steps=60)
        if carried is not None:
            from core.common.curobo_planning import resample_path
            (offset, local_rotation) = self.payload
            obstacles = self.boxes(exclude=(carried,))
            for q in resample_path(path, 120):
                pose = arm.kine.fk(q)
                center = pose[:3, 3] + pose[:3, :3] @ offset
                half = np.abs(pose[:3, :3] @ local_rotation) @ self.dimensions[carried] / 2
                (low, high) = (center - half, center + half)
                if low[2] < self.tabletop_z - 0.001:
                    raise RuntimeError(f'{phase}: carried block intersects table')
                for (name, p, r, size) in obstacles:
                    h = np.abs(r) @ size / 2
                    if np.all(np.minimum(high, p + h) - np.maximum(low, p - h) > 0.001):
                        raise RuntimeError(f'{phase}: carried block intersects {name}')
        return path

    def choose_route(self, label, destination):
        (source, object_r) = self.pose(label)
        source = source + [0, 0, 0.004]
        diagnostics = self.result.setdefault('reachability_checks', {}).setdefault(label, [])
        for pitch in (90.0, 75.0, 60.0, 45.0):
            for arm in sorted(self.arms, key=lambda a: np.linalg.norm(source[:2] - a.kine.base[:2, 3])):
                for yaw in (90.0, 45.0, 135.0, 0.0, 180.0, -45.0, -135.0, -90.0):
                    r = (Rotation.from_euler('z', yaw, degrees=True) * Rotation.from_euler('y', pitch, degrees=True)).as_matrix()
                    row = dict(arm=arm.index, pitch=pitch, yaw=yaw)
                    diagnostics.append(row)
                    try:
                        self.gripper_geometry.check_opening(self.dimensions[label], object_r, r)
                        self.payload = (TCP - r.T @ np.array([0, 0, 0.004]), r.T @ object_r)
                        q = arm.robot.get_joint_positions()[arm.arm].copy()
                        target_tcp = destination + [0, 0, 0.004]
                        points = [source + [0, 0, 0.09], source, source + [0, 0, 0.11], target_tcp + [0, 0, 0.06], target_tcp]
                        for point in points:
                            q = arm.kine.solve(point - r @ TCP, r, q)
                        arm.kine.solve(target_tcp + [0, 0, 0.06] - r @ TCP, r, q)
                        q = arm.robot.get_joint_positions()[arm.arm].copy()
                        first = None
                        for (phase, point, carried) in [('approach', points[0], None), ('grasp', points[1], None), ('lift', points[2], label), ('transfer', points[3], label), ('place', points[4], label)]:
                            path = self.plan(arm, point, r, phase, carried, current=q)
                            if first is None:
                                first = path
                            q = path[-1]
                        self.planning_object_poses = {label: (np.asarray(destination), object_r)}
                        try:
                            self.plan(arm, target_tcp + [0, 0, 0.06], r, 'preflight_retreat', current=q)
                        finally:
                            self.planning_object_poses = {}
                    except RuntimeError as exc:
                        row.update(passed=False, error=str(exc)[:1000])
                        if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory'))):
                            raise
                    else:
                        row['passed'] = True
                        return (arm, r, source, first)
                    finally:
                        (self.args.output_dir / 'reachability_checks.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
        raise RuntimeError(f'{label}: no complete collision-aware source-to-stack route')

    def move_above(self, arm, point, r, phase, carried=None):
        errors = []
        for height in (0.06, 0.09, 0.04):
            try:
                path = self.plan(arm, np.asarray(point) + [0, 0, height], r, phase, carried)
            except RuntimeError as exc:
                if any((x in str(exc).lower() for x in ('cuda error', 'out of memory', 'illegal memory'))):
                    raise
                errors.append(str(exc))
                continue
            self.follow(arm, path, phase, CLOSED if carried else OPEN)
            return
        raise RuntimeError(f'{phase}: no verified reachable clearance route; {errors}')

    def place_measured(self, arm, label, support, r):
        for correction in range(4):
            (p, _) = self.pose(support)
            destination = p + [0, 0, (self.dimensions[support][2] + self.dimensions[label][2]) / 2 + self.release_clearance_m]
            (actual, object_r) = self.pose(label)
            (ep, er) = arm.pose()
            offset = er.T @ (actual - ep)
            self.payload = (offset, er.T @ object_r)
            tcp = destination - r @ offset + r @ TCP
            self.follow(arm, self.plan(arm, tcp, r, 'place', label), 'place', CLOSED)
            (actual, _) = self.pose(label)
            (base, _) = self.pose(support)
            error = float(np.linalg.norm(actual[:2] - base[:2]))
            self.result.setdefault('placement_corrections', []).append(dict(block=label, iteration=correction, xy_error_m=error))
            if error <= 0.0015:
                return
        raise RuntimeError(f'{label}: measured placement failed to converge before release')

    def release_block(self, arm):
        arm.mark('release')
        if getattr(self.args, 'reference_session', None) != 39:
            self.hold(arm, OPEN, 0.5)
            return
        q = arm.commanded[arm.arm].copy()
        initial = float(np.mean(arm.robot.get_joint_positions()[arm.grip]))
        if not 0.0 <= initial <= OPEN:
            raise RuntimeError('Unexpected measured opening before controlled release')
        count = round(0.8 / self.physics_dt)
        for i in range(count):
            t = (i + 1) / count
            t = t * t * (3 - 2 * t)
            arm.command(q, initial + (OPEN - initial) * t)
            self.step()
        self.hold(arm, OPEN, 0.4)
        self.result.setdefault('controlled_releases', []).append(dict(block=arm.target, initial_opening_m=initial, final_opening_m=OPEN, opening_duration_s=0.8, clearance_m=self.release_clearance_m))

    def collect_stability(self):
        from validate_episode import check_stability
        samples = []
        last_error = None
        timeout = 20.0 if getattr(getattr(self, 'args', None), 'reference_session', None) == 39 else 6.0
        self.result['settling_timeout_s'] = timeout
        checks = []
        for i in range(round(timeout / self.physics_dt)):
            self.step()
            if i % 5 == 0:
                samples.append({n: self.state(n) for n in self.native_objects})
            if len(samples) < 50 or i % 125 != 120:
                continue
            candidate = dict(self.result, stability_samples=samples[-50:], final_states={n: self.state(n) for n in self.native_objects})
            row = dict(elapsed_s=(i + 1) * self.physics_dt)
            for label in self.native_objects:
                points = np.asarray([s[label]['position_m'] for s in samples[-50:]])
                rotations = Rotation.from_quat(np.roll([s[label]['quaternion_wxyz'] for s in samples[-50:]], -1, axis=1))
                row[label] = dict(max_speed_m_s=float(np.linalg.norm(np.diff(points, axis=0), axis=1).max() / (self.physics_dt * 5)), max_angular_speed_rad_s=float((rotations[1:] * rotations[:-1].inv()).magnitude().max() / (self.physics_dt * 5)), max_position_drift_m=float(np.linalg.norm(points - points[0], axis=1).max()))
            try:
                metrics = check_stability(candidate)
            except ValueError as exc:
                last_error = str(exc)
                row.update(passed=False, error=last_error)
                checks.append(row)
                self.result['settling_checks'] = checks
                if getattr(self, 'args', None) is not None:
                    (self.args.output_dir / 'settling_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
                continue
            row['passed'] = True
            checks.append(row)
            self.result['settling_checks'] = checks
            self.result.update(stability_samples=samples[-50:], settling_wait_s=(i + 1) * self.physics_dt, settling_metrics=metrics)
            return
        self.result['stability_samples'] = samples[-50:]
        self.result['final_states'] = {n: self.state(n) for n in self.native_objects}
        raise RuntimeError(f'Stack did not settle within {timeout:g} seconds: ' + str(last_error))

    def run(self):
        self.setup_video()
        for _ in range(round(0.5 / self.physics_dt)):
            self.step()
        self.result['initial_states'] = {n: self.state(n) for n in self.native_objects}
        from audit_intersections import validate_live_initial_scene
        self.result['layout_intersection_check'] = validate_live_initial_scene(self)
        self.curobo_backend = Backend(self)
        if self.args.smoke:
            arm = self.arms[0]
            q = arm.robot.get_joint_positions()[arm.arm].copy()
            goal = q.copy()
            goal[0] += 0.03
            self.follow(arm, self.curobo_backend.plan_joints(0, q, goal, 'smoke_out'), 'smoke_out', OPEN)
            q = arm.robot.get_joint_positions()[arm.arm].copy()
            self.follow(arm, self.curobo_backend.plan_joints(0, q, self.parking[0], 'smoke_return'), 'smoke_return', OPEN)
            self.result.update(smoke_passed=True, expert_collection_skipped=True)
            return
        support = 'block_0'
        for label in ('block_1', 'block_2'):
            (p, _) = self.pose(support)
            destination = p + [0, 0, (self.dimensions[support][2] + self.dimensions[label][2]) / 2 + self.release_clearance_m]
            (arm, r, source, first) = self.choose_route(label, destination)
            arm.target = label
            self.follow(arm, first, 'approach', OPEN)
            self.follow(arm, self.plan(arm, source, r, 'grasp'), 'grasp', OPEN)
            arm.mark('close_gripper')
            self.hold(arm, CLOSED, 0.45)
            self.follow(arm, self.plan(arm, source + [0, 0, 0.11], r, 'lift', label), 'lift', CLOSED)
            (actual, object_rotation) = self.pose(label)
            if actual[2] - self.result['initial_states'][label]['position_m'][2] < 0.05:
                raise RuntimeError(f'{label}: physical lift failed')
            (ep, er) = arm.pose()
            offset = er.T @ (actual - ep)
            self.payload = (offset, er.T @ object_rotation)
            self.move_above(arm, destination - r @ offset + r @ TCP, r, 'transfer', label)
            self.place_measured(arm, label, support, r)
            self.release_block(arm)
            arm.target = None
            (ep, er) = arm.pose()
            self.move_above(arm, ep + er @ TCP, r, 'retreat')
            q = arm.robot.get_joint_positions()[arm.arm].copy()
            self.follow(arm, self.curobo_backend.plan_joints(arm.index, q, self.parking[arm.index], 'return_to_origin'), 'return_to_origin', OPEN)
            support = label
        self.collect_stability()
        rm = self.native_env.reward_manager
        threshold = self.native_env._stacked_xy_thresholds()
        stacked = float(rm.func_parser.is_stacked(dict(env_idx=0, label_list=['block_0', 'block_1', 'block_2'], xy_threshold=threshold, z_threshold=None, in_order=False)))
        origin = float(rm.func_parser.all_robot_back_to_origin(dict(env_idx=0, pos_threshold=0.15, rot_threshold=20)))
        self.result.update(official_reward=dict(is_stacked=stacked, all_robot_back_to_origin=origin), final_states={n: self.state(n) for n in self.native_objects}, success=stacked == 1 and origin == 1)
        self.result['final_arm_checks'] = [dict(arm=a.index, minimum_finger_opening_m=float(a.robot.get_joint_positions()[a.grip].min()), maximum_home_error_rad=float(np.max(np.abs(a.robot.get_joint_positions()[a.arm] - self.parking[a.index])))) for a in self.arms]
        if not self.result['success']:
            raise RuntimeError('Official stack/origin success condition failed')

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.close_recording()
        finally:
            if self.native_env is not None:
                self.native_env.close()
