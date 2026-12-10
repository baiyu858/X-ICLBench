"""Native stack_bowls, shared five-camera recording and cuRobo motor execution."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
from collections import deque
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.native_recording import NativeRecording
from core.common.native_x5 import NativeJointView, NativeX5Arm, numpy_value
from core.common.native_curobo import NativeCuroboBackend
from core.common.curobo_planning import quaternion
from core.common.motion_quality import bounded_robot, check_path, timed_path
from .scene import local_asset_loading, payload_envelope, LABELS
from .policy import TCP, OPEN, CLOSED, HOLD, bowl_side_grasp, evaluate_stack, separated_convex_vertices
from .timing import WAITS, MINIMUM_SECONDS, phase_timing, payload_timed_path, payload_limits

class Backend(NativeCuroboBackend):

    def initialize_motion_scene(self):
        original = self.planner.robot_cfg
        limited = copy.deepcopy(original)
        config = limited['robot_cfg']['kinematics']
        output = self.env.args.output_dir / 'bounded_x5.urdf'
        self.route_bounds = bounded_robot(config['urdf_path'], output, joint_speed=self.env.motion_limits['joint_speed'])
        config['urdf_path'] = str(output)
        try:
            self.planner.robot_cfg = limited
            super().initialize_motion_scene()
        finally:
            self.planner.robot_cfg = original

    def scene(self, index, carried, phase=None):
        self.index = index
        return super().scene(index, carried, phase)

    def planning_bounds(self, name, low, high):
        if name in self.env.native_objects:
            (p, r) = self.env.pose(name)
            half = np.abs(r) @ np.array([0.075, 0.075, 0.03])
            return (p - half, p + half)
        if name.startswith('other_arm/'):
            from pxr import UsdGeom, Usd
            import itertools
            link = name.split('/', 1)[1]
            other = 1 - self.index
            key = self.env.manager.robot_key[other]
            anchor = link if link in key.body_names else 'link6'
            path = self.env.arms[other].root_path + '/' + anchor
            old = np.array(UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            raw = self.env.manager.get_link_pose(self.env.manager.robot_list[other], anchor, env_idx_list=[0], is_relative=False)[0]
            actual = np.eye(4)
            actual[:3, 3] = raw[:3]
            actual[:3, :3] = Rotation.from_quat(np.roll(raw[3:], -1)).as_matrix()
            corners = np.array(list(itertools.product(*zip(low, high))))
            moved = (actual @ np.linalg.inv(old) @ np.c_[corners, np.ones(8)].T).T[:, :3]
            return (moved.min(0), moved.max(0))
        return (low, high)

    def exclude_obstacle(self, name, carried, phase):
        if name == carried:
            return True
        return name in self.env.stack_labels and phase in ('lower_stack_contact', 'release_retreat')

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        try:
            return self._checked_pose(index, current, position, orientation, phase, carried)
        except RuntimeError as original:
            if any((s in str(original).lower() for s in ('cuda error', 'out of memory', 'device-side', 'illegal memory'))):
                raise
            if phase == 'lift_clear' and carried:
                start_tf = self.env.arms[index].kine.fk(current)
                start_rotation = Rotation.from_matrix(start_tf[:3, :3])
                delta = Rotation.from_matrix(orientation @ start_tf[:3, :3].T).as_rotvec()
                q = np.asarray(current).copy()
                segments = []
                try:
                    for fraction in (0.25, 0.5, 0.75, 1.0):
                        target = start_tf[:3, 3] + fraction * (np.asarray(position) - start_tf[:3, 3])
                        attitude = Rotation.from_rotvec(fraction * delta).as_matrix() @ start_rotation.as_matrix()
                        segment = self._checked_pose(index, q, target, attitude, phase, carried)
                        segments.append(segment)
                        q = segment[-1]
                    combined = np.concatenate(segments)
                    check_path(combined, self.env.arms[index].kine, self.route_bounds, phase)
                    self.env.result.setdefault('lift_recoveries', []).append(dict(arm=index, carried=carried, passed=True))
                    return combined
                except RuntimeError as exc:
                    if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'device-side', 'illegal memory'))):
                        raise
                    raise RuntimeError(f'{original}; staged lift failed: {exc}') from original
            if phase != 'transfer_above_stack' or not carried:
                raise
            start_tf = self.env.arms[index].kine.fk(current)
            errors = []
            direction = np.asarray(position)[:2] - start_tf[:2, 3]
            length = np.linalg.norm(direction)
            lateral = np.array([-direction[1], direction[0]]) / max(length, 1e-09)
            for (clearance, side) in ((0.04, 0.0), (0.08, 0.0), (0.04, 0.06), (0.04, -0.06)):
                try:
                    high = max(start_tf[2, 3], float(position[2])) + clearance
                    first = start_tf[:3, 3].copy()
                    first[2] = high
                    last = np.asarray(position, float).copy()
                    last[2] = high
                    first[:2] += side * lateral
                    last[:2] += side * lateral
                    q = np.asarray(current).copy()
                    segments = []
                    for (target, attitude) in ((first, start_tf[:3, :3]), (last, orientation), (position, orientation)):
                        segment = self._checked_pose(index, q, target, attitude, phase, carried)
                        segments.append(segment)
                        q = segment[-1]
                    combined = np.concatenate(segments)
                    check_path(combined, self.env.arms[index].kine, self.route_bounds, phase)
                    self.env.result.setdefault('transfer_recoveries', []).append(dict(arm=index, carried=carried, clearance_m=clearance, lateral_m=side, passed=True))
                    return combined
                except RuntimeError as exc:
                    if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'device-side', 'illegal memory'))):
                        raise
                    errors.append(str(exc))
            self.env.result.setdefault('transfer_recoveries', []).append(dict(arm=index, carried=carried, passed=False, errors=errors))
            raise RuntimeError(f'{original}; elevated transfer alternatives failed: {errors}') from original

    def _checked_pose(self, index, current, position, orientation, phase, carried=None):
        path = super().plan_pose(index, current, position, orientation, phase, carried)
        check_path(path, self.env.arms[index].kine, self.route_bounds, phase)
        if carried and carried in self.env.payload_offsets and (self.env.arms[index].gripper_target == HOLD):
            offset = self.env.payload_offsets[carried]
            for (waypoint_index, q) in enumerate(path):
                tf = self.env.arms[index].kine.fk(q)
                center = tf[:3, 3] + tf[:3, :3] @ offset
                rotation = tf[:3, :3] @ self.env.payload_rotations[carried]
                envelopes = getattr(self.env, 'bowl_collision_vertices', {})
                vertices = envelopes.get(carried, self.env.payload_vertices) @ rotation.T + center
                (low, high) = (vertices.min(0), vertices.max(0))
                if low[2] < 0.763:
                    raise RuntimeError(f'{phase}: payload would intersect table')
                for (name, obj) in self.env.native_objects.items():
                    if self.exclude_obstacle(name, carried, phase):
                        continue
                    (p, r) = self.env.pose(name)
                    h = np.abs(r) @ np.array([0.075, 0.075, 0.03])
                    if np.all(np.minimum(high, p + h) - np.maximum(low, p - h) > 0.002):
                        if name in envelopes:
                            other_vertices = envelopes[name] @ r.T + p
                            axes = np.vstack((center - p, rotation.T, r.T))
                            if separated_convex_vertices(vertices, other_vertices, axes):
                                self.env.result['payload_mesh_separations'] = self.env.result.get('payload_mesh_separations', 0) + 1
                                continue
                        axis = center[:2] - p[:2]
                        distance = np.linalg.norm(axis)
                        if distance > 0.001:
                            axis /= distance
                            local_axis = r.T @ np.r_[axis, 0.0]
                            support = 0.075 * np.linalg.norm(local_axis[:2]) + 0.03 * abs(local_axis[2])
                            if np.min((vertices[:, :2] - p[:2]) @ axis) > support + 0.002:
                                continue
                        diagnostic = dict(phase=phase, carried=carried, obstacle=name, waypoint_index=waypoint_index, joints_rad=np.asarray(q).tolist(), payload_center_m=center.tolist(), payload_low_m=low.tolist(), payload_high_m=high.tolist(), obstacle_center_m=p.tolist(), obstacle_low_m=(p - h).tolist(), obstacle_high_m=(p + h).tolist(), overlap_m=(np.minimum(high, p + h) - np.maximum(low, p - h)).tolist())
                        self.env.result.setdefault('payload_collision_rejections', []).append(diagnostic)
                        with (self.env.args.output_dir / 'payload_collision_rejections.jsonl').open('a') as stream:
                            stream.write(json.dumps(diagnostic) + '\n')
                        raise RuntimeError(f'{phase}: payload box intersects {name} at waypoint {waypoint_index}')
        return path

    def plan_joints(self, index, current, goal, phase):
        return check_path(super().plan_joints(index, current, goal, phase), self.env.arms[index].kine, self.route_bounds, phase)

class Episode(NativeRecording):

    def __init__(self, args, app, result, layout, metadata):
        (self.args, self.repo, self.result) = (args, args.robodojo_root, result)
        self.native_env = self.stream = self.recorder = self.video_index = self.depth_writer = None
        self.step_count = self.frame_count = 0
        self._closed = False
        self.task_roles = metadata.get('task_roles', dict(receiver_label='bowl1', moved_labels=['bowl0', 'bowl2']))
        self.stack_labels = {self.task_roles['receiver_label']}
        result['task_roles'] = self.task_roles
        self.payload_offsets = {}
        self.payload_rotations = {}
        self.lifted = []
        self.motion_limits = dict(joint_speed=args.joint_speed, ee_speed=args.ee_speed)
        self.waits = WAITS[args.motion_profile]
        result['motion_profile'] = dict(name=args.motion_profile, minimum_stage_seconds=MINIMUM_SECONDS if args.motion_profile == 'fast' else {'all': 2.0}, waits_s=self.waits, path_policy='retain_curobo_optimized_waypoints_and_velocity_limits')
        result['motion_profile']['held_bowl_limits'] = payload_limits(args.motion_profile, **self.motion_limits)
        result['recovery_mode'] = bool(args.recovery_mode)
        self.history = deque()
        sys.path.insert(0, str(self.repo))
        try:
            from omegaconf import OmegaConf
            from core.common.official_environment import load_official_config, CLEAN_TABLE_COLOR_RGB
            from core.common.official_scene import create_official_scene
            from core.common.render_sync import configure_render_sync, render_sync_diagnostics
            cfg = load_official_config(self.repo, 'stack_bowls', args.render_gpu, args.seed, capture_depth=True)
            configure_render_sync(cfg)
            from task.RoboDojo.tasks.stack_bowls import stack_bowls

            class ICL062Task(stack_bowls):

                def run_reward(self):
                    return None
            with local_asset_loading(metadata['assets']) as loaded:
                (self.native_env, cfg, visuals) = create_official_scene(self.repo, 'stack_bowls', args.render_gpu, args.seed, app, layout, native_config=cfg, task_factory=ICL062Task, capture_depth=True)
            if {r['label'] for r in loaded} != set(LABELS):
                raise RuntimeError('Native loader missed one of the three approved USD assets')
            if getattr(args, 'hard', False):
                from .hard import apply_scene, audit_native_contract
                visuals = apply_scene(self.native_env, layout, args, visuals)
                audit = audit_native_contract(self.native_env, layout, visuals['hard_scene'])
                self.result['shared_runtime_contract_validation'] = audit
                (args.output_dir / 'shared_runtime_contract_validation.json').write_text(json.dumps(audit, indent=2) + '\n')
                self.result.update(hard_scene=visuals['hard_scene'], dataset_split='hard', hard_partition=metadata['hard_partition'], hard_episode_index=args.hard_episode_index)
                metadata.update(hard_scene_manifest='hard_scene.json', applied_table=visuals['hard_scene']['table'])
                (args.output_dir / 'scene_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
            elif tuple(visuals['color_rgb']) != tuple(CLEAN_TABLE_COLOR_RGB):
                raise RuntimeError('Shared fixed clean table color missing')
            self.manager = self.native_env.robot_manager
            self.manager.set_origin_endpose()
            self.manager.set_robot_init_state()
            self.native_env.reward_manager.init_state()
            self.physics_dt = float(cfg.sim.dt)
            self.stage = self.native_env.scene_manager.stage
            self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
            self.robots = [NativeJointView(k) for k in self.manager.robot_key]
            self.pending_controls = {}
            self.native_objects = {str(o.instance_config['label']): o for o in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()}
            if set(self.native_objects) != set(LABELS):
                raise RuntimeError('Expected exactly three rigid bowls')
            self.bowl_collision_vertices = {label: payload_envelope(asset) for (label, asset) in metadata['assets'].items() if label in LABELS}
            self.payload_vertices = self.bowl_collision_vertices['bowl0']
            (args.output_dir / 'payload_envelope.json').write_text(json.dumps(dict(method='convex_hull_support_vertices_of_approved_collision_mesh', vertices_m=self.payload_vertices.tolist()), indent=2) + '\n')
            self.arms = [NativeX5Arm(self, i) for i in range(2)]
            from .contacts import configure_pads, configure_bowls
            configure_bowls(self)
            configure_pads(self)
            self.parking = [a.robot.get_joint_positions()[a.arm].copy() for a in self.arms]
            for a in self.arms:
                a.robot.key.write_joint_stiffness_to_sim(23000.0, joint_ids=a.grip)
                a.robot.key.write_joint_damping_to_sim(316.0, joint_ids=a.grip)
                a.gripper_target = OPEN
                a.command(self.parking[a.index], OPEN)
            from pxr import UsdGeom, Usd
            extents = {}
            for (label, obj) in self.native_objects.items():
                box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(self.stage.GetPrimAtPath(obj.prim_path)).ComputeAlignedRange()
                size = np.array(box.GetSize())
                if not np.allclose(size, [0.15, 0.15, 0.06], atol=0.001):
                    raise RuntimeError(f'Native loader changed approved dimensions for {label}: {size}')
                extents[label] = size.tolist()
            self.result.update(environment='official', task='ICL062_stack_bowls', physics_dt_s=self.physics_dt, state_hz=1 / self.physics_dt, video_fps=30, visual_overrides=visuals, scene_profile=visuals['scene_interface'], camera_profile=visuals['camera_profile'], robot_configs=self.configs, render_sync=render_sync_diagnostics(self.native_env), loaded_asset_overrides=loaded, actual_asset_extents_m=extents, motion_limits=self.motion_limits, grasp_mode='parallel_outer_side_rim_pinch_then_sequential_stack', finger_holding_gains=dict(stiffness_n_m=23000.0, damping_n_s_m=316.0, effort_limit_policy='official_unchanged'), planner_backend='curobo', object_pose_commands_after_reset=0, grasp_attachment_constraints=0)
            (args.output_dir / 'official_scene.json').write_text(json.dumps({'config': OmegaConf.to_container(cfg, resolve=True), 'visuals': visuals}, indent=2) + '\n')
            self.open_recording()
        except BaseException:
            self.close()
            raise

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
        if getattr(self.args, 'hard', False) and (not self.args.scene_check) and (not self.args.planning_check) and (self.step_count * self.physics_dt > 24.0):
            raise RuntimeError('Hard trajectory exceeded clean fast 24-second data duration limit')
        self.capture_after_step()
        for arm in self.arms:
            label = arm.target
            if label in self.payload_offsets and arm.gripper_target == HOLD:
                (p, r) = arm.pose()
                (actual, _) = self.pose(label)
                drift = float(np.linalg.norm(actual - (p + r @ self.payload_offsets[label])))
                self.result['max_payload_drift_m'] = max(self.result.get('max_payload_drift_m', 0.0), drift)
                if drift > 0.02:
                    self.result['grip_failure_diagnostics'] = dict(label=label, phase=arm.phase, step=self.step_count, drift_m=drift, gripper_target_m=arm.gripper_target, joints_rad=np.asarray(arm.robot.get_joint_positions()).tolist(), joint_velocities_rad_s=np.asarray(arm.robot.get_joint_velocities()).tolist())
                    raise RuntimeError(f'{label}: physical expanding grip slipped {drift:.4f} m')
        self.history.append({label: self.state(label) for label in LABELS})
        while len(self.history) > round(1 / self.physics_dt) + 1:
            self.history.popleft()

    def wait(self, seconds):
        for _ in range(max(1, round(seconds / self.physics_dt))):
            self.step()

    def follow(self, arm, path, phase):
        arm.mark(phase)
        start = self.step_count
        (seconds, limits) = phase_timing(self.args.motion_profile, phase, **self.motion_limits)
        if self.args.recovery_mode and phase in ('lower_stack_contact', 'release_retreat'):
            seconds = max(seconds, 0.95 if phase == 'lower_stack_contact' else 0.65)
            limits = dict(limits, ee_speed=min(limits['ee_speed'], 0.08 if phase == 'lower_stack_contact' else 0.14))
        held = arm.target in self.payload_offsets and arm.gripper_target == HOLD and (self.args.motion_profile == 'conservative')
        retimer = payload_timed_path if held else timed_path
        if held:
            limits = payload_limits(self.args.motion_profile, **limits)
        for q in retimer(path, arm.kine, self.physics_dt, round(seconds / self.physics_dt), **limits):
            arm.command(q, arm.gripper_target)
            self.step()
        settle_start = self.step_count
        if self.args.motion_profile == 'conservative':
            self.wait(0.15)
        else:
            stable = 0
            for _ in range(round(0.4 / self.physics_dt)):
                self.step()
                error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
                velocity = float(np.max(np.abs(arm.robot.get_joint_velocities()[arm.arm])))
                stable = stable + 1 if error < 0.006 and velocity < 0.04 else 0
                if self.step_count - settle_start >= round(0.02 / self.physics_dt) and stable >= 3:
                    break
            if error > 0.01 or velocity > 0.08:
                raise RuntimeError(f'{phase}: fast motion did not settle smoothly: {error} rad/{velocity} rad/s')
        error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
        self.result.setdefault('tracking_checks', []).append(dict(phase=phase, arm=arm.index, max_joint_error_rad=error, duration_s=(self.step_count - start) * self.physics_dt, settling_s=(self.step_count - settle_start) * self.physics_dt, limits=limits))
        if error > 0.04:
            raise RuntimeError(f'{phase}: motor tracking error {error:.4f} rad')

    def move(self, arm, tcp, rotation, phase, carried=None, path=None):
        goal = np.asarray(tcp) - rotation @ TCP
        if path is None:
            path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], goal, rotation, phase, carried)
        self.follow(arm, path, phase)
        (p, r) = arm.pose()
        error = float(np.linalg.norm(p - goal))
        angle = float(np.degrees(Rotation.from_matrix(rotation @ r.T).magnitude()))
        if error > 0.015 or angle > 10:
            raise RuntimeError(f'{phase}: measured pose tracking error {error}m/{angle}deg')

    def follow_pair(self, commands, phase):
        """Drive both independently planned cuRobo paths on the same physics clock."""
        from itertools import zip_longest
        streams = []
        (seconds, limits) = phase_timing(self.args.motion_profile, phase, **self.motion_limits)
        for (arm, path) in commands:
            arm.mark(phase)
            streams.append(iter(timed_path(path, arm.kine, self.physics_dt, round(seconds / self.physics_dt), **limits)))
        last = [arm.robot.get_joint_positions()[arm.arm].copy() for (arm, _) in commands]
        start = self.step_count
        for pair in zip_longest(*streams):
            for (i, (arm, _)) in enumerate(commands):
                if pair[i] is not None:
                    last[i] = pair[i]
                arm.command(last[i], arm.gripper_target)
            self.step()
        settle_start = self.step_count
        stable = 0
        for _ in range(round(0.4 / self.physics_dt)):
            self.step()
            converged = all((np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])) < 0.006 and np.max(np.abs(arm.robot.get_joint_velocities()[arm.arm])) < 0.04 for (arm, path) in commands))
            stable = stable + 1 if converged else 0
            if self.step_count - settle_start >= round(0.02 / self.physics_dt) and stable >= 3:
                break
        for (arm, path) in commands:
            error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
            velocity = float(np.max(np.abs(arm.robot.get_joint_velocities()[arm.arm])))
            self.result.setdefault('tracking_checks', []).append(dict(phase=phase, arm=arm.index, max_joint_error_rad=error, duration_s=(self.step_count - start) * self.physics_dt, settling_s=(self.step_count - settle_start) * self.physics_dt, limits=limits, parallel=True, final_joint_velocity_rad_s=velocity))
            if error > 0.04:
                raise RuntimeError(f'{phase}: arm {arm.index} tracking error {error:.4f} rad')
            if error > 0.01 or velocity > 0.08:
                raise RuntimeError(f'{phase}: arm {arm.index} did not settle: {error} rad/{velocity} rad/s')

    def move_pair(self, targets, phase):
        commands = []
        for (arm, tcp, r, label) in targets:
            goal = np.asarray(tcp) - r @ TCP
            path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], goal, r, phase, label)
            commands.append((arm, path))
        self.follow_pair(commands, phase)
        for (arm, tcp, r, _) in targets:
            (p, actual) = arm.pose()
            error = float(np.linalg.norm(p - (np.asarray(tcp) - r @ TCP)))
            angle = float(np.degrees(Rotation.from_matrix(r @ actual.T).magnitude()))
            if error > 0.015 or angle > 10:
                raise RuntimeError(f'{phase}: arm {arm.index} pose error {error:.4f}m/{angle:.1f}deg')

    def choose_grasp(self, label, allowed_indices=None):
        (center, _) = self.pose(label)
        attempts = self.result.setdefault('grasp_search', [])
        for index in sorted(range(2), key=lambda i: np.linalg.norm(center[:2] - self.arms[i].kine.base[:2, 3])):
            if allowed_indices is not None and index not in allowed_indices:
                continue
            arm = self.arms[index]
            angles = (-90, -45, -135, 0, 180, 45, 135, 90)
            preferred = getattr(self.args, f'rim_angle_arm{index}', None)
            if preferred is None:
                preferred = self.args.preferred_rim_angle
            if preferred is not None:
                angles = (preferred,) + tuple((a for a in angles if a != preferred))
            for angle in angles:
                (source, r, pregrasp) = bowl_side_grasp(center, angle, index)
                current = arm.robot.get_joint_positions()[arm.arm]
                record = dict(label=label, arm=index, rim_angle_deg=angle)
                attempts.append(record)
                try:
                    q = arm.kine.solve(pregrasp - r @ TCP, r, current)
                    contact_q = arm.kine.solve(source - r @ TCP, r, q)
                    lift_q = arm.kine.solve(source + [0, 0, 0.1] - r @ TCP, r, contact_q)
                    arm.kine.solve(source + [0, 0, 0.16] - r @ TCP, r, lift_q)
                    first = self.curobo_backend.plan_pose(index, current, pregrasp - r @ TCP, r, 'approach_above_rim')
                    self.curobo_backend.plan_pose(index, first[-1], source - r @ TCP, r, 'enter_bowl', label)
                except RuntimeError as exc:
                    message = str(exc)
                    if any((s in message.lower() for s in ('cuda error', 'out of memory', 'device-side', 'illegal memory'))):
                        raise
                    record.update(reachable=False, error=message)
                else:
                    record['reachable'] = True
                    return (arm, source, r, pregrasp, first)
                finally:
                    (self.args.output_dir / 'grasp_search.json').write_text(json.dumps(attempts, indent=2) + '\n')
        raise RuntimeError(f'{label}: no reachable cuRobo side-rim route')

    def pickup_pair(self, labels):
        """Pinch the outer rims and raise the two side bowls together."""
        ordered = sorted(labels, key=lambda label: self.pose(label)[0][0])
        picks = []
        for (index, label) in enumerate(ordered):
            (arm, source, r, pregrasp, first) = self.choose_grasp(label, {index})
            arm.target = label
            picks.append((arm, label, source, r, first))
        self.follow_pair([(arm, first) for (arm, _, _, _, first) in picks], 'approach_above_rim')
        self.move_pair([(arm, source, r, label) for (arm, label, source, r, _) in picks], 'enter_bowl')
        before = {label: self.pose(label)[0] for (_, label, _, _, _) in picks}
        for (arm, _, _, _, _) in picks:
            arm.gripper_target = HOLD
            arm.command(arm.commanded[arm.arm], HOLD)
        self.wait(self.waits['grasp'])
        from .contacts import diagnostics
        for (arm, label, _, _, _) in picks:
            diagnostics(self, arm, label, 'pinched_rim')
        self.move_pair([(arm, source + [0, 0, 0.1], r, label) for (arm, label, source, r, _) in picks], 'trial_lift')
        for (arm, label, _, _, _) in picks:
            diagnostics(self, arm, label, 'after_trial_lift')
            (lifted, bowl_r) = self.pose(label)
            rise = float(lifted[2] - before[label][2])
            self.result.setdefault('physical_grasps', []).append(dict(label=label, rise_m=rise))
            if rise < 0.015:
                raise RuntimeError(f'{label}: side-rim pinch failed; rise {rise:.4f}m')
            self.lifted.append(label)
            (tool_p, tool_r) = arm.pose()
            self.payload_offsets[label] = tool_r.T @ (lifted - tool_p)
            self.payload_rotations[label] = tool_r.T @ bowl_r
        targets = []
        for (arm, label, _, _, _) in picks:
            (p, r) = arm.pose()
            targets.append((arm, p + r @ TCP + [0, 0, 0.06], r, label))
        self.move_pair(targets, 'lift_clear')
        self.result['parallel_pickup_verified'] = True

    def preflight_stack_order(self, labels):
        """Check the first descent while the other bowl is still held aside.

        This detects collisions with that bowl before either arm starts its
        stacking motion, so the opposite order can be tried without rollback.
        """
        errors = []
        for order in (list(labels), list(reversed(labels))):
            label = order[0]
            arm = next((a for a in self.arms if a.target == label))
            (_, targets) = self.stack_targets(label, prelifted=True)
            q = arm.robot.get_joint_positions()[arm.arm]
            try:
                for (tcp, r, phase) in targets:
                    path = self.curobo_backend.plan_pose(arm.index, q, tcp - r @ TCP, r, phase, label)
                    q = path[-1]
            except RuntimeError as exc:
                message = str(exc)
                if any((s in message.lower() for s in ('cuda error', 'out of memory', 'device-side', 'illegal memory'))):
                    raise
                errors.append(dict(order=order, error=message))
            else:
                self.result['stack_order_preflight'] = dict(order=order, rejected=errors)
                return order
        self.result['stack_order_preflight'] = dict(rejected=errors)
        raise RuntimeError(f'Neither stack order has a checked first descent: {errors}')

    def stack_targets(self, label, prelifted):
        (lifted, bowl_r) = self.pose(label)
        stack_positions = [self.pose(k)[0] for k in self.stack_labels]
        base = min(stack_positions, key=lambda p: p[2])
        top = max((p[2] for p in stack_positions))
        destination = np.array([base[0], base[1], top + 0.0215])
        high = max(top + 0.1, lifted[2] + (0.02 if prelifted else 0.06))
        yaw = np.arctan2(bowl_r[1, 0], bowl_r[0, 0])
        upright = Rotation.from_euler('z', yaw).as_matrix()
        r = upright @ self.payload_rotations[label].T
        relative = r @ self.payload_offsets[label]

        def object_tcp(center):
            return np.asarray(center) - relative + r @ TCP
        targets = [(object_tcp([lifted[0], lifted[1], high]), r, 'lift_clear'), (object_tcp([base[0], base[1], high]), r, 'transfer_above_stack'), (object_tcp(destination), r, 'lower_stack_contact')]
        return (object_tcp(destination + [0, 0, 0.12]), targets)

    def stack_one(self, label, prelifted=False):
        if prelifted:
            arm = next((a for a in self.arms if a.target == label))
            (lifted, bowl_r) = self.pose(label)
        else:
            (arm, source, r, pregrasp, first) = self.choose_grasp(label)
        arm.target = label
        if not prelifted:
            self.move(arm, pregrasp, r, 'approach_above_rim', path=first)
            arm.gripper_target = OPEN
            self.move(arm, source, r, 'enter_bowl', label)
            arm.gripper_target = HOLD
            arm.command(arm.commanded[arm.arm], HOLD)
            self.wait(self.waits['grasp'])
            from .contacts import diagnostics
            diagnostics(self, arm, label, 'pinched_rim')
            (before, _) = self.pose(label)
            self.move(arm, source + [0, 0, 0.1], r, 'trial_lift', label)
            diagnostics(self, arm, label, 'after_trial_lift')
            (lifted, bowl_r) = self.pose(label)
            rise = float(lifted[2] - before[2])
            self.result.setdefault('physical_grasps', []).append(dict(label=label, rise_m=rise))
            if rise < 0.015:
                raise RuntimeError(f'{label}: rim pinch failed; rise {rise:.4f}m')
            self.lifted.append(label)
            (tool_p, tool_r) = arm.pose()
            self.payload_offsets[label] = tool_r.T @ (lifted - tool_p)
            self.payload_rotations[label] = tool_r.T @ bowl_r
        (retreat, targets) = self.stack_targets(label, prelifted)
        for (tcp, r, phase) in targets:
            self.move(arm, tcp, r, phase, label)
        if self.args.recovery_mode:
            self.wait(0.15)
        arm.gripper_target = OPEN
        arm.command(arm.commanded[arm.arm], OPEN)
        self.wait(max(self.waits['release'], 0.45) if self.args.recovery_mode else self.waits['release'])
        self.move(arm, retreat, r, 'release_retreat', label)
        arm.target = None
        self.stack_labels.add(label)
        arm.gripper_target = OPEN
        path = self.curobo_backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], self.parking[arm.index], 'return_to_origin')
        self.follow(arm, path, 'return_to_origin')
        self.wait(self.waits['after_park'])

    def run(self):
        self.setup_video()
        self.wait(self.waits['initial'])
        if self.args.scene_check or self.args.stack_check:
            self.wait(2)
            self.result.update(diagnostic_passed=True, expert_collection_skipped=True)
            if self.args.stack_check:
                check = evaluate_stack(list(self.history), dt=self.physics_dt, released=True, parked=True, require_lifts=False)
                self.result['gravity_nesting_check'] = check
                self.result['diagnostic_passed'] = check['success']
            return
        self.curobo_backend = Backend(self)
        if self.args.planning_check:
            self.choose_grasp('bowl0')
            self.result.update(planning_check_passed=True, expert_collection_skipped=True)
            return
        self.pickup_pair(self.task_roles['moved_labels'])
        labels = list(self.task_roles['moved_labels'])
        if self.args.recovery_mode:
            base = self.pose(self.task_roles['receiver_label'])[0]
            labels.sort(key=lambda label: np.linalg.norm(self.pose(label)[0][:2] - base[:2]))
            if self.args.reverse_stack_order:
                labels.reverse()
            self.result['stack_order'] = labels
        labels = self.preflight_stack_order(labels)
        self.result['stack_order'] = labels
        for label in labels:
            self.stack_one(label, prelifted=True)
        checks = {}
        for tick in range(round(12 / self.physics_dt)):
            self.step()
            if tick % max(1, round(0.25 / self.physics_dt)):
                continue
            released = all((np.min(a.robot.get_joint_positions()[a.grip]) > 0.04 for a in self.arms))
            parked = all((np.max(np.abs(a.robot.get_joint_positions()[a.arm] - self.parking[a.index])) < 0.05 for a in self.arms))
            checks = evaluate_stack(list(self.history), dt=self.physics_dt, released=released, parked=parked, lifted_labels=self.lifted, required_lift_labels=self.task_roles['moved_labels'])
            (self.args.output_dir / 'settling_report.json').write_text(json.dumps(checks, indent=2) + '\n')
            if checks['success']:
                break
        self.result.update(success=checks['success'], success_contract=checks)
        if not checks['success']:
            self.result['failure_reasons'].append('Measured stable-stack contract failed')

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.close_recording(getattr(getattr(self, 'curobo_backend', None), 'route_bounds', None))
            if self.frame_count:
                frames = [_public_loads(line) for line in (self.args.output_dir / 'video_frames.jsonl').read_text().splitlines()]
                times = np.array([r['time_s'] for r in frames])
                if np.any(np.diff(times) <= 0) or not np.allclose(times, np.arange(len(times)) / 30, atol=self.physics_dt + 1e-08):
                    raise RuntimeError('Duplicate/nonuniform camera timeline; expected 30 FPS on the physics grid')
                self.result['camera_timeline_validation'] = dict(passed=True, strictly_increasing=True, maximum_sampling_jitter_s=float(np.max(np.abs(times - np.arange(len(times)) / 30))))
        finally:
            if self.native_env is not None:
                try:
                    self.native_env.close()
                finally:
                    if getattr(self.args, 'hard', False) and hasattr(self.native_env, '_shared_hard_layer'):
                        del self.native_env._shared_hard_layer
