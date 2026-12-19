"""Physical six-piece human tower; continuous cuRobo pickup/place, no attachments."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from collections import deque
from contextlib import contextmanager, ExitStack
import copy, json, itertools, math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from run_runtime_check import Episode as RuntimeEpisode
from core.common.native_curobo import NativeCuroboBackend
from core.common.motion_quality import bounded_robot, timed_path, check_path
from core.common.x5_grasp_geometry import load_x5_gripper
from core.common.asset_paths import asset_root
from tower_policy import LABELS, LAYERS, SUPPORTS, LIMITS, CONTACT_LIMITS, CARRY_LIMITS, PROFILE, plan_targets, evaluate_structure, pose_motion_states, evaluate_stability_window, TABLE_Z
from tower_policy import COMPACT_LIMITS, MAX_DATA_SECONDS, execution_limits
from tower_collision import oriented_box_separation
from tower_diagnostics import record_failure, release_recovery_allowed, collision_error
from arch_edge_grasp import edge_offsets
TCP = np.array([0.151, 0, -0.000244])

class RetryableGraspFailure(RuntimeError):
    pass

class PlanningFailure(RuntimeError):

    def __init__(self, message, arm=None, phase=None):
        super().__init__(message)
        self.arm = arm
        self.phase = phase

def device_failure(error):
    return any((k in str(error).lower() for k in ('cuda error', 'out of memory', 'illegal memory', 'device-side')))

def grasp_rank(preferences, arm_index, descriptor):
    candidate = dict(descriptor, arm=arm_index)
    for rank, old in enumerate(preferences):
        if bool(old.get('direct_turnover')) != bool(descriptor.get('direct_turnover')):
            continue
        if all(abs(float(candidate.get(key, 0.0)) - float(value)) < 1e-6 for key, value in old.items()):
            return rank
    return len(preferences)

def task_grasp_rank(label, preferences, arm_index, descriptor):
    rank = grasp_rank(preferences, arm_index, descriptor)
    if label == 'support_b':
        rank += 100 if arm_index == 0 else 0
    return rank

def handoff_approach_angles(label):
    return (90.0, 95.0, 85.0) if label.startswith('arch_') else (35.0, 45.0)

def handoff_staggers(label):
    return (0.0,) if label.startswith('arch_') else (0.0, 0.008, 0.016)

def receiver_handoff_clearance(target, height=0.06):
    return np.asarray(target, dtype=float) + [0.0, 0.0, height]

def handoff_stage_fractions():
    return (0.33, 0.66, 1.0)

def handoff_orientation_fractions():
    return tuple((i / 10 for i in range(1, 11)))

class Backend(NativeCuroboBackend):

    def __init__(self, episode):
        from tower_collision import NativeColliderCovers, NativeSelfCollision
        self.covers = NativeColliderCovers(episode)
        self.plan_grip = {}
        super().__init__(episode)
        self.self_collision = NativeSelfCollision(episode, self.covers.urdf)

    def scene(self, index, carried, phase=None):
        model = super().scene(index, carried, phase)
        from core.common.curobo_planning import quaternion
        base = self.env.arms[index].kine.base
        for (key, item) in self.env.result['native_collision_proxies'][str(index)].items():
            name = item['object']
            if name not in self.env.native_objects:
                continue
            (p, r) = self.env.pose(name)
            center = base[:3, :3].T @ (p - base[:3, 3])
            if self.exclude_obstacle(name, carried, phase):
                center = np.array([100.0, 100.0, 100.0])
            model['cuboid'][key] = {'dims': self.env.dimensions[name].tolist(), 'pose': center.tolist() + quaternion(base[:3, :3].T @ r)}
            item['task_proxy'] = 'measured oriented fixed-asset enclosing box'
        self.cover_boxes = self.covers.apply(model, index)
        return model

    def initialize_motion_scene(self):
        original = self.planner.robot_cfg
        cfg = copy.deepcopy(original)
        kin = cfg['robot_cfg']['kinematics']
        path = self.env.args.output_dir / 'bounded_x5.urdf'
        self.route_bounds = bounded_robot(kin['urdf_path'], path, joint_speed=self.env.motion_limits['joint_speed'])
        tree = ET.parse(path)
        limit = tree.getroot().find("joint[@name='joint4']/limit")
        limit.set('lower', '-2.05')
        limit.set('upper', '2.80')
        limit5 = tree.getroot().find("joint[@name='joint5']/limit")
        limit5.set('lower', '-1.45')
        limit5.set('upper', '1.90')
        limit1 = tree.getroot().find("joint[@name='joint1']/limit")
        limit1.set('lower', '-3.60')
        limit1.set('upper', '3.60')
        tree.write(path, encoding='utf-8', xml_declaration=True)
        self.route_bounds[0] = [-3.6, 3.6]
        self.route_bounds[3] = [-2.05, 2.8]
        self.route_bounds[4] = [-1.45, 1.9]
        kin['urdf_path'] = str(path)
        self.env.result['wrist_safe_envelope'] = {'joint4_rad': [-2.05, 2.8], 'joint5_rad': [-1.45, 1.9], 'joint1_rad': [-3.6, 3.6], 'reason': 'user-authorized diagnostic relaxation; native mesh self collision remains enabled', 'evidence': 'reports/native_wrist_self_contact.json'}
        try:
            self.planner.robot_cfg = cfg
            super().initialize_motion_scene()
        finally:
            self.planner.robot_cfg = original

    def exclude_obstacle(self, name, carried, phase):
        phase = phase or ''
        active = getattr(self.env, 'active_label', None)
        if phase.startswith('handoff_donor_retreat') and name in (active, carried):
            return False
        if name == active or name == carried:
            return True
        return bool(active and name in SUPPORTS[active] and phase.startswith(('seat', 'release', 'placement_correction')))

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        try:
            with self.release_goal_precision(phase):
                return self._checked_plan_pose(index, current, position, orientation, phase, carried)
        except RuntimeError as exc:
            self._pose_cache = []
            record_failure(self.env, exc, phase=phase, label=carried or getattr(self.env, 'active_label', None), arm=index, start_joints_rad=np.asarray(current).tolist(), goal_position_m=np.asarray(position).tolist(), goal_rotation=np.asarray(orientation).tolist())
            if device_failure(exc):
                raise
            raise PlanningFailure(str(exc), index, phase) from exc

    @contextmanager
    def release_goal_precision(self, phase):
        if phase != 'seat_realign_release':
            yield
            return
        planner = self.planner.motion_planner
        configs = [planner.ik_solver.config, planner.trajopt_solver.config]
        previous = [(cfg.position_tolerance, cfg.orientation_tolerance) for cfg in configs]
        self._pose_cache = []
        try:
            for cfg in configs:
                cfg.position_tolerance = min(cfg.position_tolerance, 0.0005)
                cfg.orientation_tolerance = min(cfg.orientation_tolerance, 0.01)
            self.env.result['release_alignment_planning_precision'] = {'position_m': 0.0005, 'orientation_rad': 0.01, 'scope': 'seat_realign_release only; defaults restored after each solve'}
            yield
        finally:
            for (cfg, (position, orientation)) in zip(configs, previous):
                cfg.position_tolerance = position
                cfg.orientation_tolerance = orientation
            self._pose_cache = []

    def _checked_plan_pose(self, index, current, position, orientation, phase, carried=None):
        mode = 'rotation' if phase in ('handoff_donor_retreat_translate', 'handoff_donor_retreat_lower') else 'free' if phase == 'handoff_receiver_stage_free' else 'position' if phase == 'handoff_receiver_orient' else 'slide' if phase == 'handoff_receiver_slide' else 'rotation' if phase in ('handoff_receiver_approach', 'grasp_handoff_contact', 'handoff_donor_clear') else 'free'
        if mode == 'free' and carried in self.env.payload:
            start = self.env.arms[index].kine.fk(current)
            delta = np.asarray(position) - start[:3, 3]
            angle = Rotation.from_matrix(np.asarray(orientation) @ start[:3, :3].T).magnitude()
            if angle < 0.035 and np.linalg.norm(delta[:2]) < 0.003 and (abs(delta[2]) > 0.002):
                mode = 'vertical_payload'
        if mode != getattr(self, '_last_constraint_mode', None):
            self._pose_cache = []
            self._last_constraint_mode = mode
        if mode == 'free':
            path = super().plan_pose(index, current, position, orientation, phase, carried)
        else:
            from curobo.types import ToolPoseCriteria
            weights = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0] if mode == 'position' else [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
            if mode == 'vertical_payload':
                weights = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
            if mode == 'slide':
                weights[int(np.argmax(np.abs(self.env.arms[index].kine.base[1, :3])))] = 1.0
            criteria = {f: ToolPoseCriteria(device_cfg=self.planner.device_cfg) for f in self.planner.motion_planner.tool_frames}
            criteria[self.planner.ee_link] = ToolPoseCriteria(non_terminal_pose_axes_weight_factor=weights, non_terminal_pose_convergence_tolerance=[0.0005, 0.005], device_cfg=self.planner.device_cfg)
            self.planner.motion_planner.update_tool_pose_criteria(criteria)
            try:
                path = super().plan_pose(index, current, position, orientation, phase, carried)
            finally:
                self.planner.motion_planner.update_tool_pose_criteria(self.planner._default_tool_pose_criteria)
            self.env.result.setdefault('handoff_path_constraints', {})[phase] = {'non_terminal_axes_weights': weights, 'terminal_position_and_rotation_constrained': True}
        check_path(path, self.env.arms[index].kine, self.route_bounds, phase)
        if hasattr(self, 'self_collision'):
            self.self_collision.check(index, path, self.plan_grip.get(index, self.env.arms[index].gripper_target), phase)
        if carried in self.env.native_objects and hasattr(self.env, 'physical_gripper_geometry'):
            boxes = [(label, *self.env.pose(label), self.env.dimensions[label]) for label in self.env.native_objects if label != carried or phase == 'handoff_donor_clear' or phase.startswith('handoff_donor_retreat')]
            grip = self.plan_grip.get(index, self.env.arms[index].gripper_target)
            if phase == 'seat_contact_backoff':
                self.env.check_contact_escape_path(path, index, grip, boxes)
            else:
                self.env.physical_gripper_geometry.check_path(path, self.env.arms[index].kine.fk, grip, boxes, table_z=TABLE_Z, minimum_steps=len(path))
        if carried in self.env.payload and self.env.payload_owner.get(carried) == index and (phase not in ('trial_lift',)):
            (offset, relative) = self.env.payload[carried]
            dims = self.env.dimensions[carried]
            vertices = np.array(list(itertools.product([-1, 1], repeat=3))) * dims / 2
            for (waypoint_index, q) in enumerate(path):
                T = self.env.arms[index].kine.fk(q)
                points = vertices @ (T[:3, :3] @ relative).T + (T[:3, 3] + T[:3, :3] @ offset)
                (low, high) = (points.min(0), points.max(0))
                if low[2] < TABLE_Z - 0.001:
                    raise collision_error(phase + ': carried object would intersect table', waypoint_index=waypoint_index, obstacle='table', joints_rad=np.asarray(q).tolist())
                for label in self.env.native_objects:
                    if label == carried or (label in SUPPORTS[carried] and phase.startswith(('seat', 'placement_correction'))):
                        continue
                    (p, r) = self.env.pose(label)
                    if oriented_box_separation(T[:3, 3] + T[:3, :3] @ offset, T[:3, :3] @ relative, dims, p, r, self.env.dimensions[label]) < 0.0005:
                        raise collision_error(phase + ': payload clearance below 0.5mm at ' + label, waypoint_index=waypoint_index, obstacle=label, joints_rad=np.asarray(q).tolist())
        return path

    def plan_joints(self, index, current, goal, phase):
        try:
            path = super().plan_joints(index, current, goal, phase)
            check_path(path, self.env.arms[index].kine, self.route_bounds, phase)
            self.self_collision.check(index, path, self.plan_grip.get(index, self.env.arms[index].gripper_target), phase)
            return path
        except RuntimeError as exc:
            if device_failure(exc):
                raise
            raise PlanningFailure(str(exc), index, phase) from exc

    def plan_handoff_orientation(self, index, current, start_position, start_rotation, end_position, end_rotation, label, gap, obstacle_boxes):
        arm = self.env.arms[index]
        delta = Rotation.from_matrix(end_rotation @ start_rotation.T).as_rotvec()
        parts = []
        q = np.asarray(current)
        self.plan_grip[index] = gap
        for fraction in handoff_orientation_fractions():
            position = np.asarray(start_position) + (np.asarray(end_position) - start_position) * fraction
            rotation = Rotation.from_rotvec(delta * fraction).as_matrix() @ start_rotation
            segment = self.plan_pose(index, q, position, rotation, 'handoff_receiver_orient', label)
            self.env.physical_gripper_geometry.check_path(segment, arm.kine.fk, gap, obstacle_boxes, table_z=TABLE_Z, minimum_steps=len(segment))
            parts.append(segment if not parts else segment[1:])
            q = segment[-1]
        return np.concatenate(parts)

class Episode(RuntimeEpisode):

    def __init__(self, args, app, result, layout, metadata):
        super().__init__(args, app, result, layout, metadata)
        if 'arch_donor_base_position_m' in metadata and (not np.allclose(self.arms[0].kine.base[:2, 3], metadata['arch_donor_base_position_m'][:2], atol=1e-06)):
            raise RuntimeError('Prepared arch-donor workspace does not match native robot base')
        from tower_contacts import configure
        configure(self)
        self.motion_limits = (COMPACT_LIMITS if getattr(args, 'motion_profile', 'compact70') == 'compact70' else LIMITS).copy()
        self.payload = {}
        self.payload_owner = {}
        self.holding = set()
        self.preferred_handoff = {}
        self.active_label = None
        self.active_arm = None
        self.placed = []
        self.lifted = []
        self.history = deque(maxlen=200)
        self.released = False
        self.dimensions = {k: np.asarray(v, float) for (k, v) in metadata['object_dimensions_m'].items()}
        self.result['object_dimensions_m'] = {k: v.tolist() for (k, v) in self.dimensions.items()}
        self.gripper_geometry = load_x5_gripper(asset_root(self.repo) / 'Robots/x5/X5A.urdf')
        from tower_collision import NativeFingerGeometry
        self.physical_gripper_geometry = NativeFingerGeometry(self.gripper_geometry)
        result['finger_path_collision_approximation'] = 'convexHull matching the native finger colliders'
        result['motion_logic_revision'] = 'icl015_direct_handoff_home_v65'
        self.pickup_certificates = metadata.get('pickup_workspace', {}).get('checks', {})
        self.historical_preference = {}
        self.verified_arch_sequences = {}
        result['historical_route_preference'] = self.historical_preference
        result.update(planning_strategy=getattr(args, 'planning_strategy', 'historical'), motion_profile_name=getattr(args, 'motion_profile', 'compact70'), maximum_data_duration_s=MAX_DATA_SECONDS)
        result.update(expert_collection_skipped=False, expert_data_eligible=False, object_pose_commands_after_reset=0, grasp_attachment_constraints=0, motion_limits=self.motion_limits, motion_profile=PROFILE, intermediate_home_count=0, final_home_count=0, success_contract_version='icl015_human_tower_v2_pose_stability', human_layer_counts=[2, 2, 1, 1])

    def measured(self):
        out = {}
        for label in LABELS:
            (p, r) = self.pose(label)
            s = self.state(label)
            out[label] = {'position': p, 'rotation': r, 'linear_velocity': s['linear_velocity_m_s'], 'angular_velocity': s['angular_velocity_rad_s']}
        previous = next(((step, states) for (step, states) in reversed(getattr(self, 'history', ())) if step < self.step_count), None)
        if previous is not None:
            out = pose_motion_states(out, previous[1], (self.step_count - previous[0]) * self.physics_dt)
        return out

    def step(self):
        if hasattr(self, 'holding'):
            for arm in self.arms:
                if (arm.index, arm.target) not in self.holding:
                    continue
                jaw = float(np.min(np.abs(arm.robot.get_joint_positions()[arm.grip])))
                arm.gripper_target = max(0.0, jaw - 0.0012)
                key = self.manager.process_name(arm.native_robot.gripper_name)
                self.pending_controls[key] = {'position': [arm.gripper_target]}
                arm.commanded[arm.grip] = arm.gripper_target
        super().step()
        if hasattr(self, 'history'):
            self.history.append((self.step_count, self.measured()))
            for (label, (offset, relative)) in self.payload.items():
                arm = next((a for a in self.arms if a.index == self.payload_owner.get(label) and a.target == label), None)
                if arm is None:
                    continue
                (p, r) = self.pose(label)
                (tool, rt) = arm.pose()
                slip = float(np.linalg.norm(rt.T @ (p - tool) - offset))
                angle = float(np.degrees(Rotation.from_matrix(rt.T @ r @ relative.T).magnitude()))
                if slip > 0.006 or angle > 8:
                    raise RuntimeError(f'{label}: grasp slip {slip:.4f}m/{angle:.1f}deg')

    def wait(self, seconds):
        for _ in range(max(1, round(seconds / self.physics_dt))):
            self.step()

    def follow(self, arm, path, phase):
        arm.mark(phase)
        precision = phase.startswith(('grasp', 'seat', 'placement_correction', 'release', 'handoff_receiver_', 'handoff_donor_clear'))
        loaded = bool(self.payload_owner.get(arm.target) == arm.index or phase == 'trial_lift')
        limits = execution_limits(getattr(self.args, 'motion_profile', 'compact70'), phase, loaded, arm.target)
        minimum = PROFILE['contact_min_s'] if precision else PROFILE['transfer_min_s']
        start = self.step_count
        for q in timed_path(path, arm.kine, self.physics_dt, round(minimum / self.physics_dt), **limits):
            arm.command(q, arm.gripper_target)
            self.step()
        stable = 0
        error = 1.0
        velocity = 1.0
        for _ in range(round((0.35 if loaded else PROFILE['waypoint_settle_max_s']) / self.physics_dt)):
            self.step()
            error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
            velocity = float(np.max(np.abs(arm.robot.get_joint_velocities()[arm.arm])))
            stable = stable + 1 if error < 0.006 and velocity < 0.05 else 0
            if stable >= 3:
                break
        if error > 0.015:
            raise RuntimeError(f'{phase}: motor tracking error {error:.4f}rad')
        self.result.setdefault('motion_phases', []).append({'phase': phase, 'arm': arm.index, 'seconds': (self.step_count - start) * self.physics_dt, 'joint_error_rad': error, 'limits': limits})

    def move(self, arm, position, rotation, phase, carried=None, path=None):
        self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
        if path is None:
            path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], position, rotation, phase, carried)
        self.follow(arm, path, phase)
        (p, r) = arm.pose()
        err = float(np.linalg.norm(p - position))
        angle = float(np.degrees(Rotation.from_matrix(rotation @ r.T).magnitude()))
        if err > 0.008 or angle > 5:
            raise RuntimeError(f'{phase}: measured EE error {err:.4f}m/{angle:.1f}deg')

    def transfer_height(self, label, source, destination):
        obstacle_top = max([TABLE_Z] + [self.pose(k)[0][2] + (np.abs(self.pose(k)[1]) @ self.dimensions[k])[2] / 2 for k in LABELS if k != label])
        return max(float(source[2]) + (0.035 if source[2] < TABLE_Z + 0.06 else 0.0), float(destination[2]) + 0.035, float(obstacle_top) + float(max(self.dimensions[label])) / 2 + 0.025) + 0.025 * self.route_profile()

    @contextmanager
    def estimated_payload(self, label, arm, offset, relative):
        """Apply execution's payload checker during planning; never move the object."""
        old = self.payload.get(label)
        owner = self.payload_owner.get(label)
        self.payload[label] = (offset, relative)
        self.payload_owner[label] = arm.index
        try:
            yield
        finally:
            if old is None:
                self.payload.pop(label, None)
            else:
                self.payload[label] = old
            if owner is None:
                self.payload_owner.pop(label, None)
            else:
                self.payload_owner[label] = owner

    def route_profile(self):
        return int(getattr(self.args, 'route_profile', 0))

    def transfer_waypoints(self, source, dest, high):
        profile = self.route_profile()
        if profile == 1:
            return [np.array([dest[0], source[1], high])]
        if profile == 2:
            return [np.array([source[0], dest[1], high])]
        return []

    def carry_above_target(self, arm, label, target, goalr):
        """Search complete, checked lift/detour legs before moving the held object."""
        from carry_routes import payload_route_candidates, validate_combined_travel
        (source, _) = self.pose(label)
        rotation = arm.pose()[1]
        offset = self.payload[label][0]
        destination = target['position']
        high = self.transfer_height(label, source, destination)
        boxes = []
        for name in self.placed:
            if name == label:
                continue
            (point, orientation) = self.pose(name)
            extent = np.abs(orientation) @ self.dimensions[name] / 2
            boxes.append((point[:2] - extent[:2], point[:2] + extent[:2]))
        if boxes:
            low = np.min([box[0] for box in boxes], axis=0)
            upper = np.max([box[1] for box in boxes], axis=0)
        else:
            low = destination[:2] - 0.04
            upper = destination[:2] + 0.04
        margin = float(np.linalg.norm(self.dimensions[label][:2])) / 2 + 0.065
        routes = payload_route_candidates(source, destination, rotation, goalr, high, (low - margin, upper + margin), arm.kine.base[:2, 3])
        for route in routes:
            route['goal_yaw_delta_deg'] = 0.0
        if label in ('support_a', 'support_b', 'beam'):
            half_turn = Rotation.from_euler('z', 180.0, degrees=True).as_matrix()
            alternate = payload_route_candidates(source, destination, rotation, half_turn @ goalr, high, (low - margin, upper + margin), arm.kine.base[:2, 3])
            for route in alternate:
                route['name'] += '_yaw180'
                route['goal_yaw_delta_deg'] = 180.0
            routes = [route for pair in zip(routes, alternate) for route in pair]
        search = dict(label=label, arm=arm.index, placed=list(self.placed), measured_tower_bounds_xy_m=[low.tolist(), upper.tolist()], candidates=[], selected=None, executed=False)
        self.result.setdefault('payload_route_search', []).append(search)
        for route in routes:
            current = arm.robot.get_joint_positions()[arm.arm].copy()
            paths = []
            self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
            self.curobo_backend._pose_cache = []
            record = dict(name=route['name'], height_m=route['height_m'], goal_yaw_delta_deg=route['goal_yaw_delta_deg'], passed=False)
            try:
                for (center, orientation, phase) in route['waypoints']:
                    position = center - orientation @ offset
                    path = self.curobo_backend.plan_pose(arm.index, current, position, orientation, phase, label)
                    paths.append(path)
                    current = path[-1]
                record['joint_travel_rad'] = validate_combined_travel(paths).tolist()
            except RuntimeError as exc:
                self.curobo_backend._pose_cache = []
                if any((key in str(exc).lower() for key in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                record['error'] = str(exc)
                search['candidates'].append(record)
                continue
            record['passed'] = True
            search['candidates'].append(record)
            search['selected'] = route['name']
            if route['goal_yaw_delta_deg']:
                target['rotation'] = half_turn @ target['rotation']
                if 'tower_targets' in self.result:
                    self.result['tower_targets'][label]['rotation'] = target['rotation'].tolist()
            search['selected_goal_yaw_delta_deg'] = route['goal_yaw_delta_deg']
            search['selected_waypoints'] = [dict(payload_center_m=c.tolist(), rotation=r.tolist(), phase=p) for (c, r, p) in route['waypoints']]
            executed_paths = []
            for (center, orientation, phase) in route['waypoints']:
                current = arm.robot.get_joint_positions()[arm.arm]
                self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
                position = center - orientation @ offset
                path = self.curobo_backend.plan_pose(arm.index, current, position, orientation, phase, label)
                validate_combined_travel([*executed_paths, path])
                self.move(arm, position, orientation, phase, label, path=path)
                executed_paths.append(path)
            search['executed'] = True
            return
        raise PlanningFailure(label + ': no checked payload lift/raise/side route; ' + str(len(search['candidates'])) + ' candidates rejected', arm.index, 'payload_route')

    def close_gap(self, width, clearance=0.0):
        return float(np.clip((width + clearance - 0.0008) / 2, 0, 0.044))

    def arch_staging_target(self):
        flat = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
        profile = getattr(self, 'historical_preference', {}).get('route_profile', self.route_profile())
        point = np.array([[-0.18, -0.24, TABLE_Z + 0.0175], [-0.22, -0.28, TABLE_Z + 0.0175], [-0.14, -0.28, TABLE_Z + 0.0175]][profile])
        return {'position': point, 'rotation': flat}

    def preflight_first_arch(self):
        """Prefer the historical branch, with complete continuation before staging."""
        first = getattr(self, 'historical_preference', {}).get('red_mode', 'wide')
        modes = tuple(dict.fromkeys((first, 'wide', 'flat'))) if self.args.arch_strategy == 'single' else ('wide',)
        self.stage_red = self.preflight_arch('arch_red', modes=modes)

    @contextmanager
    def predicted_object_poses(self, overrides):
        """Planning queries only: no USD, PhysX or object-pose commands."""
        original = self.pose
        had_override = 'pose' in self.__dict__
        self.pose = lambda label: overrides[label] if label in overrides else original(label)
        try:
            yield
        finally:
            if had_override:
                self.pose = original
            else:
                del self.pose

    @contextmanager
    def predicted_arm_states(self, states):
        """Override planning reads and collider poses only; never command a robot."""
        with ExitStack() as stack:
            for arm in getattr(self, 'arms', []):
                if arm.index not in states:
                    continue
                (joints, grip) = states[arm.index]
                positions = arm.robot.get_joint_positions().copy()
                positions[arm.arm] = joints
                positions[arm.grip] = grip
                for (obj, name, value) in [(arm.robot, 'get_joint_positions', lambda p=positions: p.copy()), (arm, 'pose', lambda a=arm, q=joints: (a.kine.fk(q)[:3, 3], a.kine.fk(q)[:3, :3])), (arm, 'gripper_target', grip)]:
                    owned = name in vars(obj)
                    old = getattr(obj, name, None)

                    def restore(obj=obj, name=name, owned=owned, old=old):
                        if owned:
                            setattr(obj, name, old)
                        else:
                            delattr(obj, name)
                    stack.callback(restore)
                    setattr(obj, name, value)
                covers = getattr(getattr(self, 'curobo_backend', None), 'covers', None)
                if covers is not None:
                    stack.enter_context(covers.configuration(arm.index, joints, grip=grip))
            yield

    def arch_staging_sequence(self, label, final, staging=None):
        """The physically successful table regrasp route, shared by probe and execution."""
        flat = copy.deepcopy(staging) if staging is not None else self.arch_staging_target()
        sequence = [('flat', flat)]
        if label == 'arch_blue':
            sequence.append(('wide', dict(position=flat['position'].copy(), rotation=np.eye(3))))
        sequence.append(('wide', final))
        return sequence

    def preflight_arch(self, label, modes=None):
        final = self.targets[label]
        errors = []
        modes = modes or (('wide', 'flat') if self.args.arch_strategy == 'single' else ('wide',))
        stages = [self.arch_staging_target()]
        for profile in range(3):
            candidate = dict(position=np.array([[-0.18, -0.24], [-0.22, -0.28], [-0.14, -0.28]][profile] + [TABLE_Z + 0.0175]), rotation=stages[0]['rotation'].copy())
            if not any((np.allclose(candidate['position'], s['position']) for s in stages)):
                stages.append(candidate)
        trials = [(mode, stage) for mode in modes for stage in (stages if mode == 'flat' else [None])]
        for (mode, staging) in trials:
            try:
                self.active_label = label
                predicted = {}
                arm_states = {}
                sequence = self.arch_staging_sequence(label, copy.deepcopy(final), staging=staging) if mode == 'flat' else [('wide', copy.deepcopy(final))]
                for (pick_mode, target) in sequence:
                    self.pick_mode = pick_mode
                    self.targets[label] = target
                    self.last_pick_plan = None
                    with self.predicted_object_poses(predicted), self.predicted_arm_states(arm_states):
                        self.choose_pick(label)
                    predicted[label] = (target['position'].copy(), target['rotation'].copy())
                    if self.last_pick_plan is not None:
                        plan = self.last_pick_plan
                        arm_states[plan['arm']] = (plan['end_joints'], plan['end_grip'])
                self.last_arch_end_states = arm_states.copy()
                final['rotation'] = sequence[-1][1]['rotation'].copy()
                sequence[-1] = (sequence[-1][0], final)
                if not hasattr(self, 'verified_arch_sequences'):
                    self.verified_arch_sequences = {}
                self.verified_arch_sequences[label] = sequence
                self.result.setdefault('arch_route_preflight', []).append(dict(label=label, mode=mode, passed=True, segments=len(sequence), staging_position_m=staging['position'].tolist() if staging else None, joint_state_propagated=bool(arm_states)))
                return mode == 'flat'
            except RuntimeError as exc:
                if any((x in str(exc).lower() for x in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                errors.append(dict(mode=mode, staging_position_m=staging['position'].tolist() if staging else None, error=str(exc)))
                self.result.setdefault('arch_route_preflight', []).append(dict(label=label, mode=mode, passed=False, error=str(exc)))
            finally:
                self.targets[label] = final
                self.pick_mode = 'wide'
        raise RuntimeError(label + ': no complete direct or table-regrasp route: ' + json.dumps(errors))

    def preflight_bottom_pair(self):
        """Look ahead through both bases, including space occupied by the first."""
        initial = copy.deepcopy(self.targets)
        orders = [('arch_red', 'arch_blue'), ('arch_blue', 'arch_red')]
        if self.route_profile() == 2:
            orders.reverse()
        for order in orders:
            self.targets = copy.deepcopy(initial)
            staging = set()
            try:
                if self.preflight_arch(order[0]):
                    staging.add(order[0])
                target = self.targets[order[0]]
                with self.predicted_object_poses({order[0]: (target['position'], target['rotation'])}):
                    if self.preflight_arch(order[1]):
                        staging.add(order[1])
            except RuntimeError as exc:
                if any((x in str(exc).lower() for x in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                self.result.setdefault('bottom_pair_search', []).append(dict(order=list(order), passed=False, error=str(exc)))
                continue
            self.bottom_order = order
            self.bottom_staging = staging
            self.stage_red = 'arch_red' in staging
            self.result.setdefault('bottom_pair_search', []).append(dict(order=list(order), passed=True, staged_labels=sorted(staging), scope='predicted placement lookahead; actual measured routes revalidated during execution'))
            return
        self.targets = initial
        raise RuntimeError('No jointly feasible bottom-arch order for this tower orientation')

    def select_bottom_strategy(self):
        if getattr(self.args, 'planning_strategy', 'historical') == 'historical':
            self.preflight_first_arch()
            self.bottom_order = ('arch_red', 'arch_blue')
            self.bottom_staging = {'arch_blue'} | ({'arch_red'} if self.stage_red else set())
        else:
            self.preflight_bottom_pair()

    def preflight_tower(self):
        """Check the full build from predicted poses and joint endpoints, without motion."""
        self.verified_arch_sequences = {}
        self.last_arch_end_states = {}
        self.select_bottom_strategy()
        predicted = {}
        states = {}
        checked = []
        order = list(self.bottom_order) + list(LABELS[2:])
        try:
            for label in order:
                self.active_label = label
                with self.predicted_object_poses(predicted), self.predicted_arm_states(states):
                    if label.startswith('arch_'):
                        if label == 'arch_red' and label in self.verified_arch_sequences and (getattr(self.args, 'planning_strategy', 'historical') == 'historical'):
                            endpoints = self.last_arch_end_states
                        else:
                            staged = self.preflight_arch(label, modes=('flat',) if label in self.bottom_staging else ('wide', 'flat'))
                            if staged:
                                self.bottom_staging.add(label)
                            else:
                                self.bottom_staging.discard(label)
                            endpoints = self.last_arch_end_states
                        states.update(endpoints)
                    else:
                        self.pick_mode = 'wide'
                        self.last_pick_plan = None
                        self.choose_pick(label)
                        plan = self.last_pick_plan
                        states[plan['arm']] = (plan['end_joints'].copy(), plan['end_grip'])
                target = self.targets[label]
                predicted[label] = (target['position'].copy(), target['rotation'].copy())
                checked.append(label)
            self.active_label = None
            for arm in self.arms:
                with self.predicted_object_poses(predicted), self.predicted_arm_states(states):
                    self.return_home(arm, planning_only=True)
                states[arm.index] = (self.parking[arm.index].copy(), 0.044)
            self.result['full_tower_preflight'] = dict(passed=True, labels=checked, final_returns_checked=True, scope='predicted full build; measured scene revalidated at execution')
            if hasattr(self.args, 'output_dir'):
                from core.common.collection_guard import atomic_json
                atomic_json(self.args.output_dir / 'full_tower_preflight.json', dict(self.result['full_tower_preflight'], arch_routes=self.result.get('arch_route_preflight', [])))
        except RuntimeError as exc:
            self.result.setdefault('full_tower_preflight_failures', []).append(dict(labels_checked=checked, failed_label=self.active_label, error=str(exc)))
            raise
        finally:
            self.active_label = None
            self.pick_mode = 'wide'

    def pickup_approach(self, arm, current, above, rotation, label):
        """Try a direct cuRobo route, then explicit clearance waypoints.

  Every segment keeps the same joint, corridor and collision checks. Splitting
  reorientation from entry avoids rejecting a useful detour as a winding reach.
  """
        try:
            return self.curobo_backend.plan_pose(arm.index, current, above, rotation, 'approach_above_block', label)
        except RuntimeError as exc:
            if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                raise
            self.result.setdefault('approach_route_search', []).append({'label': label, 'arm': arm.index, 'direct_error': str(exc)})
        certificate = getattr(self, 'pickup_certificates', {}).get(label)
        if certificate and certificate['arm'] == arm.index:
            goal = np.asarray(certificate['approach_joints_rad'])
            pose = arm.kine.fk(goal)
            if np.linalg.norm(pose[:3, 3] - above) < 0.004 and Rotation.from_matrix(pose[:3, :3] @ rotation.T).magnitude() < 0.01:
                boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS] + self.curobo_backend.cover_boxes
                try:
                    path = self.curobo_backend.plan_joints(arm.index, current, goal, 'approach_above_block')
                    self.physical_gripper_geometry.check_path(path, arm.kine.fk, arm.gripper_target, boxes, table_z=TABLE_Z, minimum_steps=len(path))
                except RuntimeError as exc:
                    if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                        raise
                    self.result.setdefault('approach_route_search', []).append(dict(label=label, arm=arm.index, checked_joint_goal_error=str(exc)))
                else:
                    self.result.setdefault('approach_route_search', []).append(dict(label=label, arm=arm.index, checked_joint_goal=True))
                    return path
                try:
                    q = np.asarray(current)
                    parts = []
                    for fraction in (0.25, 0.5, 0.75, 1.0):
                        waypoint = np.asarray(current) + (goal - np.asarray(current)) * fraction
                        segment = self.curobo_backend.plan_joints(arm.index, q, waypoint, 'approach_above_block')
                        self.physical_gripper_geometry.check_path(segment, arm.kine.fk, arm.gripper_target, boxes, table_z=TABLE_Z, minimum_steps=len(segment))
                        parts.append(segment if not parts else segment[1:])
                        q = segment[-1]
                except RuntimeError as exc:
                    if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                        raise
                    self.result.setdefault('approach_route_search', []).append(dict(label=label, arm=arm.index, segmented_joint_goal_error=str(exc)))
                else:
                    self.result.setdefault('approach_route_search', []).append(dict(label=label, arm=arm.index, segmented_joint_goal=True))
                    return np.concatenate(parts)
        start = arm.kine.fk(current)
        errors = []
        if getattr(self, 'placed', None):
            from carry_routes import validate_combined_travel
            bounds = []
            top = TABLE_Z
            for name in self.placed:
                (p, r) = self.pose(name)
                extent = np.abs(r) @ self.dimensions[name] / 2
                bounds.append((p[:2] - extent[:2], p[:2] + extent[:2]))
                top = max(top, p[2] + extent[2])
            low = np.min([b[0] for b in bounds], axis=0) - 0.16
            high_xy = np.max([b[1] for b in bounds], axis=0) + 0.16
            flight = max(float(above[2]), float(top) + 0.12)
            for axis in (0, 1):
                for (side, edge) in [('low', low[axis]), ('high', high_xy[axis])]:
                    entry = start[:3, 3].copy()
                    entry[2] = flight
                    entry[axis] = edge
                    leave = np.asarray(above).copy()
                    leave[2] = flight
                    leave[axis] = edge
                    lower = start[:3, 3].copy()
                    lower[2] = flight
                    q = np.asarray(current)
                    paths = []
                    try:
                        for (point, rot) in [(lower, start[:3, :3]), (entry, start[:3, :3]), (entry, rotation), (leave, rotation), (above, rotation)]:
                            path = self.curobo_backend.plan_pose(arm.index, q, point, rot, 'approach_above_block', label)
                            paths.append(path)
                            q = path[-1]
                        travel = validate_combined_travel(paths)
                    except RuntimeError as exc:
                        if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                            raise
                        errors.append(str(exc))
                        continue
                    self.result.setdefault('approach_route_search', []).append(dict(label=label, arm=arm.index, tower_detour=True, axis=axis, side=side, height_m=flight, joint_travel_rad=travel.tolist()))
                    return np.concatenate([paths[0], *(path[1:] for path in paths[1:])])
        for height in (0.04, 0.08):
            try:
                high = max(start[2, 3], above[2]) + height
                lift = start[:3, 3].copy()
                lift[2] = high
                enter = np.asarray(above).copy()
                enter[2] = high
                q = current
                parts = []
                for (point, rot) in [(lift, start[:3, :3]), ((lift + enter) / 2, rotation), (enter, rotation), (above, rotation)]:
                    segment = self.curobo_backend.plan_pose(arm.index, q, point, rot, 'approach_above_block', label)
                    parts.append(segment if not parts else segment[1:])
                    q = segment[-1]
                self.result.setdefault('approach_route_search', []).append({'label': label, 'arm': arm.index, 'segmented': True, 'height_m': high})
                return np.concatenate(parts)
            except RuntimeError as exc:
                if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                errors.append(str(exc))
        raise RuntimeError('No segmented pickup approach: ' + '; '.join(errors))

    def choose_pick(self, label, *, pickup_only=False):
        (center, objr) = self.pose(label)
        dims = self.dimensions[label]
        grasp = center.copy()
        jaw_candidates = []
        if label.startswith('arch_'):
            if abs(objr[2, 1]) > 0.7:
                grasp += objr[:, 2] * dims[2] * 0.25
            else:
                grasp += objr[:, 2] * dims[2] * 0.28
            jaw = objr[:, 2] if abs(objr[2, 1]) > 0.7 else objr[:, 1]
            preferred = math.atan2(jaw[1], jaw[0])
            angles = [preferred, preferred + math.pi]
            width = dims[2] * 0.55 if abs(objr[2, 1]) > 0.7 else dims[1]
        else:
            axis = objr[:, 1] if label == 'top' and abs(objr[2, 1]) < 0.7 else objr[:, int(np.argmin(np.where(np.abs(objr[2]) > 0.7, np.inf, dims)))]
            preferred = math.atan2(axis[1], axis[0])
            angles = [preferred, preferred + math.pi, preferred + math.pi / 2, preferred - math.pi / 2]
            width = None
        if label.startswith('arch_') and getattr(self.args, 'arch_grasp_location', 'edge') == 'edge' and (abs(objr[2, 1]) > 0.7):
            grasp = center.copy()
        direct_arch = label.startswith('arch_') and abs(objr[2, 1]) > 0.7 and (getattr(self.args, 'arch_strategy', 'handoff') in ('direct', 'single')) and (getattr(self, 'pick_mode', 'wide') != 'flat') and (getattr(self.args, 'arch_grasp_location', 'edge') != 'edge')
        if direct_arch:
            grasp = center + objr[:, 2] * 0.01 + np.array([0.0, 0.0, 0.01])
        grasp[2] = max(grasp[2] + 0.002, TABLE_Z + 0.0095)
        arms = sorted(self.arms, key=lambda a: (0 if self.active_arm is a else 1, np.linalg.norm(a.pose()[0] - grasp)))
        retry_arm = getattr(self, 'pickup_retry_arm', {}).get(label)
        if retry_arm is not None:
            arms = [a for a in arms if a.index == retry_arm]
        variants = []
        if label.startswith('arch_') and abs(objr[2, 1]) > 0.7:
            down = np.array([0.0, 0.0, -1.0])
            axis = objr[:, 2].copy()
            axis[2] = 0.0
            axis /= np.linalg.norm(axis)
            if direct_arch:
                for (tilt, sign) in itertools.product((45.0, 55.0, 35.0, -35.0, -45.0, -55.0, 25.0, -25.0, 65.0, -65.0), (-1.0, 1.0)):
                    direction = down * math.cos(math.radians(tilt)) - axis * math.sin(math.radians(tilt))
                    jaw = sign * objr[:, 0]
                    variants.append((np.column_stack([direction, jaw, np.cross(direction, jaw)]), float(dims[0]), {'handoff_required': False, 'direct_turnover': True, 'tilt_deg': tilt, 'jaw_sign': sign}))
            else:
                for sign in (1.0, -1.0):
                    jaw = sign * axis
                    variants.append((np.column_stack([down, jaw, np.cross(down, jaw)]), float(dims[2] if getattr(self.args, 'arch_grasp_location', 'edge') == 'edge' else dims[2] * 0.63), {'handoff_required': getattr(self.args, 'arch_strategy', 'handoff') == 'handoff', 'jaw_sign': sign}))
                if getattr(self.args, 'arch_strategy', 'single') == 'single':
                    for (tilt, sign) in itertools.product((20.0, -20.0, 35.0, -35.0), (1.0, -1.0)):
                        jaw = sign * axis
                        direction = Rotation.from_rotvec(jaw * math.radians(tilt)).apply(down)
                        variants.append((np.column_stack([direction, jaw, np.cross(direction, jaw)]), float(dims[2] if getattr(self.args, 'arch_grasp_location', 'edge') == 'edge' else dims[2] * 0.63), {'handoff_required': False, 'jaw_sign': sign, 'pickup_tilt_deg': tilt}))
        else:
            for angle in angles:
                down = np.array([0, 0, -1.0])
                jaw = np.array([math.cos(angle), math.sin(angle), 0])
                rr = np.column_stack([down, jaw, np.cross(down, jaw)])
                ww = float(width if width is not None else np.abs(objr.T @ jaw) @ dims)
                variants.append((rr, ww, {'yaw_rad': angle}))
            for (angle, tilt) in itertools.product(angles, (20.0, -20.0, 35.0, -35.0, 50.0, -50.0, 65.0, -65.0) if label == 'beam' else (20.0, -20.0, 35.0, -35.0)):
                jaw = np.array([math.cos(angle), math.sin(angle), 0])
                down = Rotation.from_rotvec(jaw * math.radians(tilt)).apply([0, 0, -1.0])
                rr = np.column_stack([down, jaw, np.cross(down, jaw)])
                ww = float(width if width is not None else np.abs(objr.T @ jaw) @ dims)
                variants.append((rr, ww, {'yaw_rad': angle, 'pickup_tilt_deg': tilt}))
        variants = [(r, w, {**descriptor, 'goal_yaw_delta_deg': yaw}) for (r, w, descriptor) in variants for yaw in ((0.0,) if pickup_only or label.startswith('arch_') else (0.0, 180.0))]
        shift = self.route_profile() % len(variants)
        variants = variants[shift:] + variants[:shift]
        edge_arch = label.startswith('arch_') and getattr(self.args, 'arch_grasp_location', 'edge') == 'edge'
        offsets = (0.022, -0.022, 0.018, -0.018, 0.026, -0.026) if edge_arch else (0.0, -0.018, 0.018) if label == 'beam' else (0.0, -0.006, 0.006) if label.startswith('arch_') else (0.0, -0.005, 0.005) if label == 'top' else (0.0,)
        variants = [(r, w, {**descriptor, 'grasp_longitudinal_offset_m': offset}) for offset in offsets for (r, w, descriptor) in variants]
        preferred = getattr(self, 'historical_preference', {}).get('grasps', {}).get(label, [])
        if label.startswith('arch_') and abs(objr[2, 1]) <= 0.7 and self.result.get('release_recovery_attempts', {}).get(label, 0):
            preferred = []
        if preferred:
            variants.sort(key=lambda v: min((task_grasp_rank(label, preferred, a.index, v[2]) for a in arms)))
        certificate = getattr(self, 'pickup_certificates', {}).get(label)
        if retry_arm is not None:
            alternative = self.result.get('scene_metadata', {}).get('pickup_workspace', {}).get('dual_arm_checks', {}).get(label, {}).get(str(retry_arm))
            if alternative:
                certificate = alternative
        source = self.result.get('scene_metadata', {}).get('pickup_workspace', {}).get('positions_m', {}).get(label)
        if certificate and source is not None and (np.linalg.norm(center - np.asarray(source)) < 0.008):
            checked_rotation = np.asarray(certificate['tool_rotation'])
            checked_offset = certificate['descriptor'].get('offset_m', 0.0)

            def pickup_rank(variant):
                (rotation, _, descriptor) = variant
                return (round(float(Rotation.from_matrix(rotation @ checked_rotation.T).magnitude()), 6), abs(descriptor.get('grasp_longitudinal_offset_m', 0.0) - checked_offset))
            variants.sort(key=pickup_rank)
        else:
            certificate = None
        base_grasp = grasp.copy()
        geometry_rejections = set()
        for (r, w, descriptor) in variants:
            grasp = base_grasp + objr[:, 0] * descriptor.get('grasp_longitudinal_offset_m', 0.0)
            for arm in sorted(arms, key=lambda a: (a.index != certificate['arm'] if certificate else False, task_grasp_rank(label, preferred, a.index, descriptor))):
                if edge_arch:
                    allowed = edge_offsets(objr, arm.kine.base[0, 3], dims[0])
                    if not any((np.isclose(descriptor['grasp_longitudinal_offset_m'], v) for v in allowed)):
                        continue
                key = (label, arm.index, json.dumps({k: v for (k, v) in descriptor.items() if k != 'goal_yaw_delta_deg'}, sort_keys=True))
                if key in getattr(self, 'rejected_grasps', set()):
                    continue
                opening = self.close_gap(w, 0.006)
                record = {'label': label, 'arm': arm.index, **descriptor}
                stage = 'grasp_geometry'
                geometry_key = None
                try:
                    self.gripper_geometry.check_opening(dims, objr, r, clearance_m=0.001) if not label.startswith('arch_') else None
                    self.curobo_backend.plan_grip[arm.index] = opening
                    tool = grasp - r @ TCP
                    if hasattr(self.gripper_geometry, 'meshes'):
                        fingers = np.concatenate(list(self.gripper_geometry.meshes(opening).values())).reshape(-1, 3) @ r.T + tool
                        correction = TABLE_Z + 0.0005 - fingers[:, 2].min()
                        if 0.0 < correction <= 0.004:
                            grasp = grasp.copy()
                            grasp[2] += correction
                            tool = grasp - r @ TCP
                            record['table_clearance_grasp_adjustment_m'] = float(correction)
                    above = tool + [0, 0, 0.045]
                    current = arm.robot.get_joint_positions()[arm.arm]
                    geometry_key = (tool.tobytes(), r.tobytes(), float(opening))
                    if geometry_key in geometry_rejections:
                        self.result['duplicate_geometry_rejections_skipped'] = self.result.get('duplicate_geometry_rejections_skipped', 0) + 1
                        continue
                    boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS if k != label]
                    self.gripper_geometry.check_pose(tool, r, opening, boxes, table_z=TABLE_Z, clearance_m=0.0005)
                    if label.startswith('arch_'):
                        from tower_contacts import check_open_arch
                        check_open_arch(self, tool, r, opening, center, objr, dims)
                    offset = r.T @ (center - tool)
                    relative = r.T @ objr
                    target = self.targets[label]
                    dest = target['position']
                    target_rotation = Rotation.from_euler('z', descriptor.get('goal_yaw_delta_deg', 0.0), degrees=True).as_matrix() @ target['rotation']
                    dest_r = target_rotation @ relative.T
                    high = self.transfer_height(label, center, dest)
                    if not pickup_only and (not descriptor.get('handoff_required')) and hasattr(self, 'physical_gripper_geometry'):
                        seat = dest + [0, 0, PROFILE['release_gap_m']] - dest_r @ offset
                        stage = 'placement_finger_geometry'
                        for gap in (self.close_gap(w), self.close_gap(w, 0.004)) if label.startswith('arch_') else (self.close_gap(w), self.close_gap(w, 0.004), 0.044):
                            self.physical_gripper_geometry.check_pose(seat, dest_r, gap, boxes, table_z=TABLE_Z, clearance_m=0.001)
                        self.physical_gripper_geometry.check_pose(seat + [0, 0, 0.08 if label.startswith('arch_') else 0.075], dest_r, 0.044, boxes, table_z=TABLE_Z, clearance_m=0.001)
                    stage = 'approach_above_block'
                    first = self.pickup_approach(arm, current, above, r, label)
                    stage = 'grasp_contact'
                    second = self.curobo_backend.plan_pose(arm.index, first[-1], tool, r, 'grasp_contact', label)
                    self.curobo_backend.plan_grip[arm.index] = self.close_gap(w)
                    q = second[-1]
                    if pickup_only:
                        stage = 'preflight_trial_lift'
                        with self.estimated_payload(label, arm, offset, relative):
                            lift = self.curobo_backend.plan_pose(arm.index, q, tool + [0, 0, 0.025], r, stage, label)
                        self.last_pick_plan = dict(arm=arm.index, end_joints=np.asarray(lift[-1]).copy(), end_grip=self.close_gap(w), scope='pickup_and_trial_lift')
                        self.last_grasp_key = key
                        record.update(passed=True, full_pick_place_route_planned=False, route_scope='measured approach, pinch and 25mm trial lift only')
                        self.result.setdefault('grasp_search', []).append(record)
                        print('GRASP_SELECTED', json.dumps(record), flush=True)
                        return (arm, grasp, r, w, opening, first)
                    if descriptor.get('handoff_required'):
                        flat = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]) if label.startswith('arch_') else objr.copy() if getattr(self.args, 'arch_grasp_location', 'edge') == 'edge' else Rotation.from_euler('z', -90 if arm.index == 0 else 90, degrees=True).as_matrix() @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
                        staged = np.array([0.0, -0.22, 1.0])
                        stager = flat @ relative.T
                        route = [(np.array([center[0], center[1], 0.86]) - r @ offset, r, 'preflight_handoff_lift'), (staged - stager @ offset, stager, 'preflight_handoff_stage')]
                        record['donor_stage_route_planned'] = True
                    else:
                        route = [(np.array([center[0], center[1], high]) - r @ offset, r, 'preflight_lift_clear'), (np.array([dest[0], dest[1], high]) - dest_r @ offset, dest_r, 'preflight_transfer'), (dest + [0, 0, 0.02] - dest_r @ offset, dest_r, 'seat_prealign'), (dest + [0, 0, PROFILE['release_gap_m']] - dest_r @ offset, dest_r, 'seat_contact')]
                    if not descriptor.get('handoff_required'):
                        route[1:1] = [(point - dest_r @ offset, dest_r, 'preflight_transfer_via') for point in self.transfer_waypoints(center, dest, high)]
                        route.insert(0, (tool + [0, 0, 0.025], r, 'preflight_trial_lift'))
                        with self.estimated_payload(label, arm, offset, relative):
                            for (point, rot, phase) in route:
                                stage = phase
                                q = self.curobo_backend.plan_pose(arm.index, q, point, rot, phase, label)[-1]
                    else:
                        for (point, rot, phase) in route:
                            stage = phase
                            q = self.curobo_backend.plan_pose(arm.index, q, point, rot, phase, label)[-1]
                    if not descriptor.get('handoff_required'):
                        with self.predicted_object_poses({label: (dest.copy(), target_rotation.copy())}):
                            if not label.startswith('arch_'):
                                stage = 'release_opening_sweep'
                                release_pose = arm.kine.fk(q)
                                release_grip = self.close_gap(w, 0.006) if label == 'top' else 0.044
                                geometry = getattr(self, 'physical_gripper_geometry', None)
                                self.check_release_opening(release_pose[:3, 3], release_pose[:3, :3], self.close_gap(w), release_grip, label)
                            if label.startswith('arch_'):
                                stage = 'release_contact_clear'
                                self.curobo_backend.plan_grip[arm.index] = self.close_gap(w, 0.004)
                                q = self.curobo_backend.plan_pose(arm.index, q, dest + [0, 0, PROFILE['release_gap_m'] + 0.02] - dest_r @ offset, dest_r, stage, label)[-1]
                                stage = 'retreat_empty'
                                q = self.curobo_backend.plan_pose(arm.index, q, dest + [0, 0, PROFILE['release_gap_m'] + 0.08] - dest_r @ offset, dest_r, stage, label)[-1]
                            elif label == 'top':
                                stage = 'release_contact_clear'
                                self.curobo_backend.plan_grip[arm.index] = release_grip
                                path = self.curobo_backend.plan_pose(arm.index, q, release_pose[:3, 3] + [0, 0, 0.06], release_pose[:3, :3], stage, label)
                                if hasattr(geometry, 'check_path'):
                                    geometry.check_path(path, arm.kine.fk, release_grip, [(k, *self.pose(k), self.dimensions[k]) for k in LABELS], table_z=TABLE_Z, minimum_steps=len(path))
                                q = path[-1]
                                raised = arm.kine.fk(q)
                                self.check_release_opening(raised[:3, 3], raised[:3, :3], release_grip, 0.044, label)
                            elif label == 'beam':
                                stage = 'release_contact_clear'
                                self.curobo_backend.plan_grip[arm.index] = 0.044
                                path = self.curobo_backend.plan_pose(arm.index, q, release_pose[:3, 3] + [0, 0, 0.06], release_pose[:3, :3], stage, label)
                                if hasattr(geometry, 'check_path'):
                                    geometry.check_path(path, arm.kine.fk, 0.044, [(k, *self.pose(k), self.dimensions[k]) for k in LABELS], table_z=TABLE_Z, minimum_steps=len(path))
                                q = path[-1]
                            self.curobo_backend.plan_grip[arm.index] = 0.044
                            stage = 'workspace_clearance'
                            (_, _, exit_path) = self.plan_work_zone_clearance(arm, q, dest_r, label)
                            q = exit_path[-1]
                    if descriptor.get('handoff_required'):
                        with self.curobo_backend.covers.configuration(arm.index, q, grip=self.close_gap(w)):
                            self.search_handoff(arm, label, staged, flat, preflight=True, donor_q=q, safe_pose=(tool + [0, 0, 0.025], r))
                        record['both_arm_handoff_preflight_passed'] = True
                    record['full_pick_place_route_planned'] = not descriptor.get('handoff_required', False)
                    record['route_scope'] = 'pickup, handoff and high transfer; seating rechecked live' if descriptor.get('handoff_required') else 'pickup, placement and empty departure'
                    self.last_pick_plan = dict(arm=arm.index, end_joints=np.asarray(q).copy(), end_grip=0.044, target_position=dest.copy(), target_rotation=target_rotation.copy())
                except RuntimeError as exc:
                    if any((k in str(exc).lower() for k in ['cuda error', 'out of memory', 'illegal memory', 'device-side'])):
                        raise
                    if stage == 'grasp_geometry' and geometry_key is not None:
                        geometry_rejections.add(geometry_key)
                    record.update(passed=False, error=str(exc), failure_stage=stage)
                    record['diagnostic'] = record_failure(self, exc, phase=stage, label=label, arm=arm.index)
                    self.result.setdefault('grasp_search', []).append(record)
                    print('GRASP_SEARCH', json.dumps({**record, 'error': str(exc)[:180]}), flush=True)
                    continue
                self.targets[label]['rotation'] = target_rotation
                if 'tower_targets' in self.result:
                    self.result['tower_targets'][label]['rotation'] = target_rotation.tolist()
                self.last_grasp_key = key
                record['passed'] = True
                self.result.setdefault('grasp_search', []).append(record)
                print('GRASP_SELECTED', json.dumps(record), flush=True)
                return (arm, grasp, r, w, opening, first)
        raise PlanningFailure(label + ': no collision-checked pickup route', retry_arm, 'pickup_search')

    def handoff_clearance_waypoint(self, receiver, rotation, gap):
        """Clear the table with the actual empty-hand attitude after a regrasp."""
        lowest = min((float((mesh.reshape(-1, 3) @ rotation.T)[:, 2].min()) for mesh in self.physical_gripper_geometry.meshes(gap).values()))
        return np.array([np.sign(receiver.kine.base[0, 3]) * 0.23, -0.3, max(0.9, TABLE_Z + 0.02 - lowest)])

    def plan_receiver_clearance_entry(self, receiver, current, outside, rotation, gap, boxes, label):
        """Prefer one checked move/turn to clearance over ten short rotations."""
        backend = self.curobo_backend
        backend.plan_grip[receiver.index] = gap
        clearance = receiver_handoff_clearance(outside)
        try:
            path = backend.plan_pose(receiver.index, current, clearance, rotation, 'handoff_receiver_stage_free', label)
            self.physical_gripper_geometry.check_path(path, receiver.kine.fk, gap, boxes, table_z=TABLE_Z, minimum_steps=len(path))
        except RuntimeError as exc:
            if any((k in str(exc).lower() for k in ['cuda error', 'out of memory', 'illegal memory', 'device-side'])):
                raise
            self.result.setdefault('handoff_clearance_entry_search', []).append(dict(label=label, combined=False, error=str(exc)))
        else:
            self.result.setdefault('handoff_clearance_entry_search', []).append(dict(label=label, combined=True, waypoints=len(path)))
            return path
        start = receiver.kine.fk(current)
        high = receiver_handoff_clearance(outside, 0.15)
        clear = backend.plan_pose(receiver.index, current, high, start[:3, :3], 'handoff_receiver_clearance', label)
        self.physical_gripper_geometry.check_path(clear, receiver.kine.fk, gap, boxes, table_z=TABLE_Z, minimum_steps=len(clear))
        pose = receiver.kine.fk(clear[-1])
        orient = backend.plan_handoff_orientation(receiver.index, clear[-1], pose[:3, 3], pose[:3, :3], clearance, rotation, label, gap, boxes)
        return np.r_[clear, orient[1:]]

    def search_handoff(self, donor, label, p, r, *, preflight=False, donor_q=None, safe_pose=None):
        receiver = self.arms[1 - donor.index]
        dims = self.dimensions[label]
        chosen = None
        offsets = edge_offsets(r, receiver.kine.base[0, 3], dims[0]) if getattr(self.args, 'arch_grasp_location', 'edge') == 'edge' else (0.026, -0.026, 0.03, -0.03) if donor.index == 0 else (-0.026, 0.026, -0.03, 0.03)
        angles = handoff_approach_angles(label)
        staggers = handoff_staggers(label)
        candidates = list(itertools.product(offsets, angles, (-1.0, 1.0), staggers))
        preferred = self.preferred_handoff.get(label)
        if preferred is not None:
            candidates.sort(key=lambda candidate: candidate != preferred)
        for (xoff, angle, sign, stagger) in candidates:
            direction = -r[:, 2] * math.cos(math.radians(angle)) - np.sign(xoff) * r[:, 0] * math.sin(math.radians(angle))
            rr = np.column_stack([direction, sign * r[:, 1], np.cross(direction, sign * r[:, 1])])
            tcp = p + r[:, 0] * xoff + r[:, 2] * dims[2] * 0.25 - np.array([0.0, 0.0, stagger])
            tool = tcp - rr @ TCP
            approach = tool + r[:, 0] * np.sign(xoff) * 0.05
            record = {'label': label, 'donor': donor.index, 'receiver': receiver.index, 'x_offset_m': xoff, 'jaw_sign': sign, 'approach_angle_deg': angle, 'stagger_m': stagger, 'before_pickup': label not in self.payload, 'full_route_preflight': preflight}
            try:
                current = receiver.robot.get_joint_positions()[receiver.arm]
                prefix = None
                if label == 'arch_blue':
                    start = receiver.kine.fk(current)
                    waypoint = self.handoff_clearance_waypoint(receiver, start[:3, :3], self.close_gap(dims[1], 0.006))
                    prefix = self.curobo_backend.plan_pose(receiver.index, current, waypoint, start[:3, :3], 'handoff_blue_clearance', label)
                    target_box = (label, p, r, dims)
                    self.physical_gripper_geometry.check_path(prefix, receiver.kine.fk, self.close_gap(dims[1], 0.006), self.curobo_backend.cover_boxes + [target_box], table_z=TABLE_Z, minimum_steps=len(prefix))
                    current = prefix[-1]
                q = receiver.kine.solve(approach, rr, current)
                receiver.kine.solve(tool, rr, q)
                receive_offset = rr.T @ (p - np.array([0.0, 0.0, stagger]) - tool)
                receive_relative = rr.T @ r
                goalr = self.targets[label]['rotation'] @ receive_relative.T
                goal = self.targets[label]['position'] - goalr @ receive_offset
                receiver.kine.solve(goal, goalr, q)
                self.curobo_backend.scene(receiver.index, label, 'grasp_handoff_contact')
                boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS if k != label] + self.curobo_backend.cover_boxes
                gap = self.close_gap(dims[1] + 2 * stagger, 0.006)
                self.physical_gripper_geometry.check_pose(tool, rr, gap, boxes, table_z=TABLE_Z, clearance_m=0.0005)
                from tower_contacts import check_open_arch
                check_open_arch(self, tool, rr, gap, p, r, dims)
                obstacle_boxes = self.curobo_backend.cover_boxes + [(label, p, r, dims)]
                outside = approach + np.array([np.sign(receiver.kine.base[0, 3]) * 0.02, 0.0, 0.035])
                if label.startswith('arch_'):
                    orient = self.plan_receiver_clearance_entry(receiver, current, outside, rr, gap, obstacle_boxes, label)
                else:
                    orient_position = receiver.kine.fk(current)[:3, 3]
                    orient = self.curobo_backend.plan_pose(receiver.index, current, orient_position, rr, 'handoff_receiver_orient', label)
                    self.physical_gripper_geometry.check_path(orient, receiver.kine.fk, gap, obstacle_boxes, table_z=TABLE_Z, minimum_steps=len(orient))
                if label.startswith('arch_'):
                    out_start = receiver.kine.fk(orient[-1])[:3, 3]
                    stage_parts = []
                    qstage = orient[-1]
                    for fraction in handoff_stage_fractions():
                        waypoint = out_start + (outside - out_start) * fraction
                        segment = self.curobo_backend.plan_pose(receiver.index, qstage, waypoint, rr, 'handoff_receiver_stage_free', label)
                        self.physical_gripper_geometry.check_path(segment, receiver.kine.fk, gap, obstacle_boxes, table_z=TABLE_Z, minimum_steps=len(segment))
                        stage_parts.append(segment if not stage_parts else segment[1:])
                        qstage = segment[-1]
                    out_path = np.concatenate(stage_parts)
                else:
                    out_path = self.curobo_backend.plan_pose(receiver.index, orient[-1], outside, rr, 'handoff_receiver_approach', label)
                self.physical_gripper_geometry.check_path(out_path, receiver.kine.fk, gap, self.curobo_backend.cover_boxes + [(label, p, r, dims)], table_z=TABLE_Z, minimum_steps=len(out_path))
                enter_parts = []
                qslide = out_path[-1]
                for fraction in (0.25, 0.5, 0.75, 1.0):
                    segment = self.curobo_backend.plan_pose(receiver.index, qslide, outside + (approach - outside) * fraction, rr, 'handoff_receiver_slide', label)
                    enter_parts.append(segment if not enter_parts else segment[1:])
                    qslide = segment[-1]
                enter = np.concatenate(enter_parts)
                self.physical_gripper_geometry.check_path(enter, receiver.kine.fk, gap, self.curobo_backend.cover_boxes + [(label, p, r, dims)], table_z=TABLE_Z, minimum_steps=len(enter))
                first = np.r_[orient, out_path[1:], enter[1:]]
                if prefix is not None:
                    first = np.r_[prefix, first[1:]]
                parts = []
                qcontact = first[-1]
                for fraction in np.linspace(0.2, 1.0, 5):
                    segment = self.curobo_backend.plan_pose(receiver.index, qcontact, approach + (tool - approach) * fraction, rr, 'grasp_handoff_contact', label)
                    self.physical_gripper_geometry.check_path(segment, receiver.kine.fk, gap, self.curobo_backend.cover_boxes + [(label, p, r, dims)], table_z=TABLE_Z, minimum_steps=len(segment))
                    parts.append(segment if not parts else segment[1:])
                    qcontact = segment[-1]
                second = np.concatenate(parts)
                if preflight:
                    old_payload = self.payload.get(label)
                    old_owner = self.payload_owner.get(label)
                    try:
                        self.payload[label] = (rr.T @ (p - np.array([0.0, 0.0, stagger]) - tool), rr.T @ r)
                        self.payload_owner[label] = receiver.index
                        self.preflight_handoff_exit(donor, receiver, label, donor_q, second[-1], tool, rr, p, r, safe_pose, stagger)
                    finally:
                        if old_payload is not None:
                            self.payload[label] = old_payload
                            self.payload_owner[label] = old_owner
                        else:
                            self.payload.pop(label, None)
                            self.payload_owner.pop(label, None)
            except RuntimeError as exc:
                if any((k in str(exc).lower() for k in ['cuda error', 'out of memory', 'illegal memory', 'device-side'])):
                    raise
                record.update(passed=False, error=str(exc))
                self.result.setdefault('handoff_search', []).append(record)
                print('HANDOFF_SEARCH', json.dumps(record), flush=True)
                continue
            record['passed'] = True
            self.result.setdefault('handoff_search', []).append(record)
            self.preferred_handoff[label] = (xoff, angle, sign, stagger)
            chosen = (tool, rr, gap, first, second, stagger)
            break
        if chosen is None:
            raise PlanningFailure(label + ': no collision-checked receiver handoff route', donor.index, 'handoff_search')
        return chosen

    def plan_handoff_donor_return(self, donor, label, current, p, r):
        backend = self.curobo_backend
        backend.plan_grip[donor.index] = 0.044
        active = self.active_label
        self.active_label = None
        try:
            path = backend.plan_joints(donor.index, current, self.parking[donor.index], 'handoff_donor_return_home')
            self.physical_gripper_geometry.check_path(path, donor.kine.fk, 0.044, backend.cover_boxes + [(label, p, r, self.dimensions[label])], table_z=TABLE_Z, minimum_steps=len(path))
            return path
        finally:
            self.active_label = active

    def plan_handoff_donor_exit(self, donor, label, current, p, r, safe_pose):
        """Pull the open fingers clear, then return straight to initial joints.

  safe_pose is retained for callers' compatibility; never return to the old
  pickup pose between handing off the piece and parking the empty arm.
  """
        from carry_routes import validate_combined_travel
        backend = self.curobo_backend
        backend.plan_grip[donor.index] = 0.044
        start = donor.kine.fk(current)
        clear_position = start[:3, 3] + [np.sign(donor.kine.base[0, 3]) * 0.07, 0, 0]
        clear = backend.plan_pose(donor.index, current, clear_position, start[:3, :3], 'handoff_donor_clear', label)
        boxes = backend.cover_boxes + [(label, p, r, self.dimensions[label])]
        self.physical_gripper_geometry.check_path(clear, donor.kine.fk, 0.044, boxes, table_z=TABLE_Z, minimum_steps=len(clear))
        retreat = self.plan_handoff_donor_return(donor, label, clear[-1], p, r)
        validate_combined_travel([clear, retreat])
        return (clear, retreat)

    def preflight_handoff_exit(self, donor, receiver, label, donor_q, receiver_q, tool, rr, p, r, safe_pose, stagger):
        """Predict both arms without changing USD or advancing physics."""
        backend = self.curobo_backend
        with backend.covers.configuration(receiver.index, receiver_q, grip=self.close_gap(self.dimensions[label][1])), self.predicted_object_poses({label: (p, r)}):
            (clear, retreat) = self.plan_handoff_donor_exit(donor, label, donor_q, p, r, safe_pose)
        offset = rr.T @ (p - np.array([0.0, 0.0, stagger]) - tool)
        relative = rr.T @ r
        target = self.targets[label]
        goalr = target['rotation'] @ relative.T
        after_lift = p + np.array([0.0, 0.0, 0.015 - stagger])
        high = self.transfer_height(label, after_lift, target['position'])
        with backend.covers.configuration(donor.index, retreat[-1], grip=0.044):
            q = receiver_q
            route = [(tool + [0, 0, 0.015], rr, 'handoff_trial_lift'), (np.array([p[0], p[1], high]) - rr @ offset, rr, 'preflight_lift_clear'), (np.r_[target['position'][:2], high] - goalr @ offset, goalr, 'preflight_transfer'), (target['position'] + [0, 0, 0.02] - goalr @ offset, goalr, 'seat_prealign'), (target['position'] + [0, 0, PROFILE['release_gap_m']] - goalr @ offset, goalr, 'seat_contact')]
            self.result['handoff_preflight_scope'] = 'pickup, handoff and transfer checked; every seating segment collision-planned from measured state before execution'
            for (point, rot, phase) in route[:3]:
                q = backend.plan_pose(receiver.index, q, point, rot, phase, label)[-1]

    def handoff_arch(self, donor, label, opening):
        """Real two-gripper handoff: preserve the flat pose before receiver rotation."""
        receiver = self.arms[1 - donor.index]
        (safe_p, safe_r) = donor.pose()
        (offset, relative) = self.payload[label]
        (p, r) = self.pose(label)
        flat = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]) if label.startswith('arch_') else r.copy() if getattr(self.args, 'arch_grasp_location', 'edge') == 'edge' else Rotation.from_euler('z', -90 if donor.index == 0 else 90, degrees=True).as_matrix() @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        donor_r = flat @ relative.T
        self.move(donor, np.array([p[0], p[1], 0.86]) - r @ relative.T @ offset, r @ relative.T, 'handoff_lift', label)
        self.move(donor, np.array([0.0, -0.22, 1.0]) - donor_r @ offset, donor_r, 'handoff_stage', label)
        (p, r) = self.pose(label)
        dims = self.dimensions[label]
        chosen = self.search_handoff(donor, label, p, r, preflight=True, donor_q=donor.robot.get_joint_positions()[donor.arm], safe_pose=(safe_p, safe_r))
        (tool, rr, gap, first, second, stagger) = chosen
        receiver.target = label
        receiver.gripper_target = gap
        receiver.command(receiver.robot.get_joint_positions()[receiver.arm], gap)
        self.move(receiver, receiver.kine.fk(first[-1])[:3, 3], rr, 'handoff_receiver_approach', label, path=first)
        self.move(receiver, tool, rr, 'grasp_handoff_contact', label, path=second)
        receiver.mark('grasp_handoff_preload')
        receiver.gripper_target = self.close_gap(dims[1] + 2 * stagger) - 0.0015
        receiver.command(receiver.robot.get_joint_positions()[receiver.arm], receiver.gripper_target)
        self.wait(0.06)
        (before, br) = self.pose(label)
        self.payload_owner[label] = None
        self.holding.discard((donor.index, label))
        donor.mark('handoff_donor_release')
        donor.gripper_target = min(0.044, float(np.mean(np.abs(donor.robot.get_joint_positions()[donor.grip]))) + 0.004)
        donor.command(donor.robot.get_joint_positions()[donor.arm], donor.gripper_target)
        receiver.mark('grasp_handoff_close')
        receiver.gripper_target = 0.0
        receiver.command(receiver.robot.get_joint_positions()[receiver.arm], 0.0)
        self.wait(PROFILE['close_wait_s'])
        jaw = float(np.mean(np.abs(receiver.robot.get_joint_positions()[receiver.grip])))
        if jaw < 0.0015:
            raise RuntimeError(label + ': empty receiver in handoff')
        (p, r) = self.pose(label)
        drop = float(before[2] - p[2])
        xy = float(np.linalg.norm(p[:2] - before[:2]))
        angle = float(np.degrees(Rotation.from_matrix(r @ br.T).magnitude()))
        if not -0.003 <= drop <= stagger + 0.008 or xy > 0.004 or angle > 6:
            raise RuntimeError(f'{label}: handoff reseating failed drop={drop:.4f}m xy={xy:.4f}m angle={angle:.1f}deg')
        self.holding.add((receiver.index, label))
        self.wait(0.04)
        (p, r) = self.pose(label)
        (tp, tr) = receiver.pose()
        self.payload[label] = (tr.T @ (p - tp), tr.T @ r)
        self.payload_owner[label] = receiver.index
        donor.gripper_target = 0.044
        donor.command(donor.robot.get_joint_positions()[donor.arm], 0.044)
        for _ in range(round(0.8 / self.physics_dt)):
            self.step()
            if np.min(np.abs(donor.robot.get_joint_positions()[donor.grip])) > 0.038:
                break
        else:
            raise RuntimeError(label + ': donor fingers did not clear handoff')
        self.curobo_backend.plan_grip[donor.index] = 0.044
        (p, r) = self.pose(label)
        (clear, retreat) = self.plan_handoff_donor_exit(donor, label, donor.robot.get_joint_positions()[donor.arm], p, r, (safe_p, safe_r))
        clear_pose = donor.kine.fk(clear[-1])
        self.move(donor, clear_pose[:3, 3], clear_pose[:3, :3], 'handoff_donor_clear', label, path=clear)
        donor.target = None
        (p, r) = self.pose(label)
        retreat = self.plan_handoff_donor_return(donor, label, donor.robot.get_joint_positions()[donor.arm], p, r)
        from carry_routes import validate_combined_travel
        validate_combined_travel([clear, retreat])
        self.follow(donor, retreat, 'handoff_donor_return_home')
        (before_lift, _) = self.pose(label)
        (tp, tr) = receiver.pose()
        self.move(receiver, tp + [0, 0, 0.015], tr, 'handoff_trial_lift', label)
        (after_lift, _) = self.pose(label)
        receive_rise = float(after_lift[2] - before_lift[2])
        if receive_rise < 0.01:
            raise RuntimeError(label + ': receiver failed physical handoff lift')
        self.active_arm = receiver
        self.result.setdefault('physical_handoffs', []).append({'label': label, 'donor': donor.index, 'receiver': receiver.index, 'receiver_finger_joint_m': jaw, 'vertical_stagger_m': stagger, 'reseating_drop_m': drop, 'receiver_trial_rise_m': receive_rise, 'no_attachment': True})
        return receiver

    def check_release_opening(self, position, rotation, start, end, label):
        """Check the swept opening against every other actual or predicted piece."""
        geometry = getattr(self, 'physical_gripper_geometry', None) or self.gripper_geometry
        boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS if k != label]
        for gap in np.linspace(start, end, max(2, int(np.ceil(abs(end - start) / 0.001)) + 1)):
            geometry.check_pose(position, rotation, float(gap), boxes, table_z=TABLE_Z, clearance_m=0.0005)

    def yield_other_arm(self, working_arm, label, continuation=None):
        """Physically park the empty arm, keeping the working arm and all pieces fixed.

  When recovering a rejected departure, check that departure against the
  predicted yielding endpoint before executing either arm. Replan it again
  from measured states afterwards; no virtual configuration is executed.
  """
        other = self.arms[1 - working_arm.index]
        backend = self.curobo_backend
        if any((index == other.index for (index, _) in self.holding)) or other.index in self.payload_owner.values():
            raise PlanningFailure(label + ': cannot yield an arm holding a piece', other.index, 'other_arm_yield')
        current = other.robot.get_joint_positions()[other.arm].copy()
        if continuation is None and np.max(np.abs(current - self.parking[other.index])) < 0.006:
            return
        grip = max(other.gripper_target, float(np.max(np.abs(other.robot.get_joint_positions()[other.grip]))))
        parking_pose = other.kine.fk(self.parking[other.index])
        (_, rotation) = other.pose()
        side = np.sign(other.kine.base[0, 3])
        candidates = [('parking', None, None)]
        candidates.extend((('outside', np.array([side * x, y, z]), r) for (x, y, z) in ((0.38, -0.35, 1.12), (0.42, -0.3, 1.2), (0.34, -0.45, 1.04)) for r in (parking_pose[:3, :3], rotation)))
        for (name, point, orientation) in candidates:
            record = dict(label=label, working_arm=working_arm.index, yielding_arm=other.index, candidate=name, passed=False, executed=False)
            if point is not None:
                record['position_m'] = point.tolist()
            self.result.setdefault('other_arm_yields', []).append(record)
            active = self.active_label
            backend._pose_cache = []
            try:
                self.active_label = None
                backend.plan_grip[other.index] = grip
                if point is None:
                    path = backend.plan_joints(other.index, current, self.parking[other.index], 'other_arm_yield')
                    backend.scene(other.index, None, 'other_arm_yield')
                else:
                    path = backend.plan_pose(other.index, current, point, orientation, 'other_arm_yield', None)
                boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS]
                self.physical_gripper_geometry.check_path(path, other.kine.fk, grip, boxes + backend.cover_boxes, table_z=TABLE_Z, minimum_steps=len(path))
                self.active_label = active
                if continuation is not None:
                    with backend.covers.configuration(other.index, path[-1], grip):
                        backend._pose_cache = []
                        continuation()
                    record['departure_preflight_passed'] = True
            except RuntimeError as exc:
                if device_failure(exc):
                    raise
                record['error'] = str(exc)
                continue
            finally:
                self.active_label = active
                backend._pose_cache = []
            self.follow(other, path, 'other_arm_yield')
            record.update(passed=True, executed=True, measured_joints_rad=other.robot.get_joint_positions()[other.arm].tolist())
            return
        raise PlanningFailure(label + ': no checked other-arm yielding route', other.index, 'other_arm_yield')

    def plan_departure_with_yield(self, arm, label, planner):
        """Recover planning/mesh rejection before motion, never motor errors."""
        try:
            return planner()
        except RuntimeError as exc:
            if device_failure(exc):
                raise
            self.result.setdefault('departure_yield_recoveries', []).append(dict(label=label, arm=arm.index, error=str(exc)))
        self.yield_other_arm(arm, label, continuation=planner)
        self.curobo_backend._pose_cache = []
        return planner()

    def depart_to_pose(self, arm, label, point, rotation, phase):

        def plan():
            backend = self.curobo_backend
            backend.plan_grip[arm.index] = arm.gripper_target
            active = self.active_label
            self.active_label = None
            try:
                path = backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], point, rotation, phase, None)
            finally:
                self.active_label = active
            boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS]
            self.physical_gripper_geometry.check_path(path, arm.kine.fk, arm.gripper_target, boxes + backend.cover_boxes, table_z=TABLE_Z, minimum_steps=len(path))
            return path
        path = self.plan_departure_with_yield(arm, label, plan)
        self.move(arm, point, rotation, phase, None, path=path)

    def plan_work_zone_clearance(self, arm, current, rotation, label):
        """Use the same empty-hand route search in preflight and real execution."""
        boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS]
        self.curobo_backend.plan_grip[arm.index] = 0.044
        parking_rotation = arm.kine.fk(self.parking[arm.index])[:3, :3]
        tower_top = max((p[2] + (np.abs(r) @ dims)[2] / 2 for (_, p, r, dims) in boxes))
        high = max(1.12, tower_top + 0.12)
        clear_heights = ((-0.35, high), (-0.2, high), (-0.3, high + 0.08), (-0.15, high + 0.08), (-0.35, 0.98), (-0.2, 0.98), (-0.3, 1.04))
        for ((y, z), clear_rotation) in itertools.product(clear_heights, (rotation, parking_rotation)):
            point = np.array([np.sign(arm.kine.base[0, 3]) * 0.27, y, z])
            record = {'after': label, 'arm': arm.index, 'position_m': point.tolist(), 'rotation': clear_rotation.tolist()}
            try:
                path = self.curobo_backend.plan_pose(arm.index, current, point, clear_rotation, 'workspace_clearance', None)
                geometry = getattr(self, 'physical_gripper_geometry', None)
                if hasattr(geometry, 'check_path'):
                    geometry.check_path(path, arm.kine.fk, 0.044, boxes + self.curobo_backend.cover_boxes, table_z=TABLE_Z, minimum_steps=len(path))
            except RuntimeError as exc:
                if any((k in str(exc).lower() for k in ['cuda error', 'out of memory', 'illegal memory', 'device-side'])):
                    raise
                record.update(passed=False, error=str(exc))
                self.result.setdefault('workspace_clearance_search', []).append(record)
                continue
            record['passed'] = True
            self.result.setdefault('workspace_clearance_search', []).append(record)
            return (point, clear_rotation, path)
        raise RuntimeError(label + ': no safe short workspace clearance')

    def clear_work_zone(self, arm, label):
        """Short empty-hand clearance; never a return to the initial joint pose."""
        (_, rotation) = arm.pose()
        (point, clear_rotation, path) = self.plan_departure_with_yield(arm, label, lambda : self.plan_work_zone_clearance(arm, arm.robot.get_joint_positions()[arm.arm], rotation, label))
        self.move(arm, point, clear_rotation, 'workspace_clearance', path=path)

    def clear_after_release(self, arm, label):
        """Lift the released beam clear of its supports before lateral retreat."""
        if label == 'beam':
            (tp, tr) = arm.pose()
            self.depart_to_pose(arm, label, tp + [0, 0, 0.06], tr, 'release_contact_clear')
        if label != 'top':
            self.clear_work_zone(arm, label)

    def release_top_piece(self, arm, label, width):
        """Release the final piece before opening fully, clear of the tower."""
        self.holding.discard((arm.index, label))
        (tp, tr) = arm.pose()
        opening = self.close_gap(width, 0.006)
        self.check_release_opening(tp, tr, float(np.min(np.abs(arm.robot.get_joint_positions()[arm.grip]))), opening, label)
        arm.gripper_target = opening
        arm.command(arm.robot.get_joint_positions()[arm.arm], arm.gripper_target)
        self.payload.pop(label, None)
        self.payload_owner.pop(label, None)
        opened = False
        for _ in range(round(0.5 / self.physics_dt)):
            self.step()
            if np.min(np.abs(arm.robot.get_joint_positions()[arm.grip])) >= arm.gripper_target - 0.0015:
                opened = True
                break
        if not opened:
            raise RuntimeError(label + ': fingers did not release before tower departure')
        self.wait(PROFILE['release_wait_s'])
        (tp, tr) = arm.pose()
        self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
        self.depart_to_pose(arm, label, tp + [0, 0, 0.06], tr, 'release_contact_clear')
        (tp, tr) = arm.pose()
        self.check_release_opening(tp, tr, arm.gripper_target, 0.044, label)
        arm.mark('release_full_open')
        arm.gripper_target = 0.044
        arm.command(arm.robot.get_joint_positions()[arm.arm], 0.044)
        for _ in range(round(0.5 / self.physics_dt)):
            self.step()
            if np.min(np.abs(arm.robot.get_joint_positions()[arm.grip])) > 0.04:
                break
        else:
            raise RuntimeError(label + ': real fingers did not open before tower departure')
        self.wait(0.08)
        arm.target = None
        self.active_label = None
        self.clear_work_zone(arm, label)

    def return_home(self, arm, planning_only=False):
        """Preflight an empty-hand return, including an intermediate pose if needed."""
        backend = self.curobo_backend
        goal = self.parking[arm.index]
        boxes = [(label, *self.pose(label), self.dimensions[label]) for label in LABELS]

        def checked_joint_return(current):
            path = backend.plan_joints(arm.index, current, goal, 'return_to_origin')
            self.physical_gripper_geometry.check_path(path, arm.kine.fk, 0.044, boxes + backend.cover_boxes, table_z=TABLE_Z, minimum_steps=len(path))
            return path
        try:
            path = checked_joint_return(arm.robot.get_joint_positions()[arm.arm])
        except RuntimeError as exc:
            if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                raise
            self.result.setdefault('home_route_search', []).append({'arm': arm.index, 'direct': False, 'error': str(exc)})
        else:
            if planning_only:
                return path[-1]
            self.follow(arm, path, 'return_to_origin')
            self.result['final_home_count'] += 1
            return
        parking_pose = arm.kine.fk(goal)
        (_, current_rotation) = arm.pose()
        side = np.sign(arm.kine.base[0, 3])
        candidates = [(parking_pose[:3, 3], parking_pose[:3, :3])]
        candidates.extend(((np.array([side * 0.27, y, z]), rotation) for (y, z) in [(-0.35, 0.98), (-0.2, 0.98), (-0.3, 1.04)] for rotation in [parking_pose[:3, :3], current_rotation]))
        for (point, rotation) in candidates:
            record = {'arm': arm.index, 'position_m': point.tolist(), 'rotation': rotation.tolist()}
            try:
                current = arm.robot.get_joint_positions()[arm.arm]
                backend.plan_grip[arm.index] = 0.044
                first = backend.plan_pose(arm.index, current, point, rotation, 'preflight_return_to_origin')
                self.physical_gripper_geometry.check_path(first, arm.kine.fk, 0.044, boxes + backend.cover_boxes, table_z=TABLE_Z, minimum_steps=len(first))
                checked_joint_return(first[-1])
            except RuntimeError as exc:
                if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                record.update(passed=False, error=str(exc))
                self.result.setdefault('home_route_search', []).append(record)
                continue
            if planning_only:
                return goal.copy()
            self.move(arm, point, rotation, 'home_clearance', path=first)
            try:
                path = checked_joint_return(arm.robot.get_joint_positions()[arm.arm])
            except RuntimeError as exc:
                if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                record.update(passed=False, error='Measured endpoint: ' + str(exc))
                self.result.setdefault('home_route_search', []).append(record)
                continue
            self.follow(arm, path, 'return_to_origin')
            self.result['final_home_count'] += 1
            record['passed'] = True
            self.result.setdefault('home_route_search', []).append(record)
            return
        raise RuntimeError('No collision-checked final return for arm ' + str(arm.index))

    def recover_failed_grasp(self, arm, label, tool, rotation, reason):
        self.holding.discard((arm.index, label))
        self.move(arm, tool, rotation, 'grasp_recovery_lower', label)
        arm.gripper_target = 0.044
        arm.command(arm.robot.get_joint_positions()[arm.arm], 0.044)
        self.wait(0.12)
        self.move(arm, tool + [0, 0, 0.035], rotation, 'grasp_recovery_retreat', label)
        arm.target = None
        if not hasattr(self, 'rejected_grasps'):
            self.rejected_grasps = set()
        self.rejected_grasps.add(self.last_grasp_key)
        record_failure(self, RuntimeError(reason), phase='trial_lift', label=label, arm=arm.index)
        if not hasattr(self, 'pickup_retry_arm'):
            self.pickup_retry_arm = {}
        self.pickup_retry_arm[label] = 1 - arm.index
        raise RetryableGraspFailure(reason)

    def audit_other_arm(self, label, failed_arm, source, error):
        """Always attempt the other hand's native pickup plan, even if rollback fails."""
        other = 1 - failed_arm.index
        record = dict(label=label, failed_arm=failed_arm.index, retry_arm=other, phase=getattr(error, 'phase', None), error=str(error), planning_attempted=True, object_held=label in self.payload, passed=False)
        self.result.setdefault('other_arm_planning_attempts', []).append(record)
        old_retry = getattr(self, 'pickup_retry_arm', {}).copy()
        self.pickup_retry_arm = {**old_retry, label: other}
        old_grip = self.curobo_backend.plan_grip.copy()
        old_payload = self.payload.pop(label, None)
        owner = self.payload_owner.pop(label, None)
        old_target = copy.deepcopy(self.targets[label])
        old_active = self.active_label
        saved = {key: getattr(self, key) for key in ('last_grasp_key', 'last_pick_plan') if hasattr(self, key)}
        try:
            self.active_label = label
            self.curobo_backend._pose_cache = []
            with self.predicted_object_poses({label: source}):
                (chosen, *_) = self.choose_pick(label, pickup_only=True)
            record.update(passed=True, selected_arm=chosen.index)
        except RuntimeError as exc:
            if device_failure(exc):
                raise
            record['planning_error'] = str(exc)
        finally:
            if old_payload is not None:
                self.payload[label] = old_payload
            if owner is not None:
                self.payload_owner[label] = owner
            self.pickup_retry_arm = old_retry
            self.targets[label] = old_target
            self.active_label = old_active
            self.curobo_backend.plan_grip = old_grip
            self.curobo_backend._pose_cache = []
            for key in ('last_grasp_key', 'last_pick_plan'):
                if key in saved:
                    setattr(self, key, saved[key])
                elif hasattr(self, key):
                    delattr(self, key)
        return record

    def return_held_piece_for_retry(self, arm, label, source):
        """Real, checked put-back at the measured pre-pick pose; no pose commands."""
        from carry_routes import payload_route_candidates, validate_combined_travel
        (center, rotation) = self.pose(label)
        (p, r) = source
        (offset, relative) = self.payload[label]
        goalr = r @ relative.T
        start_r = arm.pose()[1]
        height = self.transfer_height(label, center, p)
        bounds = (np.minimum(center[:2], p[:2]) - 0.1, np.maximum(center[:2], p[:2]) + 0.1)
        routes = payload_route_candidates(center, p, start_r, goalr, height, bounds, arm.kine.base[:2, 3])
        selected = None
        errors = []
        for route in routes:
            waypoints = [*route['waypoints'], (p + [0, 0, 0.025], goalr, 'retry_putback_prealign'), (p, goalr, 'retry_putback_contact')]
            q = arm.robot.get_joint_positions()[arm.arm]
            paths = []
            try:
                self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
                for (c, rot, phase) in waypoints:
                    path = self.curobo_backend.plan_pose(arm.index, q, c - rot @ offset, rot, phase, label)
                    paths.append(path)
                    q = path[-1]
                validate_combined_travel(paths)
                with self.predicted_object_poses({label: source}):
                    self.check_release_opening(p - goalr @ offset, goalr, arm.gripper_target, 0.044, label)
                selected = waypoints
                break
            except RuntimeError as exc:
                if device_failure(exc):
                    raise
                errors.append(str(exc))
        if selected is None:
            raise RuntimeError(label + ': no safe physical put-back route: ' + str(errors))
        executed = []
        for (c, rot, phase) in selected:
            q = arm.robot.get_joint_positions()[arm.arm]
            path = self.curobo_backend.plan_pose(arm.index, q, c - rot @ offset, rot, phase, label)
            validate_combined_travel([*executed, path])
            self.move(arm, c - rot @ offset, rot, phase, label, path=path)
            executed.append(path)
        (actual, ar) = self.pose(label)
        if np.linalg.norm(actual - p) > 0.004 or Rotation.from_matrix(ar @ r.T).magnitude() > math.radians(4):
            raise RuntimeError(label + ': put-back pose did not converge')
        self.holding.discard((arm.index, label))
        arm.gripper_target = 0.044
        arm.command(arm.robot.get_joint_positions()[arm.arm], 0.044)
        self.payload.pop(label, None)
        self.payload_owner.pop(label, None)
        self.wait(0.12)
        for _ in range(max(1, round(0.5 / self.physics_dt))):
            if np.min(np.abs(arm.robot.get_joint_positions()[arm.grip])) > 0.04:
                break
            self.step()
        else:
            raise RuntimeError(label + ': put-back fingers failed to release')
        if label in self.lifted:
            self.lifted.remove(label)
        self.result.setdefault('physical_putbacks', []).append(dict(label=label, arm=arm.index, passed=True))

    def place_one(self, label, intermediate=False):
        source = tuple((np.asarray(v).copy() for v in self.pose(label)))
        for attempt in range(2):
            try:
                value = self._place_one(label, intermediate)
                getattr(self, 'pickup_retry_arm', {}).pop(label, None)
                return value
            except RetryableGraspFailure as exc:
                self.result.setdefault('grasp_recoveries', []).append(dict(label=label, attempt=attempt + 1, error=str(exc)))
                if attempt:
                    raise
            except PlanningFailure as exc:
                if device_failure(exc):
                    raise
                arm = next((a for a in self.arms if a.index == self.payload_owner.get(label)), None)
                if arm is None:
                    arm = getattr(self, 'active_arm', None)
                if arm is None:
                    raise
                if attempt:
                    raise
                self.audit_other_arm(label, arm, source, exc)
                if label in self.placed:
                    raise
                if label not in self.payload and (not any((name == label for (_, name) in self.holding))):
                    (p, r) = self.pose(label)
                    if np.linalg.norm(p - source[0]) > 0.006 or Rotation.from_matrix(r @ source[1].T).magnitude() > math.radians(5):
                        raise
                if label in self.payload:
                    self.return_held_piece_for_retry(arm, label, source)
                elif (arm.index, label) in self.holding:
                    (p, r) = self.pose(label)
                    (tp, tr) = arm.pose()
                    self.payload[label] = (tr.T @ (p - tp), tr.T @ r)
                    self.payload_owner[label] = arm.index
                    self.return_held_piece_for_retry(arm, label, source)
                try:
                    self.abort_empty_pickup_for_other_arm(arm, label, exc)
                except RetryableGraspFailure:
                    pass

    def move_to_grasp_contact(self, arm, tool, rotation, label):
        """A rejected empty-hand solve may switch arms; execution faults may not."""
        self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
        try:
            path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], tool, rotation, 'grasp_contact', label)
        except RuntimeError as exc:
            if any((k in str(exc).lower() for k in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                raise
            self.audit_other_arm(label, arm, tuple((np.asarray(v).copy() for v in self.pose(label))), exc)
            self.abort_empty_pickup_for_other_arm(arm, label, exc)
            raise
        self.move(arm, tool, rotation, 'grasp_contact', label, path=path)

    def abort_empty_pickup_for_other_arm(self, arm, label, error):
        if label in self.payload or (arm.index, label) in self.holding:
            raise RuntimeError('Cannot switch pickup arms while holding ' + label) from error
        (before, before_r) = self.pose(label)
        record = dict(label=label, failed_arm=arm.index, retry_arm=1 - arm.index, error=str(error), retreat_completed=False, object_untouched=False)
        self.result.setdefault('pickup_arm_failovers', []).append(record)
        self.active_label = None
        arm.target = None
        geometry = self.physical_gripper_geometry
        current = arm.robot.get_joint_positions()[arm.arm]
        (_, rotation) = arm.pose()
        side = np.sign(arm.kine.base[0, 3])
        last_error = None
        for (y, z) in [(-0.35, 0.98), (-0.35, 1.04), (-0.3, 1.12)]:
            point = np.array([side * 0.27, y, z])
            self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
            try:
                path = self.curobo_backend.plan_pose(arm.index, current, point, rotation, 'pickup_abort_clearance', None)
                boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS] + self.curobo_backend.cover_boxes
                geometry.check_path(path, arm.kine.fk, arm.gripper_target, boxes, table_z=TABLE_Z, minimum_steps=len(path))
            except RuntimeError as exc:
                if any((k in str(exc).lower() for k in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                last_error = exc
                continue
            self.move(arm, point, rotation, 'pickup_abort_clearance', path=path)
            (after, after_r) = self.pose(label)
            if np.linalg.norm(after - before) > 0.004 or Rotation.from_matrix(after_r @ before_r.T).magnitude() > math.radians(4):
                raise RuntimeError(label + ': object moved during empty pickup recovery') from error
            (tp, tr) = arm.pose()
            q = arm.robot.get_joint_positions()[arm.arm]
            boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS] + self.curobo_backend.cover_boxes
            for gap in np.linspace(arm.gripper_target, 0.044, 6):
                geometry.check_pose(tp, tr, float(gap), boxes, table_z=TABLE_Z, clearance_m=0.0005)
                if hasattr(self.curobo_backend, 'self_collision'):
                    self.curobo_backend.self_collision.check(arm.index, np.asarray([q]), float(gap), 'pickup_abort_open')
            arm.gripper_target = 0.044
            arm.command(q, 0.044)
            self.wait(0.12)
            for _ in range(max(1, round(0.4 / self.physics_dt))):
                if np.min(np.abs(arm.robot.get_joint_positions()[arm.grip])) > 0.04:
                    break
                self.step()
            else:
                raise RuntimeError(label + ': failed pickup arm did not reopen before retry')
            record.update(retreat_completed=True, object_untouched=True, failed_arm_released=True)
            if not hasattr(self, 'rejected_grasps'):
                self.rejected_grasps = set()
            self.rejected_grasps.add(self.last_grasp_key)
            if not hasattr(self, 'pickup_retry_arm'):
                self.pickup_retry_arm = {}
            self.pickup_retry_arm[label] = 1 - arm.index
            raise RetryableGraspFailure(label + ': empty-hand contact plan rejected; cleared for other arm') from error
        record['retreat_error'] = str(last_error)
        raise RuntimeError(label + ': cannot safely clear failed pickup arm') from error

    def check_contact_escape_path(self, path, index, grip, boxes):
        """Allow only upward egress from existing sub-millimetre table clearance."""
        from core.common.curobo_planning import resample_path
        path = np.asarray(path)
        samples = resample_path(path, max(len(path), 120))
        poses = [self.arms[index].kine.fk(q) for q in samples]
        meshes = self.physical_gripper_geometry.meshes(grip)
        lows = np.array([min((float((mesh.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3])[:, 2].min()) for mesh in meshes.values())) for T in poses])
        points = np.array([T[:3, 3] for T in poses])
        angles = np.array([Rotation.from_matrix(T[:3, :3] @ poses[0][:3, :3].T).magnitude() for T in poses])
        if lows[0] < TABLE_Z - 0.00025 or lows.min() < TABLE_Z - 0.00025 or lows.min() < lows[0] - 0.0001 or (np.diff(lows).min(initial=0) < -0.0001) or (lows[-1] < TABLE_Z + 0.001):
            raise RuntimeError('Contact escape does not monotonically restore table clearance')
        if np.linalg.norm(points[:, :2] - points[0, :2], axis=1).max() > 0.003 or angles.max() > 0.01:
            raise RuntimeError('Contact escape is not a vertical fixed-attitude retreat')
        self.physical_gripper_geometry.check_path(path, self.arms[index].kine.fk, grip, boxes, table_z=min(TABLE_Z, float(lows[0])) - 0.001, minimum_steps=len(path))
        self.result.setdefault('contact_escape_validations', []).append({'initial_finger_table_gap_m': float(lows[0] - TABLE_Z), 'minimum_finger_table_gap_m': float(lows.min() - TABLE_Z), 'final_finger_table_gap_m': float(lows[-1] - TABLE_Z), 'max_xy_drift_m': float(np.linalg.norm(points[:, :2] - points[0, :2], axis=1).max()), 'max_orientation_change_rad': float(angles.max()), 'scope': 'Only existing table clearance below 1mm at start; strict non-penetration and upward egress; all other obstacle and native self collision checks retained'})

    def release_arch_above_table(self, arm, label, target, width, intermediate=False, upright_regrasp=False):
        """Plan a measured upright release without entering the observed wrist stall."""
        for height in (0.001, 0.002, 0.003, 0.004, 0.006, 0.01, 0.02, 0.035, 0.055, 0.075, 0.095):
            (p, r) = self.pose(label)
            (tp, tr) = arm.pose()
            (offset, relative) = (tr.T @ (p - tp), tr.T @ r)
            self.payload[label] = (offset, relative)
            self.payload_owner[label] = arm.index
            rotation = target['rotation'] @ relative.T
            point = target['position'] + [0, 0, height] - rotation @ offset
            record = dict(label=label, release_clearance_m=height)
            try:
                boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS if k != label]
                self.physical_gripper_geometry.check_pose(point, rotation, self.close_gap(width, 0.012), boxes, table_z=TABLE_Z, clearance_m=0.001)
                self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
                path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], point, rotation, 'seat_clearance_release', label)
                record['maximum_joint4_rad'] = float(np.asarray(path)[:, 3].max())
                record['maximum_joint2_rad'] = float(np.asarray(path)[:, 1].max())
                if record['maximum_joint4_rad'] > 1.75:
                    raise RuntimeError('Release route enters observed low-wrist stall region')
                if record['maximum_joint2_rad'] > 2.15:
                    raise RuntimeError('Release route enters observed loaded-shoulder stall region')
            except RuntimeError as exc:
                if any((s in str(exc).lower() for s in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                record.update(passed=False, error=str(exc))
                self.result.setdefault('arch_release_clearance_search', []).append(record)
                continue
            record['passed'] = True
            self.result.setdefault('arch_release_clearance_search', []).append(record)
            self.move(arm, point, rotation, 'seat_clearance_release', label, path=path)
            was_placed = label in self.placed
            if not self.contact_seat_recovery(arm, label, target, width, None, planned=True):
                raise RuntimeError(label + ': measured safe-height release approach failed')
            if intermediate and (not was_placed):
                self.placed.remove(label)
            return
        raise PlanningFailure(label + ': no collision-checked safe-height arch release route', arm.index, 'arch_release_search')

    def contact_seat_recovery(self, arm, label, target, width, error, planned=False):
        """Stop early table contact, back off, align and physically release a first-layer arch."""
        if not label.startswith('arch_') or (not planned and 'motor tracking error' not in str(error)):
            return False
        (p, r) = self.pose(label)
        dest = target['position']
        bottom = float(p[2] - (np.abs(r) @ self.dimensions[label])[2] / 2)
        xy = float(np.linalg.norm(p[:2] - dest[:2]))
        angle = float(np.degrees(Rotation.from_matrix(target['rotation'] @ r.T).magnitude()))
        if planned:
            if not (0.0005 <= p[2] - dest[2] <= 0.11 and xy < 0.006 and (angle < 4.0)):
                return False
        elif not (TABLE_Z - 0.002 <= bottom <= TABLE_Z + 0.0025 and xy < 0.006 and (angle < 12.0)):
            return False
        self.result.setdefault('contact_seat_recoveries', []).append(dict(error=str(error) if error else None, bottom_z_m=bottom, xy_error_m=xy, angle_error_deg=angle, backoff_m=0.0 if planned else 0.035, scope='planned safe-height release' if planned else 'legacy contact stop and recovery'))
        if not planned:
            measured = arm.robot.get_joint_positions()[arm.arm].copy()
            arm.mark('seat_contact_stop')
            arm.command(measured, arm.gripper_target)
            self.wait(0.08)
            (p, r) = self.pose(label)
            (tp, tr) = arm.pose()
            self.payload[label] = (tr.T @ (p - tp), tr.T @ r)
            self.payload_owner[label] = arm.index
            self.move(arm, tp + [0, 0, 0.035], tr, 'seat_contact_backoff', label)
        for correction in range(2):
            (p, r) = self.pose(label)
            if np.linalg.norm(p[:2] - dest[:2]) < 0.001 and Rotation.from_matrix(target['rotation'] @ r.T).magnitude() < 0.01:
                break
            for clearance_attempt in range(4):
                (p, r) = self.pose(label)
                (tp, tr) = arm.pose()
                (offset, relative) = (tr.T @ (p - tp), tr.T @ r)
                self.payload[label] = (offset, relative)
                desired_rotation = target['rotation'] @ relative.T
                desired_center = np.array([dest[0], dest[1], p[2]])
                desired_tool = desired_center - desired_rotation @ offset
                self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
                path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], desired_tool, desired_rotation, 'seat_realign_release', label)
                maximum = float(np.asarray(path)[:, 3].max())
                accepted = maximum <= 1.75
                self.result.setdefault('release_alignment_route_search', []).append(dict(label=label, correction=correction, clearance_attempt=clearance_attempt, object_height_above_target_m=float(p[2] - dest[2]), maximum_joint4_rad=maximum, maximum_allowed_joint4_rad=1.75, passed=accepted))
                if accepted:
                    break
                if clearance_attempt == 3:
                    raise RuntimeError(label + ': no release-alignment route clear of observed physical wrist stall')
                self.move(arm, tp + [0, 0, 0.02], tr, 'seat_contact_backoff', label)
            self.move(arm, desired_tool, desired_rotation, 'seat_realign_release', label, path=path)
            (p, r) = self.pose(label)
            if np.linalg.norm(p[:2] - dest[:2]) < 0.001 and Rotation.from_matrix(target['rotation'] @ r.T).magnitude() < 0.01:
                break
        if np.linalg.norm(p[:2] - dest[:2]) > 0.0015 or Rotation.from_matrix(target['rotation'] @ r.T).magnitude() > np.radians(2.0):
            raise RuntimeError(label + ': measured alignment before release did not converge')
        self.result['contact_seat_recoveries'][-1]['release_method'] = 'measured center/attitude alignment above table, then physical gravity settling'
        self.result['contact_seat_recoveries'][-1]['aligned_release_xy_error_m'] = float(np.linalg.norm(p[:2] - dest[:2]))
        self.result['contact_seat_recoveries'][-1]['release_height_m'] = float(self.pose(label)[0][2] - dest[2])
        (tp, tr) = arm.pose()
        gap = self.close_gap(width, 0.012)
        boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS]
        self.physical_gripper_geometry.check_pose(tp, tr, gap, boxes, table_z=TABLE_Z, clearance_m=0.0005)
        self.holding.discard((arm.index, label))
        arm.mark('release_contact_recovery')
        arm.gripper_target = gap
        arm.command(arm.robot.get_joint_positions()[arm.arm], gap)
        self.payload.pop(label, None)
        self.payload_owner.pop(label, None)
        self.wait(0.35)
        arm.target = None
        self.active_label = None
        self.curobo_backend.plan_grip[arm.index] = gap
        (tp, tr) = arm.pose()
        self.depart_to_pose(arm, label, tp + [0, 0, 0.06], tr, 'retreat_empty')
        arm.gripper_target = 0.044
        arm.command(arm.robot.get_joint_positions()[arm.arm], 0.044)
        self.wait(0.12)
        stable = 0
        for _ in range(round(0.48 / self.physics_dt)):
            self.step()
            settled = evaluate_structure(self.measured(), self.dimensions, targets=self.targets, require_stability=False)['checks'][label]
            stable = stable + 1 if settled['stable'] and settled['support_passed'] else 0
            if stable >= 3:
                break
        if label not in self.placed:
            self.placed.append(label)
        structure = evaluate_structure(self.measured(), self.dimensions, targets=self.targets, require_stability=False)
        check = structure['checks'][label]
        self.result['contact_seat_final_check'] = check
        if not check['support_passed'] or not check['stable'] or (not check['pose_passed']):
            attempts = self.result.setdefault('release_recovery_attempts', {})
            upright = float(np.dot(self.pose(label)[1][:, 2], target['rotation'][:, 2])) >= math.cos(math.radians(4.0))
            if upright and release_recovery_allowed(structure, label, self.placed, attempts, maximum_offset_m=0.02, maximum_orientation_deg=30.0):
                attempts[label] = attempts.get(label, 0) + 1
                self.result.setdefault('release_recoveries', []).append(dict(label=label, before=check, maximum_regrasp_offset_m=0.02, maximum_regrasp_yaw_deg=30.0, maximum_regrasp_tilt_deg=4.0, scope='one real upright regrasp of a stable table-supported base; all native checks and final 3mm/4deg accuracy retained'))
                self.placed.remove(label)
                self.place_one(label, intermediate=True)
                if label not in self.placed:
                    self.placed.append(label)
                return True
            raise RuntimeError('Contact-release final support/stability/pose failed: ' + str(check))
        self.clear_work_zone(arm, label)
        return True

    def _place_one(self, label, intermediate=False):
        self.active_label = label
        if getattr(self.args, 'planning_strategy', 'historical') == 'layered':
            (arm, grasp, r, width, opening, first) = self.choose_pick(label, pickup_only=True)
        else:
            (arm, grasp, r, width, opening, first) = self.choose_pick(label)
        self.active_arm = arm
        arm.target = label
        arm.gripper_target = opening
        arm.command(arm.robot.get_joint_positions()[arm.arm], opening)
        tool = grasp - r @ TCP
        self.move(arm, tool + [0, 0, 0.045], r, 'approach_above_block', label, path=first)
        self.move_to_grasp_contact(arm, tool, r, label)
        arm.gripper_target = 0.0
        arm.command(arm.robot.get_joint_positions()[arm.arm], 0.0)
        self.wait(PROFILE['close_wait_s'])
        measured_jaw = float(np.mean(np.abs(arm.robot.get_joint_positions()[arm.grip])))
        if measured_jaw < 0.0015:
            self.recover_failed_grasp(arm, label, tool, r, label + ': empty gripper after close')
        arm.gripper_target = max(0.0, measured_jaw - 0.0012)
        arm.command(arm.robot.get_joint_positions()[arm.arm], arm.gripper_target)
        self.holding.add((arm.index, label))
        self.wait(0.04)
        self.result.setdefault('adaptive_clamps', []).append({'label': label, 'contact_finger_joint_m': measured_jaw, 'hold_target_m': arm.gripper_target, 'compression_m': 0.0012})
        (before, _) = self.pose(label)
        self.move(arm, tool + [0, 0, 0.025], r, 'trial_lift', label)
        (lifted, lr) = self.pose(label)
        rise = float(lifted[2] - before[2])
        self.result.setdefault('physical_grasps', []).append({'label': label, 'rise_m': rise})
        if rise < 0.012:
            self.recover_failed_grasp(arm, label, tool, r, label + ': physical grasp did not lift object')
        (tp, tr) = arm.pose()
        self.payload[label] = (tr.T @ (lifted - tp), tr.T @ lr)
        self.payload_owner[label] = arm.index
        self.lifted.append(label)
        used_handoff = False
        if label.startswith('arch_') and abs(lr[2, 1]) > 0.7 and (getattr(self.args, 'arch_strategy', 'handoff') == 'handoff'):
            arm = self.handoff_arch(arm, label, opening)
            used_handoff = True
            (lifted, lr) = self.pose(label)
            (tp, tr) = arm.pose()
            width = float(self.dimensions[label][1])
        self.yield_other_arm(arm, label)
        (offset, relative) = self.payload[label]
        target = self.targets[label]
        dest = target['position']
        goalr = target['rotation'] @ relative.T
        if getattr(self.args, 'planning_strategy', 'historical') == 'layered':
            self.carry_above_target(arm, label, target, goalr)
            goalr = target['rotation'] @ relative.T
        else:
            high = self.transfer_height(label, lifted, dest)
            self.move(arm, np.array([lifted[0], lifted[1], high]) - tr @ offset, tr, 'lift_clear', label)
            transfer_goal = np.array([dest[0], dest[1], high]) - goalr @ offset
            direct = None
            if getattr(self.args, 'motion_profile', 'compact70') == 'compact70':
                self.curobo_backend.plan_grip[arm.index] = arm.gripper_target
                try:
                    direct = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], transfer_goal, goalr, 'transfer_above_tower', label)
                except RuntimeError as exc:
                    if any((k in str(exc).lower() for k in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                        raise
                    self.result.setdefault('compact_transfer_search', []).append(dict(label=label, direct=False, error=str(exc)))
            if direct is None:
                for point in self.transfer_waypoints(lifted, dest, high):
                    self.move(arm, point - goalr @ offset, goalr, 'transfer_via', label)
            self.move(arm, transfer_goal, goalr, 'transfer_above_tower', label, path=direct)
        if label.startswith('arch_') and getattr(self.args, 'arch_strategy', 'handoff') == 'handoff':
            self.release_arch_above_table(arm, label, target, width, intermediate, upright_regrasp=not used_handoff)
            return
        try:
            self.move(arm, dest + [0, 0, 0.02] - goalr @ offset, goalr, 'seat_prealign', label)
            self.move(arm, dest + [0, 0, PROFILE['release_gap_m']] - goalr @ offset, goalr, 'seat_contact', label)
        except RuntimeError as exc:
            if self.contact_seat_recovery(arm, label, target, width, exc):
                return
            raise
        corrections = []
        for _ in range(3):
            (p, rr) = self.pose(label)
            (tp, tr) = arm.pose()
            err = float(np.linalg.norm(p[:2] - dest[:2]))
            angle = float(np.degrees(Rotation.from_matrix(target['rotation'] @ rr.T).magnitude()))
            corrections.append({'xy_error_m': err, 'angle_error_deg': angle})
            if err < 0.0015 and angle < 2:
                break
            corrected = target['rotation'] @ rr.T @ tr
            self.move(arm, tp + dest - p + [0, 0, PROFILE['release_gap_m']], corrected, 'placement_correction', label)
        self.result.setdefault('placement_corrections', {})[label] = corrections
        if not label.startswith('arch_'):
            (tp, tr) = arm.pose()
            boxes = [(k, *self.pose(k), self.dimensions[k]) for k in LABELS if k != label]
            if label == 'top':
                self.release_top_piece(arm, label, width)
                if not intermediate:
                    self.placed.append(label)
                self.check_released_structure(label, intermediate)
                return
            self.check_release_opening(tp, tr, float(np.min(np.abs(arm.robot.get_joint_positions()[arm.grip]))), 0.044, label)
            self.holding.discard((arm.index, label))
            arm.mark('release_full_open')
            arm.gripper_target = 0.044
            arm.command(arm.robot.get_joint_positions()[arm.arm], 0.044)
            self.payload.pop(label, None)
            self.payload_owner.pop(label, None)
            for _ in range(round(0.5 / self.physics_dt)):
                self.step()
                if np.min(np.abs(arm.robot.get_joint_positions()[arm.grip])) > 0.04:
                    break
            else:
                raise RuntimeError(label + ': real fingers did not open before tower departure')
            self.wait(0.08)
            arm.target = None
            self.active_label = None
            self.clear_after_release(arm, label)
            if not intermediate:
                self.placed.append(label)
            self.check_released_structure(label, intermediate)
            return
        self.holding.discard((arm.index, label))
        arm.gripper_target = self.close_gap(width, 0.004)
        arm.command(arm.robot.get_joint_positions()[arm.arm], arm.gripper_target)
        self.payload.pop(label)
        self.wait(PROFILE['release_wait_s'])
        (tp, tr) = arm.pose()
        if label.startswith('arch_'):
            self.move(arm, tp + [0, 0, 0.02], tr, 'release_contact_clear', label)
        else:
            self.move(arm, tp + [0, 0, 0.015], tr, 'release_contact_clear', label)
        arm.target = None
        (tp, tr) = arm.pose()
        self.move(arm, tp + [0, 0, 0.06], tr, 'retreat_empty', label)
        arm.gripper_target = 0.044
        arm.command(arm.robot.get_joint_positions()[arm.arm], 0.044)
        if label != 'top':
            self.clear_work_zone(arm, label)
        if not intermediate:
            self.placed.append(label)
        self.active_label = None
        self.check_released_structure(label, intermediate)

    def check_released_structure(self, label, intermediate=False):
        """Repair a stable new-piece offset before building another level."""
        check = evaluate_structure(self.measured(), self.dimensions, targets=self.targets, require_stability=False)
        for placed in self.placed + ([label] if intermediate else []):
            c = check['checks'][placed]
            if not c['pose_passed'] or not c['support_passed']:
                attempts = self.result.setdefault('release_recovery_attempts', {})
                if placed == label and release_recovery_allowed(check, label, self.placed, attempts):
                    attempts[label] = attempts.get(label, 0) + 1
                    self.result.setdefault('release_recoveries', []).append(dict(label=label, before=c))
                    if label in self.placed:
                        self.placed.remove(label)
                    self.place_one(label, intermediate=True)
                    if not intermediate:
                        self.placed.append(label)
                    return
                raise RuntimeError(f'{label}: released tower quality failed at {placed}: {c}')

    def save_layer_progress(self):
        if hasattr(self.args, 'output_dir'):
            from core.common.collection_guard import atomic_json
            atomic_json(self.args.output_dir / 'layer_progress.json', dict(step=self.step_count, layers=self.result.get('layer_planning', [])))

    def plan_layer_pickups(self, index, labels):
        """Check this layer from measured poses, without planning later layers."""
        expected = tuple((label for layer in LAYERS[:index] for label in layer))
        if any((label not in self.placed for label in expected)):
            raise RuntimeError('Cannot plan next layer before all lower layers are placed')
        record = dict(layer=index + 1, labels=list(labels), status='planning', planning_step=self.step_count, lower_layers_placed=list(expected), pickup_checks=[], completed_labels=[], measured_object_states={label: self.state(label) for label in LABELS}, scope='current layer approach, pinch and trial lift; other objects remain obstacles')
        self.result.setdefault('layer_planning', []).append(record)
        self.save_layer_progress()
        old_label = self.active_label
        old_arm = self.active_arm
        old_grips = self.curobo_backend.plan_grip.copy()
        try:
            for label in labels:
                self.active_label = label
                self.curobo_backend._pose_cache = []
                (arm, *_) = self.choose_pick(label, pickup_only=True)
                record['pickup_checks'].append(dict(label=label, arm=arm.index, passed=True, position_m=self.pose(label)[0].tolist(), physics_step=self.step_count))
            record.update(status='planned', planned_step=self.step_count)
        except RuntimeError as exc:
            record.update(status='planning_failed', error=str(exc))
            raise
        finally:
            self.active_label = old_label
            self.active_arm = old_arm
            self.curobo_backend.plan_grip = old_grips
            self.curobo_backend._pose_cache = []
            self.save_layer_progress()
        return record

    def verify_completed_layer(self, index):
        """Check placed layers only; unbuilt pieces are not required at tower poses."""
        labels = tuple((label for layer in LAYERS[:index + 1] for label in layer))
        if any((label not in self.placed for label in labels)):
            raise RuntimeError('Layer execution did not release all required pieces')
        needed = max(1, round(0.12 / self.physics_dt))
        good = 0
        checks = {}
        for _ in range(max(needed, round(0.5 / self.physics_dt))):
            self.step()
            all_checks = evaluate_structure(self.measured(), self.dimensions, targets=self.targets)['checks']
            checks = {label: all_checks[label] for label in labels}
            passed = all((c['pose_passed'] and c['support_passed'] and c['stable'] for c in checks.values()))
            good = good + 1 if passed else 0
            if good >= needed:
                return dict(passed=True, labels=list(labels), stable_physics_samples=good, checks=checks)
        raise RuntimeError('Completed layer failed measured support/pose/stability check: ' + json.dumps(checks))

    def run_layered_sequence(self):
        """Plan a layer, execute it, verify it, then inspect the next measured layer."""
        self.result['stage_planning_policy'] = dict(version='measured_layer_pickup_v1', layers=[list(layer) for layer in LAYERS], full_tower_preflight_claimed=False, layer_preflight_scope='approach, pinch and 25mm trial lift for current layer only', execution='each movement collision-planned from measured state', layer_transition='all current and lower pieces released, supported and stable', future_layer_routes_planned=False, all_other_objects_remain_collision_obstacles=True)
        self.result['build_order'] = []
        self.result['tower_yaw_deg'] = 0.0
        for (index, labels) in enumerate(LAYERS):
            record = self.plan_layer_pickups(index, labels)
            if self.args.planning_check:
                self.result.update(planning_check_passed=True, expert_collection_skipped=True, planning_check_scope='bottom layer pickups only; upper layers require physical completion')
                return
            record.update(status='executing', execution_start_step=self.step_count)
            self.save_layer_progress()
            try:
                for label in labels:
                    self.curobo_backend._pose_cache = []
                    self.result['build_order'].append(label)
                    self.place_one(label)
                    record['completed_labels'].append(label)
                    self.save_layer_progress()
                record['validation'] = self.verify_completed_layer(index)
                record.update(status='completed', completion_step=self.step_count)
            except RuntimeError as exc:
                record.update(status='execution_failed', error=str(exc))
                raise
            finally:
                self.save_layer_progress()

    def run(self):
        self.setup_video()
        self.camera_bounds()
        self.wait(PROFILE['initial_wait_s'])
        self.result['initial_states'] = {k: self.state(k) for k in LABELS}
        requested = self.result['scene_metadata']['requested_positions_m']
        errors = {k: float(np.linalg.norm(self.pose(k)[0][:2] - np.array(requested[k])[:2])) for k in LABELS}
        self.result['source_pose_replay_check'] = {'passed': max(errors.values()) <= 0.004, 'xy_errors_m': errors}
        if max(errors.values()) > 0.004:
            self.result.update(retryable=False, layout_review_required=True)
            raise RuntimeError('Initial fixed-asset layout moved during physical settling; source replay needs review')
        self.targets = plan_targets({k: self.pose(k)[0] for k in LABELS}, self.dimensions)
        self.result['tower_targets'] = {k: {'position_m': v['position'].tolist(), 'rotation': v['rotation'].tolist()} for (k, v) in self.targets.items()}
        self.curobo_backend = Backend(self)
        if getattr(self.args, 'planning_strategy', 'layered') == 'layered':
            self.run_layered_sequence()
            if self.args.planning_check:
                return
        else:
            initial = {k: self.pose(k)[0] for k in LABELS}
            chosen = False
            preferred_yaws = (180.0, 0.0) if self.route_profile() % 2 == 0 else (0.0, 180.0)
            preferred_yaws = tuple(dict.fromkeys((0.0, *preferred_yaws)))
            for yaw in preferred_yaws:
                self.targets = plan_targets(initial, self.dimensions, yaw_deg=yaw)
                self.active_label = LABELS[0]
                try:
                    if self.args.planning_check:
                        self.preflight_tower()
                    else:
                        self.bottom_order = ('arch_red', 'arch_blue')
                        self.bottom_staging = set()
                        self.stage_red = False
                        self.preflight_arch('arch_red', modes=('wide',))
                        self.result['stage_planning_policy'] = dict(version='measured_stage_routes_v1', full_tower_preflight_claimed=False, first_arch_checked=True, remaining_pieces='native checked from measured scene before their motion', final_home='native checked and physically executed after all six placements')
                except RuntimeError as exc:
                    if any((k in str(exc).lower() for k in ['cuda error', 'out of memory', 'illegal memory', 'device-side'])):
                        raise
                    self.result.setdefault('tower_orientation_search', []).append({'yaw_deg': yaw, 'passed': False, 'error': str(exc)})
                    continue
                self.result.setdefault('tower_orientation_search', []).append({'yaw_deg': yaw, 'passed': True})
                self.result['tower_yaw_deg'] = yaw
                chosen = True
                break
            if not chosen:
                raise RuntimeError('No collision-checked ' + ('complete tower' if self.args.planning_check else 'initial arch') + ' route in any equivalent tower orientation')
            self.active_label = None
            self.result['tower_targets'] = {k: {'position_m': v['position'].tolist(), 'rotation': v['rotation'].tolist()} for (k, v) in self.targets.items()}
            if self.args.planning_check:
                self.result.update(planning_check_passed=True, expert_collection_skipped=True)
                return
            build_order = list(getattr(self, 'bottom_order', ('arch_red', 'arch_blue'))) + list(LABELS[2:])
            self.result['build_order'] = build_order
            for label in build_order:
                if label.startswith('arch_') and (label != 'arch_red' or label not in getattr(self, 'verified_arch_sequences', {})):
                    staged = self.preflight_arch(label, modes=('flat',) if label in self.bottom_staging else ('wide', 'flat'))
                    if staged:
                        self.bottom_staging.add(label)
                    else:
                        self.bottom_staging.discard(label)
                final_target = self.targets[label]
                sequence = getattr(self, 'verified_arch_sequences', {}).get(label)
                if sequence is None:
                    sequence = self.arch_staging_sequence(label, final_target) if label in self.bottom_staging else [('wide', final_target)]
                self.result.setdefault('executed_arch_routes', {})[label] = dict(staged=label in self.bottom_staging, segments=len(sequence)) if label.startswith('arch_') else dict(segments=1)
                try:
                    for (index, (pick_mode, target)) in enumerate(sequence):
                        self.targets[label] = target
                        self.pick_mode = pick_mode
                        self.place_one(label, intermediate=index < len(sequence) - 1)
                finally:
                    self.targets[label] = final_target
                    self.pick_mode = 'wide'
        for arm in self.arms:
            self.return_home(arm)
        self.camera_bounds()
        good = 0
        needed = round(PROFILE['stable_window_s'] / self.physics_dt)
        window = {'passed': False}
        for _ in range(round(PROFILE['final_wait_max_s'] / self.physics_dt)):
            self.step()
            check = evaluate_structure(self.measured(), self.dimensions, targets=self.targets)
            good = good + 1 if check['success'] else 0
            if good >= needed:
                window = evaluate_stability_window([s for (_, s) in list(self.history)[-needed:]])
                if window['passed']:
                    break
        parked = all((np.max(np.abs(a.robot.get_joint_positions()[a.arm] - self.parking[a.index])) < 0.02 for a in self.arms))
        released = all((a.target is None and a.gripper_target >= 0.04 for a in self.arms))
        passed = bool(check['success'] and good >= needed and window['passed'] and parked and released and (set(self.lifted) == set(LABELS)))
        self.result.update(success=passed, tower_task_success_claimed=passed, success_contract=check, stable_samples=good, stability_window=window, stability_velocity_source='finite differences of measured world poses at physics frequency; raw SDK velocities preserved', robots_parked=parked, grippers_released=released, all_six_physically_lifted=set(self.lifted) == set(LABELS), final_states={k: self.state(k) for k in LABELS})
        if not passed:
            raise RuntimeError('Final physical human-tower stability/support contract failed')
