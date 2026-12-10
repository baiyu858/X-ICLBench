"""Physical two-bottle pickup and tabletop bin deposit."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
from collections import deque
import json
from pathlib import Path
import sys
import time
import traceback
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.curobo_planning import quaternion
from core.common.motion_quality import bounded_robot, check_path, timed_path
from core.common.native_curobo import NativeCuroboBackend
from core.common.native_recording import NativeRecording
from core.common.native_x5 import NativeJointView, NativeX5Arm, numpy_value
from .scene import BOTTLES, READY_HOME, scene_profile_for_layout, local_asset_loading
from .bin_geometry import bin_contains_centers
from .open_hand_clearance import OpenHandClearance, open_gripper_config, bake_open_jaws, add_finger_collision_spheres, cylinder_envelope, boxes_overlap
from .self_clearance import SelfMeshClearance
from .route_timing import compact_path, limit_angular_speed, smooth_precision_path, continuous_native_path
TCP = np.array([0.151, 0.0, -0.000244])
OPEN = 0.044
GRIP = 0.028
CONTACT_COMPRESSION = 0.004
GRASP_TCP_TOLERANCE = 0.0025
CARRY_PHASES = ('lift_clear', 'reorient', 'transfer_above_bin', 'lower_into_bin', 'handover_stage')
PHASE_SECONDS = dict(approach=0.3, descend=0.25, trial_lift=0.3, lift_clear=0.3, reorient=0.35, transfer_above_bin=0.35, lower_into_bin=0.3, release_retreat=0.25, return_to_origin=0.25, handover_stage=0.35, handover_approach=0.3, handover_retreat=0.25)

def checked_route(path, kine, bounds, phase):
    guard_phase = 'approach_above_t' if phase == 'approach' else phase
    return check_path(path, kine, bounds, guard_phase)

def transverse_grasps(axis):
    """Radial pinches keep the wrist beside the bottle after turning upright."""
    axis = np.asarray(axis, float).copy()
    axis[2] = 0.0
    axis /= np.linalg.norm(axis)
    transverse = np.array([-axis[1], axis[0], 0.0])
    choices = []
    for sign in (0.0, 1.0, -1.0):
        down = np.array([0.0, 0.0, -1.0]) if sign == 0.0 else sign * 0.6 * transverse + np.array([0.0, 0.0, -0.8])
        side = np.cross(axis, down)
        side /= np.linalg.norm(side)
        for jaw_sign in (1.0, -1.0):
            choices.append((f'diagonal_top_transverse_{sign:+g}_jaw_{jaw_sign:+g}', down, jaw_sign * side))
    return choices

class NoDirectPickup(RuntimeError):
    """No same-arm route was found before any physical pickup motion."""

class Backend(NativeCuroboBackend):

    def scene(self, index, carried, phase=None):
        phase = phase or getattr(self, '_joint_phase', None)
        model = super().scene(index, carried, phase)
        base = self.env.arms[index].kine.base
        rotation = self.env.bin_rotation
        proxies = self.env.result.get('native_collision_proxies', {}).get(str(index), {})
        for (key, item) in proxies.items():
            name = item['object']
            if name not in BOTTLES:
                continue
            if hasattr(self.env, 'clearance_target_parts'):
                parts = self.env.clearance_target_parts(name)
            else:
                (position, object_rotation) = self.env.pose(name)
                parts = [(position, object_rotation, np.array([0.035, 0.035, 0.11]))]
            model['cuboid'].pop(key, None)
            for (part_index, part) in enumerate(parts):
                (position, object_rotation, half) = part
                center = base[:3, :3].T @ (position - base[:3, 3])
                if self.exclude_obstacle(name, carried, phase):
                    center = np.full(3, 100.0)
                part_key = key if part_index == 0 else f'{key}_slice_{part_index}'
                pose = center.tolist() + quaternion(base[:3, :3].T @ object_rotation)
                if getattr(part, 'cylindrical', False):
                    model.setdefault('cylinder', {})[part_key] = dict(radius=float(half[0] / np.cos(np.pi / 32)), height=float(2 * half[2]), pose=pose)
                else:
                    model['cuboid'][part_key] = dict(dims=(2 * half).tolist(), pose=pose)
        walls = [([x, 0.0, 0.0], [0.02, 0.25, 0.22]) for x in (-0.115, 0.115)]
        walls += [([0.0, y, 0.0], [0.21, 0.02, 0.22]) for y in (-0.115, 0.115)]
        walls += [([0.0, 0.0, -0.074], [0.25, 0.25, 0.072])]
        bin_scale = np.asarray(getattr(self.env, 'bin_scale', [1.0, 1.0, 1.0]))
        for (i, (offset, dimensions)) in enumerate(walls):
            dimensions = (np.asarray(dimensions) * bin_scale).tolist()
            world = self.env.bin_center + rotation @ (np.asarray(offset) * bin_scale)
            local = base[:3, :3].T @ (world - base[:3, 3])
            model['cuboid'][f'dustbin_wall_{i}'] = dict(dims=dimensions, pose=local.tolist() + quaternion(base[:3, :3].T @ rotation))
        self.env.result['bin_planning_proxy'] = 'oriented_four_walls_and_floor_v1'
        if getattr(getattr(self.env, 'args', None), 'hard', False):
            from .hard_clutter_clearance import append_planner_clutter
            append_planner_clutter(model, self.env, index)
        return model

    def initialize_motion_scene(self):
        if getattr(self.env.args, 'hard', False):
            self.planner.use_graph_planner = True
        original = self.planner.robot_cfg
        limited = copy.deepcopy(original)
        config = limited['robot_cfg']['kinematics']
        output = self.env.args.output_dir / 'bounded_x5.urdf'
        self.route_bounds = bounded_robot(config['urdf_path'], output, joint_speed=self.env.motion_limits['joint_speed'])
        tree = ET.parse(output)
        native_tree = ET.parse(config['urdf_path'])
        native_bounds = []
        for arm in self.env.arms:
            measured = numpy_value(arm.robot.key.data.joint_pos_limits)[0, arm.arm, :]
            if measured.shape != (6, 2) or not np.isfinite(measured).all():
                raise RuntimeError('Invalid measured native joint limits')
            native_bounds.append(measured)
        native_bounds = np.asarray(native_bounds)
        for index in range(6):
            limit = tree.getroot().find(f"joint[@name='joint{index + 1}']/limit")
            native_limit = native_tree.getroot().find(f"joint[@name='joint{index + 1}']/limit")
            low = max(float(native_limit.get('lower')), float(native_bounds[:, index, 0].max()))
            high = min(float(native_limit.get('upper')), float(native_bounds[:, index, 1].min()))
            if low >= high:
                raise RuntimeError(f'joint{index + 1}: incompatible native/planner joint limits')
            limit.set('lower', str(low))
            limit.set('upper', str(high))
            self.route_bounds[index] = (low, high)
        for arm in self.env.arms:
            current = numpy_value(arm.robot.get_joint_positions())[arm.arm]
            if np.any(current < self.route_bounds[:, 0] - 1e-06) or np.any(current > self.route_bounds[:, 1] + 1e-06):
                raise RuntimeError(f'arm {arm.index}: measured initial joints outside planner limits')
        if tree.getroot().find("joint[@name='joint7']") is not None:
            bake_open_jaws(tree, OPEN)
        tree.write(output, encoding='utf-8', xml_declaration=True)
        self.env.result['native_joint_limits_rad'] = native_bounds.tolist()
        self.env.result['planner_joint_limits_rad'] = self.route_bounds.tolist()
        self.env.result['planner_joint_limit_policy'] = 'native_urdf_and_measured_limits_intersection'
        self.env.result['planner_initial_joints_verified'] = True
        open_gripper_config(config, OPEN)
        if hasattr(self.env, 'open_hand_clearance'):
            add_finger_collision_spheres(config, self.env.open_hand_clearance)
        self.env.result['planner_gripper_policy'] = dict(joint7=OPEN, joint8=OPEN, locked=True)
        config['urdf_path'] = str(output)
        try:
            self.planner.robot_cfg = limited
            super().initialize_motion_scene()
            if getattr(self.env.args, 'hard', False):
                if getattr(self.planner.motion_planner, 'graph_planner', None) is None:
                    raise RuntimeError('Hard planner graph fallback was not allocated')
                self.env.result['hard_graph_planner'] = dict(enabled=True, local_attempts_before_graph=1, scene='complete_current_clutter_and_native_obstacles')
            if hasattr(self.planner, 'motion_planner'):
                names = list(self.planner.motion_planner.joint_names)
                old_names = list(self.planner.cspace_joint_names)
                retract = np.asarray(self.planner.cspace_retract_config)
                self.planner.cspace_retract_config = np.asarray([retract[old_names.index(n)] for n in names])
                self.planner.cspace_joint_names = names
                self.planner._active_to_cspace_idx = [names.index(n) for n in self.planner.active_joints_name]
        finally:
            self.planner.robot_cfg = original

    def planning_bounds(self, name, low, high):
        if name in self.env.native_objects:
            (p, r) = self.env.pose(name)
            half = np.abs(r) @ np.array([0.035, 0.035, 0.11])
            return (p - half, p + half)
        return (low, high)

    def exclude_obstacle(self, name, carried, phase):
        if name == carried:
            return phase not in ('approach', 'descend', 'handover_approach')
        if name == getattr(self, '_preflight_released', None) and phase == 'release_retreat':
            return True
        if name in self.env.deposited and phase in ('transfer_above_bin', 'lower_into_bin', 'release_retreat'):
            return not getattr(self.env.args, 'hard', False)
        if 'dustbin' in str(name).lower():
            return True
        return False

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        self.env.check_time_budget()
        motion = getattr(getattr(self, 'planner', None), 'motion_planner', None)
        solver = getattr(motion, 'ik_solver', None)
        if solver is None:
            return self._plan_pose_checked(index, current, position, orientation, phase, carried)
        original = solver.solve_pose
        audit = dict(arm=index, phase=phase, carried=carried, ik_success_counts=[])

        def solve(*args, **kwargs):
            result = original(*args, **kwargs)
            audit['ik_success_counts'].append(int(result.success.count_nonzero().item()))
            return result
        solver.solve_pose = solve
        try:
            path = self._plan_pose_checked(index, current, position, orientation, phase, carried)
            audit['passed'] = True
            return path
        except RuntimeError as exc:
            audit.update(passed=False, error=str(exc))
            raise
        finally:
            solver.solve_pose = original
            with (self.env.args.output_dir / 'planner_stage_diagnostics.jsonl').open('a') as stream:
                stream.write(json.dumps(audit) + '\n')

    def plan_open_descent(self, index, current, position, orientation, label):
        """Use short native planned segments along the tool axis, with target checks on."""
        kine = self.env.arms[index].kine
        start = kine.fk(current)
        delta = np.asarray(position) - start[:3, 3]
        if np.linalg.norm(delta - orientation[:, 0] * (delta @ orientation[:, 0])) > 0.003:
            raise RuntimeError('pregrasp clearance: descent is not aligned with tool insertion axis')
        count = max(1, int(np.ceil(np.linalg.norm(delta) / 0.01)))
        rows = [np.asarray(current).reshape(1, -1)]
        q = np.asarray(current)
        for t in np.arange(1, count + 1) / count:
            self.env.check_time_budget()
            path = self.plan_pose(index, q, start[:3, 3] + t * delta, orientation, 'descend', label)
            rows.append(path[1:])
            q = path[-1]
        return np.concatenate(rows)

    def plan_native_pose(self, index, current, position, orientation, phase, carried):
        motion = getattr(getattr(self, 'planner', None), 'motion_planner', None)
        original = getattr(motion, 'plan_pose', None)
        if original is None or getattr(self.env.args, 'transfer_mode', 'legacy') != 'direct':
            return super().plan_pose(index, current, position, orientation, phase, carried)
        if getattr(self.env.args, 'hard', False) and getattr(motion, 'graph_planner', None) is None:
            raise RuntimeError('Hard planner graph fallback missing before pose solve')

        def local_then_graph(*args, **kwargs):
            kwargs['enable_graph_attempt'] = min(1 if getattr(self.env.args, 'hard', False) else 3, kwargs.get('max_attempts', 5))
            return original(*args, **kwargs)
        motion.plan_pose = local_then_graph
        self.env.result['pose_seed_policy'] = 'one_local_attempt_then_allocated_native_graph' if getattr(self.env.args, 'hard', False) else 'three_local_attempts_then_native_graph'
        try:
            return super().plan_pose(index, current, position, orientation, phase, carried)
        finally:
            motion.plan_pose = original

    def _plan_pose_checked(self, index, current, position, orientation, phase, carried=None):
        requested = np.asarray(position, float)
        solver_goal = requested.copy()
        for attempt in range(3 if phase == 'descend' else 1):
            for route_attempt in range(3):
                path = self.plan_native_pose(index, current, solver_goal, orientation, phase, carried)
                try:
                    path = checked_route(path, self.env.arms[index].kine, self.route_bounds, phase)
                    if hasattr(self.env, 'self_mesh_clearance'):
                        self.env.verify_self_collision_path(self.env.arms[index], path, phase)
                    if phase in ('approach', 'descend') and getattr(self.env, 'clearance_target', None):
                        self.env.verify_open_hand_path(self.env.arms[index], path, phase)
                    if phase == 'lower_into_bin' and getattr(getattr(self.env, 'args', None), 'grasp_profile', 0) == 2 and (abs(float(path[-1, 4])) > 1.4):
                        raise RuntimeError('lower_into_bin: wrist lacks open-gripper retreat margin')
                except RuntimeError as exc:
                    self.env.result.setdefault('route_rejections', []).append(dict(arm=index, phase=phase, attempt=route_attempt, reason=str(exc)))
                    self._pose_cache = []
                    if route_attempt == 2:
                        raise
                else:
                    break
            if phase != 'descend':
                return path
            end = self.env.arms[index].kine.fk(path[-1])
            residual = requested + orientation @ TCP - (end[:3, 3] + end[:3, :3] @ TCP)
            angle = float(np.degrees(Rotation.from_matrix(orientation @ end[:3, :3].T).magnitude()))
            self.env.result.setdefault('grasp_endpoint_search', []).append(dict(arm=index, attempt=attempt, tcp_error_m=float(np.linalg.norm(residual)), angle_error_deg=angle))
            if np.linalg.norm(residual) <= 0.001 and angle <= 1.0:
                return path
            solver_goal += residual
        raise RuntimeError(f'descend: no accurate native grasp endpoint (TCP {np.linalg.norm(residual):.4f}m/{angle:.2f}deg)')

    def plan_joints(self, index, current, goal, phase):
        self.env.check_time_budget()
        for attempt in range(3):
            self._joint_phase = phase
            motion = self.planner.motion_planner
            native_plan_cspace = motion.plan_cspace

            def local_then_graph(*args, **kwargs):
                kwargs['enable_graph_attempt'] = 1
                return native_plan_cspace(*args, **kwargs)
            motion.plan_cspace = local_then_graph
            self.env.result['joint_plan_seed_policy'] = 'native_local_first_then_graph'
            try:
                path = super().plan_joints(index, current, goal, phase)
            finally:
                motion.plan_cspace = native_plan_cspace
                self._joint_phase = None
            try:
                path = checked_route(path, self.env.arms[index].kine, self.route_bounds, phase)
                if hasattr(self.env, 'self_mesh_clearance'):
                    self.env.verify_self_collision_path(self.env.arms[index], path, phase)
                return path
            except RuntimeError as exc:
                self.env.result.setdefault('route_rejections', []).append(dict(arm=index, phase=phase, attempt=attempt, reason=str(exc)))
                if attempt == 2:
                    raise

class Episode(NativeRecording):

    def __init__(self, args, app, result, layout, metadata):
        (self.args, self.repo, self.result) = (args, args.robodojo_root, result)
        self.native_env = self.stream = self.recorder = self.video_index = self.depth_writer = None
        self.step_count = self.frame_count = 0
        self._closed = False
        self.episode_deadline = getattr(args, 'started_monotonic', time.monotonic()) + getattr(args, 'max_wall_seconds', 900.0)
        self.search_deadline = None
        self.recovery_guard = None
        self.preclamp_guard = None
        self.motion_limits = dict(joint_speed=args.joint_speed, ee_speed=args.ee_speed)
        self.history = deque(maxlen=500)
        self.lifted = set()
        self.handover_count = 0
        self.deposited = set()
        self.deposit_slots = {}
        self.payload_offsets = {}
        self.payload_rotations = {}
        self.grip_holds = {}
        self.pickup_lifts = {}
        sys.path.insert(0, str(self.repo))
        try:
            from omegaconf import OmegaConf
            from core.common.official_environment import load_official_config, CLEAN_TABLE_COLOR_RGB
            from core.common.official_scene import create_official_scene
            if getattr(args, 'hard', False):
                from ..hard_collection_policy import create_scene
                native_create = create_scene
            else:
                native_create = create_official_scene
            from core.common.render_sync import configure_render_sync, render_sync_diagnostics
            cfg = load_official_config(self.repo, 'put_bottles_into_dustbin', args.render_gpu, args.seed, capture_depth=True)
            configure_render_sync(cfg)
            from task.RoboDojo.tasks.put_bottles_into_dustbin import put_bottles_into_dustbin

            class ICL060Task(put_bottles_into_dustbin):

                def run_reward(self):
                    return None
            with local_asset_loading(metadata['assets']) as loaded:
                hard_kwargs = dict(appearance_output_dir=args.output_dir, hard_index=args.layout_index, hard_batch_seed=args.hard_batch_seed, scene_seed=metadata.get('generated_scene_seed', args.seed)) if getattr(args, 'hard', False) else {}
                (self.native_env, cfg, visuals) = native_create(self.repo, 'put_bottles_into_dustbin', args.render_gpu, args.seed, app, layout, profile=scene_profile_for_layout(layout), native_config=cfg, task_factory=ICL060Task, capture_depth=True, **hard_kwargs)
            if getattr(args, 'hard', False):
                self.result['hard_scene'] = visuals['hard_collection_scene']
                self.result['hard_partition'] = metadata['hard_partition']
            if {row['label'] for row in loaded} != {*BOTTLES, 'dustbin'}:
                raise RuntimeError('Native loader missed an original ICL060 asset')
            if not getattr(args, 'hard', False) and tuple(visuals['color_rgb']) != tuple(CLEAN_TABLE_COLOR_RGB):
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
            self.native_objects = {str(obj.instance_config['label']): obj for obj in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()}
            if set(self.native_objects) != set(BOTTLES):
                raise RuntimeError(f'Expected exactly two bottles, got {list(self.native_objects)}')
            geometry = [obj for obj in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').values() if str(obj.instance_config.get('label')) == 'dustbin']
            if len(geometry) != 1:
                raise RuntimeError(f'Expected one dustbin geometry, got {len(geometry)}')
            self.bin_obj = geometry[0]
            from pxr import Usd, UsdGeom
            bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(self.stage.GetPrimAtPath(self.bin_obj.prim_path)).ComputeAlignedRange()
            self.bin_low = np.asarray(bound.GetMin(), float)
            self.bin_high = np.asarray(bound.GetMax(), float)
            self.bin_center = (self.bin_low + self.bin_high) / 2
            self.bin_scale = np.asarray(layout['Geometry']['dustbin'][0].get('scale', [1.0, 1.0, 1.0]), float)
            bin_q = layout['Geometry']['dustbin'][0]['default_ori']
            bin_rotation = Rotation.from_quat([*bin_q[1:], bin_q[0]]).as_matrix()
            self.bin_rotation = bin_rotation
            if np.any(self.bin_high <= self.bin_low):
                raise RuntimeError('Invalid native dustbin bounds')
            self.arms = [NativeX5Arm(self, i) for i in range(2)]
            from core.common.asset_paths import asset_root
            self.open_hand_clearance = OpenHandClearance(asset_root(self.repo) / 'Robots/x5/X5A.urdf', OPEN)
            self.self_mesh_clearance = SelfMeshClearance(asset_root(self.repo) / 'Robots/x5/X5A.urdf', OPEN)
            self.result['self_mesh_clearance_policy'] = dict(geometry='convex hulls of unchanged native URDF collision meshes', adjacent_links_filtered=True, nonadjacent_ignore_pairs=False, maximum_sample_joint_step_rad=0.015)
            self.clearance_target = None
            envelope_path = Path(__file__).resolve().parents[2] / 'assets/pregrasp_collision_envelopes.json'
            envelope_data = _public_loads(envelope_path.read_text())
            source = Path(__file__).resolve().parents[2] / envelope_data['referenced_source']
            if hashlib.sha256(source.read_bytes()).hexdigest() != envelope_data['referenced_source_sha256']:
                raise RuntimeError('Native bottle collision mesh changed; regenerate radial envelope')
            self.target_collision_envelopes = {}
            for (label, path) in metadata['assets'].items():
                if label not in BOTTLES:
                    continue
                envelope = copy.deepcopy(envelope_data['bottles'][Path(path).stem])
                if hashlib.sha256(Path(path).read_bytes()).hexdigest() != envelope['asset_sha256']:
                    raise RuntimeError('Bottle collision asset changed; regenerate radial envelope')
                if getattr(args, 'hard', False):
                    scale = np.asarray(self.native_objects[label].scale, float)
                    for part in [envelope, *envelope.get('axial_slices', [])]:
                        part['radius_m'] *= float(max(scale[:2]))
                        part['z_low_m'] *= float(scale[2])
                        part['z_high_m'] *= float(scale[2])
                self.target_collision_envelopes[label] = envelope
            self.target_local_bounds = {}
            for (label, obj) in self.native_objects.items():
                box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeUntransformedBound(self.stage.GetPrimAtPath(obj.prim_path)).ComputeAlignedRange()
                (lo, hi) = (np.asarray(box.GetMin()), np.asarray(box.GetMax()))
                if np.any(hi <= lo):
                    raise RuntimeError('Invalid target collision envelope ' + label)
                self.target_local_bounds[label] = ((lo + hi) / 2, (hi - lo) / 2)
            self.result['pregrasp_clearance_policy'] = dict(mesh_bounds='native URDF collision meshes', margin_m=0.006, target_collision_enabled=True, gripper_open_m=OPEN, allow_contact_only_during_clamp=True, target_envelopes=self.target_collision_envelopes)
            self.settle_native_home()
            self.parking = [a.robot.get_joint_positions()[a.arm].copy() for a in self.arms]
            for arm in self.arms:
                if np.max(np.abs(self.parking[arm.index] - READY_HOME)) > 0.02 or min(arm.robot.get_joint_positions()[arm.grip]) <= 0.04:
                    raise RuntimeError(f'arm {arm.index}: native reset did not reach open ready home')
            for arm in self.arms:
                arm.robot.key.write_joint_stiffness_to_sim(18000.0, joint_ids=arm.grip)
                arm.robot.key.write_joint_damping_to_sim(280.0, joint_ids=arm.grip)
                arm.gripper_target = OPEN
                arm.command(self.parking[arm.index], OPEN)
            self.result.update(environment='official', task='ICL060_put_bottles_into_dustbin', physics_dt_s=self.physics_dt, state_hz=1 / self.physics_dt, video_fps=30, visual_overrides=visuals, scene_profile=visuals['scene_interface'], camera_profile=visuals['camera_profile'], robot_configs=self.configs, render_sync=render_sync_diagnostics(self.native_env), loaded_asset_overrides=loaded, bin_bounds_m=dict(low=self.bin_low.tolist(), high=self.bin_high.tolist()), motion_limits=self.motion_limits, planner_backend='curobo', grasp_mode='physical_side_pinch_conditional_handover', grasp_control_version='diverse_checked_routes_motor_settle_v17', grasp_tcp_tolerance_m=GRASP_TCP_TOLERANCE, early_grip_stability_limit=dict(translation_m=0.006, angle_deg=6.0), gripper_force_limit_modified=False, object_pose_commands_after_reset=0, grasp_attachment_constraints=0)
            (args.output_dir / 'official_scene.json').write_text(json.dumps({'config': OmegaConf.to_container(cfg, resolve=True), 'visuals': visuals}, indent=2) + '\n')
            self.settle_initial_objects()
            self.open_recording()
        except BaseException as exc:
            failure = dict(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
            with (args.output_dir / 'initialization_error.json').open('w') as stream:
                json.dump(failure, stream, indent=2)
                stream.flush()
                __import__('os').fsync(stream.fileno())
            traceback.print_exc()
            try:
                self.close()
            except BaseException as cleanup_exc:
                print('ICL060 initialization cleanup failed:', repr(cleanup_exc), flush=True)
            raise

    def settle_native_home(self):
        """Wait for native reset motors, without teleporting joints or objects."""
        audit = dict(passed=False, maximum_wait_s=2.0, motor_only=True)
        self.result['native_home_settling'] = audit
        for step in range(max(1, round(2.0 / self.physics_dt))):
            measured = [arm.robot.get_joint_positions() for arm in self.arms]
            error = max((float(np.max(np.abs(q[arm.arm] - READY_HOME))) for (arm, q) in zip(self.arms, measured)))
            gap = min((float(np.min(q[arm.grip])) for (arm, q) in zip(self.arms, measured)))
            audit.update(arm_error_rad=error, minimum_finger_position_m=gap, elapsed_sim_s=step * self.physics_dt)
            if error <= 0.02 and gap > 0.04:
                audit['passed'] = True
                return
            for arm in self.arms:
                arm.gripper_target = OPEN
                arm.command(np.asarray(READY_HOME), OPEN)
            self.check_time_budget()
            self.advance_initial_settling()
        raise RuntimeError('native reset motors did not settle at unchanged ready home: ' + str(audit))

    def advance_initial_settling(self):
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)

    def settle_initial_objects(self):
        window = deque(maxlen=max(2, round(0.5 / self.physics_dt) + 1))
        audit = dict(passed=False, window_s=0.5, maximum_wait_s=16.0, limits=dict(position_span_m=0.0005, angle_span_deg=0.3, linear_speed_m_s=0.002, angular_speed_rad_s=0.03))
        self.result['initial_settling'] = audit
        for step in range(round(16.0 / self.physics_dt)):
            self.check_time_budget()
            self.advance_initial_settling()
            window.append({label: self.state(label) for label in BOTTLES})
            if len(window) < window.maxlen:
                continue
            metrics = {}
            for label in BOTTLES:
                positions = np.array([row[label]['position_m'] for row in window])
                rotations = Rotation.from_quat([np.roll(row[label]['quaternion_wxyz'], -1) for row in window])
                metrics[label] = dict(position_span_m=float(np.linalg.norm(np.ptp(positions, axis=0))), angle_span_deg=float(np.degrees(np.max((rotations * rotations[0].inv()).magnitude()))), linear_speed_m_s=float(np.linalg.norm(np.asarray([row[label]['linear_velocity_m_s'] for row in window]), axis=1).max()), angular_speed_rad_s=float(np.linalg.norm(np.asarray([row[label]['angular_velocity_rad_s'] for row in window]), axis=1).max()))
            audit.update(elapsed_sim_s=(step + 1) * self.physics_dt, metrics=metrics)
            if step % max(1, round(2.0 / self.physics_dt)) == 0:
                print('INITIAL_SETTLING_PROGRESS', json.dumps(dict(elapsed_sim_s=audit['elapsed_sim_s'], metrics=metrics)), flush=True)
            if all((all((values[key] <= limit for (key, limit) in audit['limits'].items())) for values in metrics.values())):
                audit['passed'] = True
                print('INITIAL_SETTLED', json.dumps(audit), flush=True)
                return
        raise RuntimeError('Initial bottles did not settle within 16 seconds; recording and motion not started')

    def pose(self, label):
        (p, q) = self.native_objects[label].get_world_pose()
        return (numpy_value(p).reshape(3), Rotation.from_quat(np.roll(numpy_value(q).reshape(4), -1)).as_matrix())

    def state(self, label):
        obj = self.native_objects[label]
        (p, r) = self.pose(label)
        return dict(position_m=p.tolist(), quaternion_wxyz=quaternion(r), linear_velocity_m_s=numpy_value(obj.get_linear_velocity()).reshape(3).tolist(), angular_velocity_rad_s=numpy_value(obj.get_angular_velocity()).reshape(3).tolist())

    def check_time_budget(self):
        now = time.monotonic()
        if now >= getattr(self, 'episode_deadline', float('inf')):
            raise TimeoutError('episode wall-time budget exhausted')
        deadline = getattr(self, 'search_deadline', None)
        if deadline is not None and now >= deadline:
            raise TimeoutError('grasp search time budget exhausted')

    def clearance_target_pose(self, label):
        (position, rotation) = self.pose(label)
        envelope = self.target_collision_envelopes[label]
        return cylinder_envelope(position, rotation, envelope['radius_m'], envelope['z_low_m'], envelope['z_high_m'])

    def clearance_target_parts(self, label):
        (position, rotation) = self.pose(label)
        envelope = self.target_collision_envelopes[label]
        return [cylinder_envelope(position, rotation, item['radius_m'], item['z_low_m'], item['z_high_m']) for item in envelope.get('axial_slices', [envelope])]

    def verify_open_hand_path(self, arm, path, phase):
        label = self.clearance_target
        current = arm.robot.get_joint_positions()[arm.arm]
        (actual_p, actual_r) = arm.pose()
        actual = np.eye(4)
        actual[:3, 3] = actual_p
        actual[:3, :3] = actual_r
        correction = actual @ np.linalg.inv(arm.kine.fk(current))
        parts_by_target = {target: self.clearance_target_parts(target) for target in self.native_objects}
        parts = [part for rows in parts_by_target.values() for part in rows]
        started = time.perf_counter()
        count = self.open_hand_clearance.check_path_many(path, arm.kine, parts, self.check_time_budget, correction)
        self.add_runtime_time('open_hand_planned_checks', time.perf_counter() - started)
        for (target, rows) in parts_by_target.items():
            self.result.setdefault('open_hand_path_checks', []).append(dict(label=target, arm=arm.index, phase=phase, passed=True, samples=count * len(rows), shared_robot_transforms=True))

    def verify_self_collision_path(self, arm, path, phase):
        started = time.perf_counter()
        count = self.self_mesh_clearance.check_path(path, arm.kine, self.check_time_budget)
        self.add_runtime_time('self_mesh_planned_checks', time.perf_counter() - started)
        self.result.setdefault('self_mesh_path_checks', []).append(dict(arm=arm.index, phase=phase, samples=count, passed=True))

    def verify_next_open_pose(self, arm, q):
        current = arm.robot.get_joint_positions()[arm.arm]
        (actual_p, actual_r) = arm.pose()
        actual = np.eye(4)
        actual[:3, 3] = actual_p
        actual[:3, :3] = actual_r
        correction = actual @ np.linalg.inv(arm.kine.fk(current))
        if min(arm.robot.get_joint_positions()[arm.grip]) < OPEN - 0.001:
            raise RuntimeError('pregrasp clearance: fingers are not fully open')
        parts = [part for target in self.native_objects for part in self.clearance_target_parts(target)]
        self.open_hand_clearance.check_path_many(np.asarray([current, q]), arm.kine, parts, self.check_time_budget, correction)

    def monitor_preclamp(self):
        guard = getattr(self, 'preclamp_guard', None)
        if guard is None:
            return
        (position, rotation) = self.pose(guard['label'])
        distance = np.linalg.norm(position - guard['position'])
        angle = np.degrees(Rotation.from_matrix(rotation @ guard['rotation'].T).magnitude())
        if distance > 0.004 or angle > 5.0:
            self.verify_grasp_alignment(None, guard['label'], guard['position'], guard['rotation'])

    def monitor_recovery(self):
        guard = getattr(self, 'recovery_guard', None)
        if guard is None:
            return
        (position, rotation) = self.pose(guard['label'])
        shift = float(np.linalg.norm(position - guard['position']))
        angle = float(np.degrees(Rotation.from_matrix(rotation @ guard['rotation'].T).magnitude()))
        if shift > 0.004 or angle > 5.0:
            self.result.setdefault('release_verifications', []).append(dict(label=guard['label'], passed=False, displacement_m=shift, angle_deg=angle))
            raise RuntimeError(guard['label'] + ': open fingers still carry or disturb bottle; abort recovery')

    def verify_grasp_alignment(self, arm, label, intended_center, intended_rotation, translation_limit=0.004, angle_limit=5.0):
        (position, rotation) = self.pose(label)
        translation = float(np.linalg.norm(position - intended_center))
        angle = float(np.degrees(Rotation.from_matrix(rotation @ intended_rotation.T).magnitude()))
        passed = translation <= translation_limit and angle <= angle_limit
        self.result.setdefault('preclamp_pose_checks', []).append(dict(label=label, displacement_m=translation, angle_deg=angle, passed=passed))
        if not passed:
            raise RuntimeError(label + ': bottle moved before clamp; grasp pose is stale')

    def add_runtime_time(self, key, seconds):
        timings = self.result.setdefault('runtime_timing_s', {})
        timings[key] = timings.get(key, 0.0) + seconds

    def capture_after_step(self):
        started = time.perf_counter()
        self.sample()
        self.add_runtime_time('state_export', time.perf_counter() - started)
        if self.recorder is not None and self.step_count * self.physics_dt + 1e-09 >= self.next_capture:
            started = time.perf_counter()
            self.recorder.capture(force=True)
            self.add_runtime_time('camera_rgb_depth_capture', time.perf_counter() - started)
            self.frame_count = self.recorder.frame_count
            self.next_capture += 1 / 30

    def step(self):
        self.check_time_budget()
        from env.robot_manager.control_manager import MetaControl
        started = time.perf_counter()
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.add_runtime_time('control_submit', time.perf_counter() - started)
        started = time.perf_counter()
        self.native_env.sim_step(render=False)
        self.add_runtime_time('physics', time.perf_counter() - started)
        self.step_count += 1
        self.capture_after_step()
        started = time.perf_counter()
        self.history.append({label: self.state(label) for label in BOTTLES})
        self.monitor_preclamp()
        self.monitor_recovery()
        self.monitor_grip()
        self.add_runtime_time('state_and_grip_checks', time.perf_counter() - started)
        now = time.monotonic()
        if now - getattr(self, '_last_timing_snapshot', 0.0) >= 15.0:
            self._last_timing_snapshot = now
            from core.common.collection_guard import atomic_json
            atomic_json(self.args.output_dir / 'runtime_timing.json', dict(step=self.step_count, simulated_seconds=self.step_count * self.physics_dt, timings_s=self.result['runtime_timing_s'], tracking_checks=self.result.get('tracking_checks', [])))

    def monitor_grip(self):
        for (label, hold) in self.grip_holds.items():
            arm = self.arms[hold['arm']]
            if arm.target != label or arm.phase not in CARRY_PHASES or arm.gripper_target > hold['initial_target_m'] + 1e-06 or (label not in self.payload_offsets):
                continue
            (p, r) = self.pose(label)
            (tool_p, tool_r) = arm.pose()
            distance = float(np.linalg.norm(tool_r.T @ (p - tool_p) - self.payload_offsets[label]))
            angle = float(np.degrees(Rotation.from_matrix(tool_r.T @ r @ self.payload_rotations[label].T).magnitude()))
            hold['max_relative_translation_m'] = max(hold['max_relative_translation_m'], distance)
            hold['max_relative_angle_deg'] = max(hold['max_relative_angle_deg'], angle)
            if distance > 0.006 or angle > 6.0:
                raise RuntimeError(f'{label}: early grip stability rejection in {arm.phase}: {distance:.4f}m/{angle:.2f}deg')
            if (distance > 0.00075 or angle > 0.75) and self.step_count - hold['last_tighten_step'] >= round(0.02 / self.physics_dt):
                target = max(0.002, hold['initial_target_m'] - 0.003, arm.gripper_target - 0.0005)
                if target < arm.gripper_target - 1e-07:
                    arm.gripper_target = target
                    commanded = getattr(arm, 'commanded', arm.robot.get_joint_positions())
                    arm.command(commanded[arm.arm], target)
                    hold['last_tighten_step'] = self.step_count
                    hold['tightening_events'].append(dict(step=self.step_count, target_m=target, relative_translation_m=distance, relative_angle_deg=angle))

    def wait(self, seconds):
        for _ in range(max(1, round(seconds / self.physics_dt))):
            self.step()

    def follow(self, arm, path, phase):
        phase_wall_started = time.perf_counter()
        arm.mark(phase)
        print('[ICL060 EXPERT] ' + json.dumps(dict(arm=arm.index, target=arm.target, phase=phase, step=self.step_count)), flush=True)
        start = self.step_count
        original_waypoints = len(path)
        native_path = np.asarray(path, float).copy()
        precision = phase not in ('approach', 'return_to_origin') and len(path) > 1 and (np.max(np.abs(np.diff(path, axis=0))) > 1e-12)
        if precision:
            path = compact_path(path, arm.kine, joint_tolerance=0.002, ee_tolerance=0.0005)
            path = checked_route(path, arm.kine, self.curobo_backend.route_bounds, phase)
        if self.args.motion_profile == 'fast' and phase != 'lower_into_bin':
            path = compact_path(path, arm.kine)
            path = checked_route(path, arm.kine, self.curobo_backend.route_bounds, phase)
        self.result.setdefault('route_compaction', []).append(dict(phase=phase, arm=arm.index, original_waypoints=original_waypoints, executed_knots=len(path)))
        direct = getattr(self.args, 'transfer_mode', 'legacy') == 'direct'
        minimum = PHASE_SECONDS[phase] if direct or self.args.motion_profile == 'fast' else 1.2
        ee_limit = min(self.args.ee_speed, 0.16 if phase == 'lower_into_bin' else 0.25 if phase == 'descend' else 0.22 if phase == 'handover_approach' else self.args.ee_speed)
        limits = dict(joint_speed=min(self.args.joint_speed, 1.8 if direct else 0.65) if phase in CARRY_PHASES else self.args.joint_speed, ee_speed=min(ee_limit, 0.33 if direct else 0.12) if phase in CARRY_PHASES else ee_limit)
        if phase in ('lift_clear', 'trial_lift'):
            limits['joint_speed'] = min(limits['joint_speed'], 0.6)
            limits['ee_speed'] = min(limits['ee_speed'], 0.1)
        needs_open_clearance = phase in ('approach', 'descend') and getattr(self, 'clearance_target', None)
        if needs_open_clearance or hasattr(self, 'self_mesh_clearance'):
            try:
                if hasattr(self, 'self_mesh_clearance'):
                    self.verify_self_collision_path(arm, path, phase)
                if needs_open_clearance:
                    self.verify_open_hand_path(arm, path, phase)
            except RuntimeError as exc:
                if np.array_equal(path, native_path):
                    raise
                path = checked_route(native_path, arm.kine, self.curobo_backend.route_bounds, phase)
                if hasattr(self, 'self_mesh_clearance'):
                    self.verify_self_collision_path(arm, path, phase)
                if needs_open_clearance:
                    self.verify_open_hand_path(arm, path, phase)
                self.result['route_compaction'][-1].update(executed_knots=len(path), restored_native=True, rejection_reason=str(exc))
        sampler = smooth_precision_path if precision else timed_path
        sampling_limits = dict(limits)
        if direct and precision:
            sampling_limits['joint_acceleration'] = (self.hard_lift_acceleration(arm) if getattr(self.args, 'hard', False) and hasattr(self, 'hard_lift_acceleration') and (phase == 'lift_clear') else 2.25 if getattr(self.args, 'hard', False) and phase == 'lift_clear' else 1.5) if phase in ('lift_clear', 'trial_lift') else 4.0 if phase in CARRY_PHASES else 1.5 if phase == 'descend' else 3.0
        if getattr(self.args, 'hard', False) and phase == 'lift_clear':
            self.result['hard_lift_timing'] = dict(joint_acceleration_rad_s2=self.hard_lift_acceleration(arm) if hasattr(self, 'hard_lift_acceleration') else 2.25, joint_speed_rad_s=0.6, ee_speed_m_s=0.1, angular_speed_rad_s=0.55, native_path_geometry_unchanged=True, robot_home_return_required=True)
        continuous = direct and self.args.motion_profile == 'fast' and (phase in CARRY_PHASES or phase == 'release_retreat')
        if continuous:
            acceleration = (self.hard_lift_acceleration(arm) if getattr(self.args, 'hard', False) and hasattr(self, 'hard_lift_acceleration') else 2.25 if getattr(self.args, 'hard', False) else 1.5) if phase == 'lift_clear' else 4.0 if phase in CARRY_PHASES else 3.0
            try:
                samples = continuous_native_path(native_path, arm.kine, self.physics_dt, round(minimum / self.physics_dt), **limits, joint_acceleration=acceleration, angular_speed=0.55 if phase in ('lift_clear', 'handover_stage') else 1.15 if phase in CARRY_PHASES else 1.6)
                checked_route(samples, arm.kine, self.curobo_backend.route_bounds, phase)
                self.result.setdefault('continuous_motion', []).append(dict(phase=phase, arm=arm.index, native_waypoints=len(native_path), command_steps=len(samples), passed=True))
            except RuntimeError as exc:
                self.result.setdefault('continuous_motion', []).append(dict(phase=phase, arm=arm.index, passed=False, fallback_reason=str(exc)))
                continuous = False
        if not continuous:
            samples = sampler(path, arm.kine, self.physics_dt, round(minimum / self.physics_dt), **sampling_limits)
            if phase in CARRY_PHASES:
                samples = limit_angular_speed(samples, arm.kine, self.physics_dt, angular_speed=0.55 if direct and phase in ('lift_clear', 'handover_stage') else 1.15 if direct else 0.25)
        for q in samples:
            if phase in ('approach', 'descend') and getattr(self, 'clearance_target', None):
                check_started = time.perf_counter()
                self.verify_next_open_pose(arm, q)
                self.add_runtime_time('open_hand_online_checks', time.perf_counter() - check_started)
            arm.command(q, arm.gripper_target)
            self.step()
        endpoint = arm.kine.fk(path[-1]) if phase == 'descend' else None
        settle_seconds = 2.0 if phase in ('lift_clear', 'trial_lift') else 1.2 if phase == 'descend' else 0.8
        for _ in range(round(settle_seconds / self.physics_dt)):
            error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
            velocity = float(np.max(np.abs(arm.robot.get_joint_velocities()[arm.arm])))
            tcp_settled = True
            if endpoint is not None:
                (p, r) = arm.pose()
                tcp_settled = np.linalg.norm(p + r @ TCP - (endpoint[:3, 3] + endpoint[:3, :3] @ TCP)) < 0.001
            if error < 0.008 and velocity < 0.06 and tcp_settled:
                break
            self.step()
        error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
        self.result.setdefault('tracking_checks', []).append(dict(phase=phase, arm=arm.index, duration_s=(self.step_count - start) * self.physics_dt, wall_duration_s=time.perf_counter() - phase_wall_started, max_joint_error_rad=error, limits=limits, actual_joint_positions_rad=arm.robot.get_joint_positions()[arm.arm].tolist(), target_joint_positions_rad=np.asarray(path[-1]).tolist(), actual_joint_velocities_rad_s=arm.robot.get_joint_velocities()[arm.arm].tolist(), angular_speed_limit_rad_s=(1.15 if direct else 0.25) if phase in CARRY_PHASES else None))
        if error > 0.05:
            raise RuntimeError(f'{phase}: arm {arm.index} tracking error {error:.4f} rad')
        self.__dict__.setdefault('route_endpoints', {}).setdefault(arm.index, []).append((phase, arm.robot.get_joint_positions()[arm.arm].copy()))

    def move(self, arm, goal_p, goal_r, phase, carried=None, path=None):
        if path is None and phase == 'descend' and getattr(self, 'clearance_target', None):
            path = self.curobo_backend.plan_open_descent(arm.index, arm.robot.get_joint_positions()[arm.arm], np.asarray(goal_p), goal_r, carried)
        if path is None:
            path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], np.asarray(goal_p), goal_r, phase, carried)
        self.follow(arm, path, phase)
        (actual_p, actual_r) = arm.pose()
        if phase == 'descend':
            solver_goal = np.asarray(goal_p, float).copy()
            previous_error = float('inf')
            for feedback in range(3):
                (actual_p, actual_r) = arm.pose()
                residual = np.asarray(goal_p) + goal_r @ TCP - (actual_p + actual_r @ TCP)
                tcp_error = float(np.linalg.norm(residual))
                angle = np.degrees(Rotation.from_matrix(goal_r @ actual_r.T).magnitude())
                self.result.setdefault('measured_grasp_endpoints', []).append(dict(arm=arm.index, tcp_error_m=tcp_error, angle_error_deg=float(angle), feedback_attempt=feedback))
                if tcp_error <= GRASP_TCP_TOLERANCE and angle <= 2.0:
                    break
                if feedback == 2 or tcp_error > 0.008 or angle > 2.0 or (tcp_error >= previous_error * 0.95):
                    raise RuntimeError(f'descend: measured grasp TCP error {tcp_error:.4f}m/{angle:.2f}deg')
                tracking_error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1])))
                if tracking_error > 0.004:
                    raise RuntimeError(f'descend: measured grasp TCP error {tcp_error:.4f}m/{angle:.2f}deg; contact/track obstruction {tracking_error:.4f}rad')
                previous_error = tcp_error
                solver_goal += residual
                correction = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], solver_goal, goal_r, phase, carried)
                self.follow(arm, correction, phase)
                path = correction
        error = np.linalg.norm(actual_p - np.asarray(goal_p))
        angle = np.degrees(Rotation.from_matrix(goal_r @ actual_r.T).magnitude())
        if error > 0.02 or angle > 12:
            raise RuntimeError(f'{phase}: measured tool pose error {error:.4f}m/{angle:.1f}deg')

    def move_object(self, arm, label, center, rotation, phase, path=None):
        goal = np.asarray(center) - rotation @ self.payload_offsets[label]
        self.move(arm, goal, rotation, phase, label, path=path)
        (actual, object_r) = self.pose(label)
        expected_r = rotation @ self.payload_rotations[label]
        position_error = float(np.linalg.norm(actual - np.asarray(center)))
        angle_error = float(np.degrees(Rotation.from_matrix(expected_r @ object_r.T).magnitude()))
        self.result.setdefault('payload_checks', []).append(dict(label=label, phase=phase, position_error_m=position_error, orientation_error_deg=angle_error, actual_center_m=actual.tolist()))
        if position_error > 0.018 or angle_error > 15:
            raise RuntimeError(f'{label}: payload slipped during {phase}: {position_error:.4f}m/{angle_error:.1f}deg')

    def search_pick(self, label):
        search_wall_started = time.perf_counter()
        self.check_time_budget()
        self.__dict__.setdefault('direct_route_references', {}).pop(label, None)
        self.clearance_target = label
        budget = getattr(getattr(self, 'args', None), 'search_seconds', 90.0)
        full_deadline = time.monotonic() + budget
        direct = getattr(self.args, 'transfer_mode', 'legacy') == 'direct' and (not getattr(self, '_allow_handover_search', False))
        self._direct_only_search = direct
        self.search_deadline = min(full_deadline, time.monotonic() + budget * 0.7) if direct else full_deadline
        self._direct_pick_search = direct
        try:
            try:
                return self._search_pick(label)
            except (RuntimeError, TimeoutError) as exc:
                if not direct or time.monotonic() >= min(full_deadline, getattr(self, 'episode_deadline', float('inf'))):
                    raise
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                if isinstance(exc, TimeoutError):
                    self.result.setdefault('grasp_search', []).extend(getattr(self, '_current_search_attempts', []))
                self.result.setdefault('direct_route_fallbacks', []).append(dict(label=label, reason=str(exc)))
                self._direct_pick_search = False
                self.search_deadline = full_deadline
                self.__dict__.pop('_current_search_attempts', None)
                try:
                    return self._search_pick(label)
                except (RuntimeError, TimeoutError) as fallback:
                    if any((token in str(fallback).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                        raise
                    self.result.setdefault('direct_pickup_deferrals', []).append(dict(label=label, reason=str(fallback), before_contact=True))
                    raise NoDirectPickup(f'{label}: same-arm routes exhausted before pickup: {fallback}') from fallback
        except TimeoutError:
            self.result.setdefault('grasp_search', []).extend(getattr(self, '_current_search_attempts', []))
            raise
        finally:
            self.add_runtime_time('grasp_search_wall', time.perf_counter() - search_wall_started)
            self.search_deadline = None
            self._direct_pick_search = False
            self._direct_only_search = False
            self.__dict__.pop('_current_search_attempts', None)

    def prioritize_grasp_choices(self, label, choices, center, object_r):
        """Screen open-hand geometry before spending GPU time on pose plans."""
        parts = [part for target in self.native_objects for part in self.clearance_target_parts(target)] if hasattr(self, 'open_hand_clearance') else []
        (valid, rejected, seen) = ([], [], set())
        screening_deadline = time.monotonic() + min(30.0, max(2.0, getattr(getattr(self, 'args', None), 'search_seconds', 90.0) * 0.12))
        unranked = []
        for (choice_index, choice) in enumerate(choices):
            self.check_time_budget()
            if time.monotonic() >= screening_deadline and valid:
                unranked = choices[choice_index:]
                break
            (name, down, side) = choice[:3]
            down = down / np.linalg.norm(down)
            rotation = np.column_stack([down, side, np.cross(down, side)])
            shift = choice[3] if len(choice) > 3 else np.zeros(3)
            key = tuple(np.round(np.r_[rotation.ravel(), shift], 9))
            if key in seen:
                continue
            seen.add(key)
            grasp = center + shift + np.array([0.0, 0.0, 0.006]) - rotation @ TCP
            try:
                tool = np.eye(4)
                tool[:3, :3] = rotation
                tool[:3, 3] = grasp
                for part in parts:
                    self.open_hand_clearance.check_tool_pose(tool, *part, **{'cylindrical': True} if getattr(part, 'cylindrical', False) else {})
                if getattr(self.args, 'hard', False):
                    from .hard_clutter_clearance import verify_tool_pose
                    verify_tool_pose(self, tool, 'grasp_screen')
                offset = rotation.T @ (center - grasp)
                pre = grasp - down * 0.04
                scores = []
                for arm in self.arms:
                    (desired_object, desired_tool) = self.direct_orientation_for_arm(object_r, rotation, offset, arm)
                    half_z = float((np.abs(desired_object) @ np.array([0.035, 0.035, 0.11]))[2])
                    z = max(self.bin_high[2] + half_z + 0.025, self.bin_high[2] + 0.045 + float((desired_tool @ offset)[2]))
                    goal = np.array([*self.bin_center[:2], z]) - desired_tool @ offset
                    score = max(np.linalg.norm(pre - arm.kine.base[:3, 3]), np.linalg.norm(goal - arm.kine.base[:3, 3]))
                    if hasattr(arm, 'pose'):
                        (current_p, current_r) = arm.pose()
                        angle = Rotation.from_matrix(rotation @ current_r.T).magnitude()
                        score += 0.35 * np.linalg.norm(pre - current_p) + 0.04 * angle
                    scores.append((float(score), float(goal[2])))
                (score, goal_z) = min(scores)
                if name.startswith('diagonal_top_transverse_+0'):
                    score -= 0.025
            except RuntimeError as exc:
                rejected.append(dict(candidate=name, reason=str(exc)))
                continue
            valid.append((float(score), choice, goal_z))
        valid.sort(key=lambda row: row[0])
        profile = getattr(getattr(self, 'args', None), 'grasp_profile', 0)
        if profile:
            preferred = valid[profile::3]
            valid = preferred + [row for (i, row) in enumerate(valid) if i % 3 != profile]
        hints = getattr(getattr(self, 'args', None), 'preferred_grasps', {}).get(label, [])
        if hints:
            priority = {name: i for (i, name) in enumerate(hints)}
            valid.sort(key=lambda row: priority.get(row[1][0], len(priority)))
        self.result.setdefault('grasp_candidate_screening', []).append(dict(label=label, rejected=rejected, ranked=[dict(candidate=row[1][0], reach_score_m=row[0], deposit_tool_z_m=row[2]) for row in valid]))
        if not valid:
            raise RuntimeError(label + ': no geometrically clear grasp candidates')
        return [row[1] for row in valid] + unranked

    def _search_pick(self, label):
        self.__dict__.setdefault('direct_pickups', {})[label] = False
        (center, object_r) = self.pose(label)
        upright = abs(object_r[2, 2]) > 0.8
        outward = np.sign(center[0] - self.bin_center[0]) or 1.0
        lateral = [('outside_x', np.array([-0.82 * outward, 0.0, -0.572]), np.array([0.0, 1.0, 0.0])), ('front_y', np.array([0.0, 0.8, -0.6]), np.array([1.0, 0.0, 0.0])), ('rear_y', np.array([0.0, -0.8, -0.6]), np.array([1.0, 0.0, 0.0]))]
        standard = ('diagonal_top', np.array([0.0, 0.6, -0.8]), np.array([1.0, 0.0, 0.0]))
        if upright:
            horizontal = ('horizontal_outside', np.array([-outward, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
            front_horizontal = ('horizontal_front', np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
            radial = []
            for yaw in (45, 135, 225, 315, 0, 90, 180, 270, 22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5):
                angle = np.radians(yaw)
                down = np.array([np.cos(angle), np.sin(angle), 0.0])
                side = np.array([-down[1], down[0], 0.0])
                radial.append((f'radial_{yaw}', down, side))
            overhead = []
            for yaw in (0, 45, 90, 135, 180, 225, 270, 315):
                angle = np.radians(yaw)
                overhead.append((f'vertical_top_{yaw}', np.array([0.0, 0.0, -1.0]), np.array([np.cos(angle), np.sin(angle), 0.0])))
            choices = [*overhead, front_horizontal, horizontal, *radial, *lateral, standard]
        else:
            axis = object_r[:, 2].copy()
            axis[2] = 0.0
            axis /= np.linalg.norm(axis)
            axial = ('axial_from_base', 0.9 * axis + np.array([0.0, 0.0, -0.435]), np.array([-axis[1], axis[0], 0.0]))
            base_shift = -0.025 * axis
            centered_base_shift = base_shift - 0.5 * np.dot(base_shift, standard[2]) * standard[2]
            centered_base_band = ('diagonal_top_centered_base_band', standard[1], standard[2], centered_base_shift)
            base_band = ('diagonal_top_base_band', standard[1], standard[2], base_shift)
            front_base_band = ('front_y_base_band', lateral[1][1], lateral[1][2], -0.025 * axis)
            standard_target_exempt = ('diagonal_top_target_proxy_exempt', standard[1], standard[2])
            away = -1.0 if np.dot(center[:2] - self.bin_center[:2], axis[:2]) < 0 else 1.0
            away_shift = 0.03 * away * axis
            away_shift -= np.dot(away_shift, standard[2]) * standard[2]
            away_band = ('diagonal_top_away_band_target_proxy_exempt', standard[1], standard[2], away_shift)
            half = np.abs(self.bin_rotation.T @ object_r) @ np.array([0.035, 0.035, 0.11])
            bin_local = self.bin_rotation.T @ (center - self.bin_center)
            gap = np.maximum(np.abs(bin_local[:2]) - 0.125 * np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))[:2] - half[:2], 0.0)
            near_bin = np.linalg.norm(gap) < 0.04
            axis_band = ('diagonal_top_axis_band_target_proxy_exempt', -0.6 * axis + np.array([0.0, 0.0, -0.8]), np.array([-axis[1], axis[0], 0.0]), 0.025 * away * axis)
            steep_band = ('diagonal_top_axis_steep_band_target_proxy_exempt', -0.4 * axis + np.array([0.0, 0.0, -np.sqrt(0.84)]), np.array([-axis[1], axis[0], 0.0]), 0.025 * away * axis)
            central_axis = (axis_band[0] + '_center', *axis_band[1:3])
            central_steep = (steep_band[0] + '_center', *steep_band[1:3])
            transverse = transverse_grasps(axis)
            upper_band = [(name + '_upper_body', down, side, 0.04 * object_r[:, 2]) for (name, down, side) in transverse]
            axis_choices = [central_axis, central_steep]
            if near_bin:
                axis_choices += [axis_band, steep_band, away_band]
            axial_scan = []
            for tilt in (0.2, 0.75, 0.9):
                down = -tilt * axis + np.array([0.0, 0.0, -np.sqrt(1 - tilt * tilt)])
                for jaw in (1.0, -1.0):
                    axial_scan.append((f'diagonal_top_axis_scan_{tilt:g}_{jaw:+g}_target_proxy_exempt_center', down, jaw * np.array([-axis[1], axis[0], 0.0])))
            choices = transverse + upper_band + axis_choices + [standard, centered_base_band, base_band, standard_target_exempt, lateral[1], front_base_band, axial, lateral[0], lateral[2]] + axial_scan
        profile = getattr(self.args, 'grasp_profile', 0)
        extra_lift = 0.085 if upright or near_bin else 0.035
        if upright:
            choices = choices[profile:] + choices[:profile]
        else:
            order = ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), (8, 9, 10, 11, 6, 7, 2, 3, 4, 5, 0, 1), (10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1))[profile]
            choices = [choices[index] for index in order] + choices[12:]
            if profile:
                flat_jaw = [choice for choice in choices if 'axis' in choice[0] and choice[0].endswith('_center')]
                flat_names = {choice[0] for choice in flat_jaw}
                choices = flat_jaw + [choice for choice in choices if choice[0] not in flat_names]
        if not upright:
            centered = [c for c in choices if 'axis' in c[0] and c[0].endswith('_center')]
            choices = centered + [c for c in choices if c[0] not in {x[0] for x in centered}]
            body_bands = []
            for tilt in (1.0, 0.9, 0.6, 0.4, 0.2):
                for shift in (0.02, 0.04, 0.06):
                    for direction in (-1.0, 1.0):
                        down = direction * tilt * axis + np.array([0.0, 0.0, -np.sqrt(1 - tilt * tilt)])
                        for jaw in (1.0, -1.0):
                            body_bands.append((f'diagonal_top_axis_body_{direction:+g}_{tilt:g}_{shift:g}_{jaw:+g}', down, jaw * np.array([-axis[1], axis[0], 0.0]), -direction * shift * axis))
            choices = body_bands + choices
        cap_choices = []
        bottle_axis = object_r[:, 2]
        if not upright:
            for shift in getattr(self.args, 'neck_contact_bands', (0.095, 0.08, 0.105)):
                for tilt in (1.0, 0.9, 0.6, 0.4, 0.2, 0.0):
                    for direction in (-1.0, 1.0):
                        down = direction * tilt * axis + np.array([0.0, 0.0, -np.sqrt(1 - tilt * tilt)])
                        for jaw in (1.0, -1.0):
                            cap_choices.append((f'cap_neck_{shift:g}_{direction:+g}_{tilt:g}_{jaw:+g}', down, jaw * np.array([-axis[1], axis[0], 0.0]), shift * bottle_axis))
        else:
            for shift in (0.095, 0.08):
                cap_choices.extend(((name + '_cap_neck', down, side, shift * bottle_axis) for (name, down, side) in choices))
        body_choices = choices
        if upright:
            body_choices = choices + [(name + f'_body_band_{shift:g}', down, side, shift * bottle_axis) for shift in (0.025, 0.04, 0.055) for (name, down, side) in choices]
        choices = []
        for index in range(max(len(body_choices), len(cap_choices))):
            if index < len(body_choices):
                choices.append(body_choices[index])
            if index < len(cap_choices):
                choices.append(cap_choices[index])
        if getattr(self.args, 'hard', False):
            from .hard_clutter_clearance import scale_grasp_contact_shifts
            choices = scale_grasp_contact_shifts(self, label, choices)
        if getattr(self.args, 'body_grasps_only', False):
            choices = [choice for choice in choices if 'cap_neck' not in choice[0]]
        if getattr(self, '_direct_pick_search', False) or getattr(self.args, 'rank_fallback_grasps', False):
            choices = self.prioritize_grasp_choices(label, choices, center, object_r)
        attempts = []
        self._current_search_attempts = attempts
        handover_fallback = None
        arms = sorted(self.arms, key=lambda a: np.linalg.norm(center[:2] - a.kine.base[:2, 3]))
        for choice in choices:
            self.check_time_budget()
            (name, down, side) = choice[:3]
            contact_shift = choice[3] if len(choice) > 3 else np.zeros(3)
            down = down / np.linalg.norm(down)
            rotation = np.column_stack([down, side, np.cross(down, side)])
            tcp = center + contact_shift + np.array([0.0, 0.0, 0.006])
            grasp = tcp - rotation @ TCP
            if hasattr(self, 'open_hand_clearance'):
                tool = np.eye(4)
                tool[:3, 3] = grasp
                tool[:3, :3] = rotation
                try:
                    for target in self.native_objects:
                        for part in self.clearance_target_parts(target):
                            self.open_hand_clearance.check_tool_pose(tool, *part, **{'cylindrical': True} if getattr(part, 'cylindrical', False) else {})
                    if getattr(self.args, 'hard', False):
                        from .hard_clutter_clearance import verify_tool_pose
                        verify_tool_pose(self, tool, 'grasp_endpoint')
                except RuntimeError as exc:
                    attempts.append(dict(label=label, candidate=name, reachable=False, error=str(exc)))
                    continue
            heights = (0.02, 0.04, 0.065, 0.14) if upright else tuple(getattr(self.args, 'lying_pregrasp_distances', (0.04,) if getattr(self, '_direct_pick_search', False) else (0.065,)))
            for height in heights:
                pre = grasp - down * height
                for arm in arms:
                    candidate_key = (label, arm.index, name)
                    if candidate_key in getattr(self, 'rejected_grasps', set()):
                        continue
                    if getattr(self.args, 'hard', False) and getattr(self, '_direct_pick_search', False) and (candidate_key in getattr(self, '_hard_deferred_transfer_choices', set())):
                        continue
                    current = arm.robot.get_joint_positions()[arm.arm]
                    try:
                        if hasattr(self, 'open_hand_clearance'):
                            (pos, rot, half) = self.clearance_target_pose(label)
                            if abs(rotation[:, 1] @ object_r[:, 2]) > 0.2 and (not upright):
                                raise RuntimeError('pregrasp clearance: jaw closing axis crosses bottle length')
                        if getattr(self.args, 'hard', False):
                            from .hard_clutter_clearance import verify_tool_pose
                            pre_tool = np.eye(4)
                            pre_tool[:3, :3] = rotation
                            pre_tool[:3, 3] = pre
                            verify_tool_pose(self, pre_tool, 'pregrasp_endpoint')
                        try:
                            first = self.curobo_backend.plan_pose(arm.index, current, pre, rotation, 'approach', label)
                        except RuntimeError as exc:
                            if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                                raise
                            if not hasattr(self, 'open_hand_clearance'):
                                raise
                            staging = pre + np.array([0.0, 0.0, 0.08])
                            high_path = self.curobo_backend.plan_pose(arm.index, current, staging, rotation, 'approach', label)
                            entry_path = self.curobo_backend.plan_pose(arm.index, high_path[-1], pre, rotation, 'approach', label)
                            first = np.concatenate([high_path, entry_path[1:]])
                        if hasattr(self, 'open_hand_clearance'):
                            descent = self.curobo_backend.plan_open_descent(arm.index, first[-1], grasp, rotation, label)
                        else:
                            descent = self.curobo_backend.plan_pose(arm.index, first[-1], grasp, rotation, 'descend', label)
                        if getattr(self.args, 'pregrasp_check', None):
                            row = dict(label=label, arm=arm.index, candidate=name, reachable=True, diagnostic_only=True)
                            attempts.append(row)
                            self.result.setdefault('grasp_search', []).extend(attempts)
                            return (arm, pre, grasp, rotation, first)
                        offset = rotation.T @ (center - grasp)
                        relative = rotation.T @ object_r
                        if getattr(self, '_direct_pick_search', False):
                            self._active_direct_grasp_candidate = candidate_key
                            try:
                                direct_plan = self.plan_direct_transfer(arm, label, center, object_r, offset, descent[-1], rotation)
                            finally:
                                self._active_direct_grasp_candidate = None
                            row = dict(label=label, arm=arm.index, candidate=name, pre_height_m=height, reachable=True, direct_transfer=True, contact_shift_m=contact_shift.tolist())
                            attempts.append(row)
                            self.result.setdefault('grasp_search', []).extend(attempts)
                            if getattr(self.args, 'hard', False):
                                self.__dict__.setdefault('_verified_grasp_descents', {})[label] = dict(arm=arm.index, goal_p=grasp.copy(), goal_r=rotation.copy(), path=descent.copy())
                            self.__dict__.setdefault('direct_pickups', {})[label] = True
                            self.__dict__.setdefault('direct_route_references', {})[label] = direct_plan
                            print('GRASP_SELECTED', json.dumps(row), flush=True)
                            return (arm, pre, grasp, rotation, first)
                        trial = grasp + np.array([0.0, 0.0, 0.052])
                        trial_path = self.curobo_backend.plan_pose(arm.index, descent[-1], trial, rotation, 'trial_lift', label)
                        lifted = center + np.array([0.0, 0.0, 0.052 + extra_lift])
                        lift_path = self.curobo_backend.plan_pose(arm.index, trial_path[-1], lifted - rotation @ offset, rotation, 'lift_clear', label)
                        staged = self.carry_staging_center(lifted, object_r)
                        if not np.allclose(staged, lifted):
                            lift_path = self.curobo_backend.plan_pose(arm.index, lift_path[-1], staged - rotation @ offset, rotation, 'lift_clear', label)
                            lifted = staged
                        try:
                            self.plan_placement(arm, label, lifted, object_r, offset, relative, lift_path[-1], rotation)
                        except RuntimeError as exc:
                            if 'no verified carry orientation' not in str(exc):
                                raise
                            if getattr(self, '_direct_only_search', False):
                                raise
                            self.plan_handover_stage(arm, label, offset, relative, lift_path[-1])
                            row = dict(label=label, arm=arm.index, candidate=name, pre_height_m=height, reachable=True, requires_handover=True, clear_lift_m=extra_lift, contact_shift_m=contact_shift.tolist())
                            if handover_fallback is None:
                                handover_fallback = (arm, pre.copy(), grasp.copy(), rotation.copy(), first.copy(), row)
                            attempts.append(row)
                            self.result.setdefault('grasp_search', []).extend(attempts)
                            self.__dict__.setdefault('pickup_lifts', {})[label] = extra_lift
                            row['selected_handover_fallback'] = True
                            return (arm, pre, grasp, rotation, first)
                    except RuntimeError as exc:
                        if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                            raise
                        attempts.append(dict(label=label, arm=arm.index, candidate=name, pre_height_m=height, reachable=False, error=str(exc)))
                        print('GRASP_SEARCH', json.dumps(attempts[-1])[:700], flush=True)
                    else:
                        attempts.append(dict(label=label, arm=arm.index, candidate=name, pre_height_m=height, reachable=True, clear_lift_m=extra_lift, contact_shift_m=contact_shift.tolist()))
                        print('GRASP_SELECTED', json.dumps(attempts[-1]), flush=True)
                        self.result.setdefault('grasp_search', []).extend(attempts)
                        self.__dict__.setdefault('pickup_lifts', {})[label] = extra_lift
                        return (arm, pre, grasp, rotation, first)
        if handover_fallback is not None:
            (arm, pre, grasp, rotation, first, row) = handover_fallback
            attempts.append(dict(row, selected_handover_fallback=True))
            self.result.setdefault('grasp_search', []).extend(attempts)
            self.__dict__.setdefault('pickup_lifts', {})[label] = extra_lift
            return (arm, pre, grasp, rotation, first)
        self.result.setdefault('grasp_search', []).extend(attempts)
        raise RuntimeError(f'{label}: no cuRobo physical pinch route')

    def grip(self, arm, target, seconds):
        start = arm.robot.get_joint_positions()[arm.grip].mean()
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        steps = max(1, round(seconds / self.physics_dt))
        for i in range(steps):
            arm.gripper_target = float(start + (target - start) * (i + 1) / steps)
            arm.command(q, arm.gripper_target)
            self.step()

    def close_on_contact(self, arm, label):
        """Find sustained bilateral resistance, then apply bounded compression."""
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        target = float(np.mean(arm.robot.get_joint_positions()[arm.grip]))
        contact_window = deque(maxlen=max(2, round(0.06 / self.physics_dt)))
        (starting_position, _) = self.pose(label)
        closing_speed = 0.025
        last = {}
        for _ in range(round(2.5 / self.physics_dt)):
            target = max(0.002, target - closing_speed * self.physics_dt)
            arm.gripper_target = target
            arm.command(q, target)
            self.step()
            measured = np.asarray(arm.robot.get_joint_positions()[arm.grip], float)
            contact_window.append(measured.copy())
            stationary = len(contact_window) == contact_window.maxlen and np.max(np.ptp(np.stack(contact_window), axis=0)) < 0.0008
            contact = bool(np.min(measured - target) > 0.0008 and stationary and (np.ptp(measured) < 0.008) and (np.max(measured) < OPEN - 0.002))
            last = dict(target_m=target, finger_positions_m=measured.tolist(), closing_speed_m_s=closing_speed, finger_velocities_m_s=np.asarray(arm.robot.get_joint_velocities()[arm.grip], float).tolist(), window_range_m=np.ptp(np.stack(contact_window), axis=0).tolist(), contact=contact)
            if contact:
                hold_target = max(0.002, float(np.min(measured)) - CONTACT_COMPRESSION)
                ramp_start = min(float(arm.gripper_target), hold_target + CONTACT_COMPRESSION)
                preload_steps = max(1, round(0.35 / self.physics_dt))
                for index in range(preload_steps):
                    fraction = (index + 1) / preload_steps
                    arm.gripper_target = float(ramp_start + (hold_target - ramp_start) * fraction)
                    arm.command(q, arm.gripper_target)
                    self.step()
                window = deque(maxlen=max(2, round(0.15 / self.physics_dt)))
                stable_steps = max(2, round(0.15 / self.physics_dt))
                stable_count = 0
                for _ in range(max(stable_steps, round(0.6 / self.physics_dt))):
                    arm.command(q, hold_target)
                    self.step()
                    measured = np.asarray(arm.robot.get_joint_positions()[arm.grip], float)
                    window.append(measured.copy())
                    resisted = bool(np.min(np.asarray(window) - hold_target) >= 0.0006 and np.max(np.asarray(window)) < OPEN - 0.002)
                    settled = len(window) == window.maxlen and np.max(np.ptp(np.asarray(window), axis=0)) <= 0.001
                    if resisted and settled:
                        stable_count = len(window)
                        break
                else:
                    raise RuntimeError(label + ': contact lost during clamp preload')
                last['preload_stable_seconds'] = stable_count * self.physics_dt
                last['preload_final_window_range_m'] = np.ptp(np.asarray(window), axis=0).tolist()
                (position, _) = self.pose(label)
                last['bottle_displacement_m'] = float(np.linalg.norm(position - starting_position))
                self.result.setdefault('contact_diagnostics', []).append(dict(label=label, arm=arm.index, passed=True, **last))
                hold = dict(label=label, arm=arm.index, contact_positions_m=measured.tolist(), initial_target_m=hold_target, compression_m=CONTACT_COMPRESSION, max_relative_translation_m=0.0, max_relative_angle_deg=0.0, last_tighten_step=self.step_count, tightening_events=[])
                self.grip_holds[label] = hold
                self.result.setdefault('adaptive_grasps', []).append(hold)
                return
            if target <= 0.002 and np.max(measured) < 0.003:
                break
        (position, _) = self.pose(label)
        last['bottle_displacement_m'] = float(np.linalg.norm(position - starting_position))
        self.result.setdefault('contact_diagnostics', []).append(dict(label=label, arm=arm.index, passed=False, **last))
        raise RuntimeError(label + ': no sustained bilateral finger contact')

    def pickup(self, label):
        for recovery in range(2):
            try:
                return self.pickup_once(label)
            except RuntimeError as exc:
                message = str(exc)
                contact_failure = 'physical pinch failed trial lift' in message or 'descend: measured grasp TCP error' in message or 'no sustained bilateral finger contact' in message or ('contact lost during clamp preload' in message) or ('bottle moved before clamp' in message)
                selected = next((row for row in reversed(self.result.get('grasp_search', [])) if row['label'] == label and row.get('reachable')), None)
                empty_tracking_failure = selected is not None and 'tracking error' in message and (self.arms[selected['arm']].phase in ('approach', 'descend'))
                if not contact_failure and (not empty_tracking_failure) or recovery == 1 or selected is None:
                    raise
                arm = self.arms[selected['arm']]
                self.__dict__.setdefault('rejected_grasps', set()).add((label, arm.index, selected['candidate']))
                self.result.setdefault('pickup_recoveries', []).append(dict(label=label, arm=arm.index, candidate=selected['candidate'], reason=str(exc)))
                self.grip(arm, OPEN, 0.25)
                arm.target = None
                self.grip_holds.pop(label, None)
                self.wait(0.3)
                try:
                    self.recover_empty_grasp(arm, label)
                except RuntimeError as recovery_error:
                    self.result.setdefault('pickup_recovery_failures', []).append(dict(label=label, original_error=message, recovery_error=str(recovery_error)))
                    raise RuntimeError(f'{label}: pickup failed ({message}); safe recovery failed ({recovery_error})') from exc
        raise RuntimeError(label + ': physical pickup recovery exhausted')

    def recover_empty_grasp(self, arm, label):
        """Prove open-hand disengagement before any return-to-home or regrasp."""
        previous = next((q for (phase, q) in reversed(getattr(self, 'route_endpoints', {}).get(arm.index, [])) if phase == 'approach'), None)
        if previous is None:
            raise RuntimeError(label + ': no verified approach endpoint for safe release')
        (position, rotation) = self.pose(label)
        (tool_start, _) = arm.pose()
        self.recovery_guard = dict(label=label, position=position.copy(), rotation=rotation.copy())
        self.curobo_backend._preflight_released = label
        try:
            path = self.curobo_backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], previous, 'release_retreat')
            self.follow(arm, path, 'release_retreat')
            self.wait(0.15)
            self.monitor_recovery()
            (tool_end, _) = arm.pose()
            tool_travel = float(np.linalg.norm(tool_end - tool_start))
            if tool_travel < 0.02 or min(arm.robot.get_joint_positions()[arm.grip]) < OPEN - 0.001:
                raise RuntimeError(label + ': release separation not verified')
            self.result.setdefault('release_verifications', []).append(dict(label=label, passed=True, tool_displacement_m=tool_travel, bottle_displacement_m=float(np.linalg.norm(self.pose(label)[0] - position))))
        finally:
            self.recovery_guard = None
            self.curobo_backend._preflight_released = None
        self.payload_offsets.pop(label, None)
        self.payload_rotations.pop(label, None)
        path = self.curobo_backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], self.parking[arm.index], 'return_to_origin')
        self.follow(arm, path, 'return_to_origin')

    def direct_deposit_orientation(self, object_r, tool_r):
        half = np.abs(self.bin_rotation.T @ object_r) @ np.array([0.035, 0.035, 0.11])
        limit = 0.105 * np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))[:2] - 0.001
        if np.all(half[:2] <= limit):
            return (object_r, tool_r)
        axis = self.bin_rotation.T @ object_r[:, 2]
        yaw = np.arctan2(axis[1], axis[0])
        turns = sorted((float((target - yaw + np.pi) % (2 * np.pi) - np.pi) for target in np.radians([45.0, 135.0, 225.0, 315.0])), key=abs)
        for turn in turns:
            world_turn = Rotation.from_rotvec(self.bin_rotation[:, 2] * turn).as_matrix()
            desired = world_turn @ object_r
            half = np.abs(self.bin_rotation.T @ desired) @ np.array([0.035, 0.035, 0.11])
            if np.all(half[:2] <= limit):
                return (desired, world_turn @ tool_r)
        axis = object_r[:, 2]
        target = np.array([0.0, 0.0, 1.0])
        cross = np.cross(axis, target)
        sine = np.linalg.norm(cross)
        angle = float(np.arccos(np.clip(axis @ target, -1.0, 1.0)))
        if sine > 1e-08:
            turn = Rotation.from_rotvec(cross / sine * angle).as_matrix()
        else:
            turn = np.eye(3) if axis @ target > 0 else Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_matrix()
        desired = turn @ object_r
        if np.any((np.abs(self.bin_rotation.T @ desired) @ np.array([0.035, 0.035, 0.11]))[:2] > limit):
            raise RuntimeError('direct transfer: bottle does not fit scaled opening')
        return (desired, turn @ tool_r)

    def direct_orientation_for_arm(self, object_r, tool_r, offset, arm):
        (desired_object, desired_tool) = self.direct_deposit_orientation(object_r, tool_r)
        if desired_object[2, 2] < 0.8:
            return (desired_object, desired_tool)
        toward_base = arm.kine.base[:2, 3] - self.bin_center[:2]
        world_offset = (desired_tool @ offset)[:2]
        if np.linalg.norm(toward_base) < 1e-08 or np.linalg.norm(world_offset) < 1e-08:
            return (desired_object, desired_tool)
        yaw = np.arctan2(-toward_base[1], -toward_base[0]) - np.arctan2(world_offset[1], world_offset[0])
        turn = Rotation.from_euler('z', yaw).as_matrix()
        return (turn @ desired_object, turn @ desired_tool)

    def verify_carried_path(self, arm, label, path, offset, relative, phase):
        scale = np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))
        boxes = [([x, 0.0, 0.0], [0.02, 0.25, 0.22]) for x in (-0.115, 0.115)]
        boxes += [([0.0, y, 0.0], [0.21, 0.02, 0.22]) for y in (-0.115, 0.115)]
        boxes += [([0.0, 0.0, -0.074], [0.25, 0.25, 0.072])]
        obstacles = [(f'dustbin_wall_{i}', self.bin_center + self.bin_rotation @ (np.asarray(c) * scale), self.bin_rotation, np.asarray(d) * scale / 2) for (i, (c, d)) in enumerate(boxes)]
        for other in self.native_objects:
            if other != label:
                (position, rotation) = self.pose(other)
                obstacles.append((other, position, rotation, np.array([0.035, 0.035, 0.11])))
        rows = np.asarray(path)
        previous = rows[0]
        samples = 0
        for current in rows:
            ticks = max(1, int(np.ceil(np.max(np.abs(current - previous)) / 0.025)))
            for fraction in np.arange(1, ticks + 1) / ticks:
                samples += 1
                if samples % 16 == 0:
                    self.check_time_budget()
                tool = arm.kine.fk(previous + fraction * (current - previous))
                center = tool[:3, 3] + tool[:3, :3] @ offset
                rotation = tool[:3, :3] @ relative
                for (name, position, object_r, half) in obstacles:
                    if boxes_overlap(center, rotation, np.array([0.035, 0.035, 0.11]), position, object_r, half, 0.001):
                        raise RuntimeError(f'{phase}: carried {label} intersects {name}')
            previous = current
        self.result.setdefault('carried_path_checks', []).append(dict(label=label, phase=phase, samples=samples, passed=True))

    def plan_carry_continuation(self, arm, label, start, position, rotation, phase, *, late_xy_shift=None):
        try:
            return self.curobo_backend.plan_pose(arm.index, start, position, rotation, phase, label)
        except RuntimeError as exc:
            if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                raise
            reason = str(exc)
        origin = arm.kine.fk(start)
        delta = Rotation.from_matrix(rotation @ origin[:3, :3].T).as_rotvec()
        paths = []
        current = start
        for progress in (1 / 3, 2 / 3, 1.0):
            self.check_time_budget()
            target = origin[:3, 3] + progress * (position - origin[:3, 3])
            if late_xy_shift is not None:
                inward_progress = max(0.0, (progress - 1 / 3) / (2 / 3))
                target -= (progress - inward_progress) * np.asarray(late_xy_shift)
            target_r = Rotation.from_rotvec(delta * progress).as_matrix() @ origin[:3, :3]
            path = self.curobo_backend.plan_pose(arm.index, current, target, target_r, phase, label)
            paths.append(path if not paths else path[1:])
            current = path[-1]
        combined = checked_route(np.concatenate(paths), arm.kine, self.curobo_backend.route_bounds, phase)
        self.result.setdefault('carry_continuation', []).append(dict(label=label, arm=arm.index, phase=phase, segments=3, direct_failure=reason, whole_route_checked=True))
        return combined

    def direct_drop_positions(self, index, half, label):
        """Rank 2-D landing positions using measured, previously released bottles."""
        limit = 0.105 * np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))[:2] - 0.001
        available = limit - np.asarray(half[:2])
        if np.any(available < -1e-06):
            raise RuntimeError('direct drop: bottle footprint does not fit opening')
        available = np.maximum(available, 0.0)
        if not self.deposit_slots:
            slot = float(np.clip(self.pick_deposit_slot(index), -available[0], available[0]))
            return [self.bin_center + self.bin_rotation @ np.array([slot, 0.0, 0.0])]
        occupied = []
        for previous in self.deposit_slots:
            (position, rotation) = self.pose(previous)
            local = self.bin_rotation.T @ (position - self.bin_center)
            extent = np.abs(self.bin_rotation.T @ rotation) @ np.array([0.035, 0.035, 0.11])
            occupied.append(dict(label=previous, measured_center_m=position.tolist(), local_center=local[:2].tolist(), footprint_half=extent[:2].tolist()))
        candidates = []
        for x in (-0.85, -0.5, 0.0, 0.5, 0.85):
            for y in (-0.85, -0.5, 0.0, 0.5, 0.85):
                xy = available * np.array([x, y])
                clearances = []
                distances = []
                for other in occupied:
                    delta = xy - np.array(other['local_center'])
                    excess = np.abs(delta) - (half[:2] + np.array(other['footprint_half']))
                    clearance = float(np.linalg.norm(np.maximum(excess, 0.0))) if np.any(excess > 0.0) else float(np.max(excess))
                    clearances.append(clearance)
                    distances.append(float(np.linalg.norm(delta)))
                candidates.append((min(clearances), min(distances), xy))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        positions = [self.bin_center + self.bin_rotation @ np.r_[xy, 0.0] for (_, _, xy) in candidates]
        self.result.setdefault('adaptive_drop_targets', []).append(dict(label=label, occupied=occupied, candidates=[dict(local_xy_m=xy.tolist(), projected_clearance_m=gap, center_distance_m=distance) for (gap, distance, xy) in candidates]))
        return positions

    def replan_direct_reference(self, arm, label, reference, object_r, offset, start, rotation, *, already_lifted=False):
        """Re-solve verified world targets using the measured grasp and scene.

        Small contact jitter should not select a new wrist orientation on an
        IK boundary. Every segment is still solved by cuRobo from the measured
        start and checked with the measured payload; no old joint route is run.
        """
        relative = rotation.T @ object_r
        offset_error = float(np.linalg.norm(offset - reference['payload_offset']))
        relative_error = float(np.degrees(Rotation.from_matrix(relative @ reference['payload_relative'].T).magnitude()))
        if offset_error > 0.012 or relative_error > 8.0:
            raise RuntimeError(f'{label}: measured grasp differs from preflight ({offset_error:.4f}m/{relative_error:.2f}deg)')
        if offset_error > 0.008 or relative_error > 5.0:
            self.result.setdefault('measured_grasp_route_rebuilds', []).append(dict(label=label, offset_error_m=offset_error, relative_error_deg=relative_error))
            (center, measured_r) = self.pose(label)
            return self.plan_direct_transfer(arm, label, center, measured_r, offset, start, rotation, already_lifted=already_lifted)
        paths = []
        current = start
        measured_waypoints = []
        for (position, target_r) in reference['lift_tool_waypoints']:
            object_center = np.asarray(position) + target_r @ reference['payload_offset']
            object_rotation = target_r @ reference['payload_relative']
            measured_tool_r = object_rotation @ relative.T
            measured_waypoints.append((object_center - measured_tool_r @ offset, measured_tool_r))
        if not already_lifted:
            for (position, target_r) in measured_waypoints:
                path = self.plan_carry_continuation(arm, label, current, position, target_r, 'lift_clear')
                self.verify_carried_path(arm, label, path, offset, relative, 'lift_clear')
                paths.append(path if not paths else path[1:])
                current = path[-1]
        target_r = reference['rotation'] @ reference['payload_relative'] @ relative.T
        above = np.asarray(reference['above']).copy()
        transfer_tool_position = above - target_r @ offset
        transfer = self.plan_carry_continuation(arm, label, current, transfer_tool_position, target_r, 'transfer_above_bin')
        self.verify_carried_path(arm, label, transfer, offset, relative, 'transfer_above_bin')
        (lift_p, lift_r) = measured_waypoints[-1]
        self.result.setdefault('measured_direct_replans', []).append(dict(label=label, arm=arm.index, offset_error_m=offset_error, relative_error_deg=relative_error, already_lifted=already_lifted, targets_preserved=True, object_targets_preserved=True, native_routes_resolved=True))
        return dict(reference, lift_center=lift_p + lift_r @ offset, lift_rotation=lift_r, lift_path=np.concatenate(paths) if paths else None, transfer_path=transfer, above=above, rotation=target_r, transfer_tool_position=transfer_tool_position, lift_tool_waypoints=measured_waypoints, payload_offset=offset.copy(), payload_relative=relative.copy(), slot=float((self.bin_rotation.T @ (above - self.bin_center))[0]))

    def plan_direct_transfer(self, arm, label, center, object_r, offset, start, rotation, *, already_lifted=False, reference=None):
        if reference is not None:
            return self.replan_direct_reference(arm, label, reference, object_r, offset, start, rotation, already_lifted=already_lifted)
        grasp_rotation = rotation.copy()
        initial_vertical_half = float((np.abs(object_r) @ np.array([0.035, 0.035, 0.11]))[2])
        relative = rotation.T @ object_r
        (object_r, rotation) = self.direct_orientation_for_arm(object_r, rotation, offset, arm)
        half = np.abs(self.bin_rotation.T @ object_r) @ np.array([0.035, 0.035, 0.11])
        self.deposit_axis = self.bin_rotation[:, 0]
        drop_positions = self.direct_drop_positions(arm.index, half, label)
        vertical_half = float((np.abs(object_r) @ np.array([0.035, 0.035, 0.11]))[2])
        height = max(center[2] if already_lifted else center[2] + 0.06, self.bin_high[2] + vertical_half + 0.025, self.bin_high[2] + 0.045 + float((rotation @ offset)[2]))
        if not already_lifted:
            height = max(height, self.bin_high[2] + initial_vertical_half + 0.025)
        for previous in self.deposit_slots:
            if getattr(self, 'separated_release_targets', False):
                continue
            (position, previous_r) = self.pose(previous)
            height = max(height, position[2] + float((np.abs(previous_r) @ np.array([0.035, 0.035, 0.11]))[2]) + vertical_half + 0.025)
        lift_xy = np.asarray(center[:2]).copy()
        lifted = np.array([*lift_xy, height])
        lift_path = None
        lift_rotation = grasp_rotation
        lift_tool_waypoints = []
        if not already_lifted:
            if vertical_half > initial_vertical_half + 0.03:
                clear_center = np.asarray(center) + np.array([0.0, 0.0, 0.052])
                lift_tool_waypoints.append((clear_center - grasp_rotation @ offset, grasp_rotation.copy()))
                initial_lift = self.plan_carry_continuation(arm, label, start, clear_center - grasp_rotation @ offset, grasp_rotation, 'lift_clear')
                self.verify_carried_path(arm, label, initial_lift, offset, relative, 'lift_clear')
                turned_lift = self.plan_carry_continuation(arm, label, initial_lift[-1], lifted - rotation @ offset, rotation, 'lift_clear')
                self.verify_carried_path(arm, label, turned_lift, offset, relative, 'lift_clear')
                lift_path = np.concatenate([initial_lift, turned_lift[1:]])
                lift_rotation = rotation
            else:
                lift_path = self.plan_carry_continuation(arm, label, start, lifted - grasp_rotation @ offset, grasp_rotation, 'lift_clear')
                self.verify_carried_path(arm, label, lift_path, offset, relative, 'lift_clear')
        lift_tool_waypoints.append((lifted - lift_rotation @ offset, lift_rotation.copy()))
        last_error = None
        for target in drop_positions[:4]:
            above = target.copy()
            above[2] = height
            try:
                transfer = self.plan_carry_continuation(arm, label, start if lift_path is None else lift_path[-1], above - rotation @ offset, rotation, 'transfer_above_bin')
                self.verify_carried_path(arm, label, transfer, offset, relative, 'transfer_above_bin')
            except RuntimeError as exc:
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                last_error = exc
                self.result.setdefault('drop_target_route_checks', []).append(dict(label=label, target_m=above.tolist(), reachable=False, reason=str(exc)))
                continue
            self.result.setdefault('drop_target_route_checks', []).append(dict(label=label, target_m=above.tolist(), reachable=True))
            break
        else:
            raise RuntimeError(f'direct transfer: no reachable separated drop target: {last_error}')
        slot = float((self.bin_rotation.T @ (above - self.bin_center))[0])
        return dict(lift_center=lifted, lift_path=lift_path, above=above, lower=None, lower_path=None, release_mode='aligned_gravity_drop', rotation=rotation, lift_rotation=lift_rotation, transfer_path=transfer, slot=slot, lift_tool_waypoints=lift_tool_waypoints, transfer_tool_position=above - rotation @ offset, payload_offset=offset.copy(), payload_relative=relative.copy())

    def lift_direct_pickup(self, arm, label):
        self.wait(0.06)
        (before, object_r) = self.pose(label)
        (tool_p, tool_r) = arm.pose()
        offset = tool_r.T @ (before - tool_p)
        self.payload_offsets[label] = offset
        self.payload_rotations[label] = tool_r.T @ object_r
        plan = self.plan_direct_transfer(arm, label, before, object_r, offset, arm.robot.get_joint_positions()[arm.arm], tool_r, reference=getattr(self, 'direct_route_references', {}).get(label))
        self.move_object(arm, label, plan['lift_center'], plan['lift_rotation'], 'lift_clear', path=plan['lift_path'])
        (lifted, actual_r) = self.pose(label)
        rise = float(lifted[2] - before[2])
        self.result.setdefault('physical_grasps', []).append(dict(label=label, arm=arm.index, rise_m=rise, single_lift=True))
        if rise < 0.018:
            raise RuntimeError(f'{label}: physical pinch failed single lift ({rise:.4f}m)')
        self.lifted.add(label)
        (tool_p, tool_r) = arm.pose()
        self.payload_offsets[label] = tool_r.T @ (lifted - tool_p)
        self.payload_rotations[label] = tool_r.T @ actual_r
        return arm

    def place_direct(self, arm, label, allow_handover=True):
        (center, object_r) = self.pose(label)
        try:
            plan = self.plan_direct_transfer(arm, label, center, object_r, self.payload_offsets[label], arm.robot.get_joint_positions()[arm.arm], arm.pose()[1], already_lifted=True, reference=getattr(self, 'direct_route_references', {}).get(label))
        except RuntimeError as exc:
            if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                raise
            self.result.setdefault('direct_route_fallbacks', []).append(dict(label=label, reason=str(exc)))
            self.direct_pickups[label] = False
            try:
                return self.place(arm, label, allow_handover=False)
            except RuntimeError as same_arm_error:
                if not allow_handover or any((token in str(same_arm_error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                self.result.setdefault('same_arm_placement_failures', []).append(dict(label=label, arm=arm.index, reason=str(same_arm_error)))
            receiver = self.handover(arm, label)
            self.direct_pickups[label] = False
            return self.place(receiver, label, allow_handover=False)
        self.move_object(arm, label, plan['above'], plan['rotation'], 'transfer_above_bin', path=plan['transfer_path'])
        release_center = plan['above'].copy()
        if hasattr(self, 'target_local_bounds'):
            for descent in (0.05, 0.03):
                lower = plan['above'] - np.array([0.0, 0.0, descent])
                offset = self.payload_offsets[label]
                relative = self.payload_rotations[label]
                try:
                    path = self.plan_carry_continuation(arm, label, arm.robot.get_joint_positions()[arm.arm], lower - plan['rotation'] @ offset, plan['rotation'], 'lower_into_bin')
                    self.verify_carried_path(arm, label, path, offset, relative, 'lower_into_bin')
                except RuntimeError as exc:
                    if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                        raise
                    self.result.setdefault('controlled_release_search', []).append(dict(label=label, descent_m=descent, passed=False, reason=str(exc)))
                    continue
                self.move_object(arm, label, lower, plan['rotation'], 'lower_into_bin', path=path)
                release_center = lower
                self.result.setdefault('controlled_release_search', []).append(dict(label=label, descent_m=descent, passed=True))
                break
        self.result.setdefault('aligned_releases', []).append(dict(label=label, planned_center_m=release_center.tolist(), mode='checked_short_descent_then_gravity'))
        return self.finish_deposit(arm, label, plan['slot'], verify_opening=True)

    def verify_release_opening(self, label):
        """Check the measured bottle footprint before opening the fingers."""
        (position, rotation) = self.pose(label)
        local = self.bin_rotation.T @ (position - self.bin_center)
        half = np.abs(self.bin_rotation.T @ rotation) @ np.array([0.035, 0.035, 0.11])
        inner = 0.105 * np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))[:2]
        margin = inner - (np.abs(local[:2]) + half[:2])
        aligned = bool(np.all(margin >= -1e-06))
        self.result.setdefault('release_alignment_checks', []).append(dict(label=label, measured_center_m=position.tolist(), footprint_margin_xy_m=margin.tolist(), passed=aligned))
        if not aligned:
            raise RuntimeError(f'{label}: release footprint is not aligned inside bin opening')

    def pickup_once(self, label):
        (arm, pre, grasp, rotation, first) = self.search_pick(label)
        (initial_center, initial_rotation) = self.pose(label)
        arm.target = label
        self.clearance_target = label
        self.preclamp_guard = dict(label=label, position=initial_center.copy(), rotation=initial_rotation.copy())
        try:
            self.move(arm, pre, rotation, 'approach', path=first)
            self.move(arm, grasp, rotation, 'descend', label)
        finally:
            self.preclamp_guard = None
        self.verify_grasp_alignment(arm, label, initial_center, initial_rotation)
        self.verify_next_open_pose(arm, arm.robot.get_joint_positions()[arm.arm])
        self.clearance_target = None
        self.close_on_contact(arm, label)
        self.verify_grasp_alignment(arm, label, initial_center, initial_rotation, 0.012, 8.0)
        if getattr(self, 'direct_pickups', {}).get(label, False):
            return self.lift_direct_pickup(arm, label)
        self.wait(0.2)
        (before, _) = self.pose(label)
        self.move(arm, grasp + np.array([0, 0, 0.052]), rotation, 'trial_lift', label)
        (lifted, object_r) = self.pose(label)
        rise = float(lifted[2] - before[2])
        self.result.setdefault('physical_grasps', []).append(dict(label=label, arm=arm.index, rise_m=rise))
        if rise < 0.018:
            raise RuntimeError(f'{label}: physical pinch failed trial lift ({rise:.4f}m)')
        self.lifted.add(label)
        self.wait(0.15)
        (lifted, object_r) = self.pose(label)
        (tool_p, tool_r) = arm.pose()
        self.payload_offsets[label] = tool_r.T @ (lifted - tool_p)
        self.payload_rotations[label] = tool_r.T @ object_r
        self.move_object(arm, label, lifted + np.array([0, 0, self.pickup_lifts[label]]), tool_r, 'lift_clear')
        (current, object_r) = self.pose(label)
        staged = self.carry_staging_center(current, object_r)
        if not np.allclose(staged, current):
            self.result.setdefault('carry_staging', []).append(dict(label=label, from_m=current.tolist(), to_m=staged.tolist()))
            self.move_object(arm, label, staged, tool_r, 'lift_clear')
        return arm

    def carry_staging_center(self, center, object_r):
        """Move a horizontal payload away from the wall before turning it."""
        center = np.asarray(center, float)
        target = center.copy()
        half = np.abs(self.bin_rotation.T @ object_r) @ np.array([0.035, 0.035, 0.11])
        local = self.bin_rotation.T @ (center - self.bin_center)
        gap = np.maximum(np.abs(local[:2]) - 0.125 * np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))[:2] - half[:2], 0.0)
        half_height = (np.abs(object_r) @ np.array([0.035, 0.035, 0.11]))[2]
        if abs(object_r[2, 2]) < 0.8 and np.linalg.norm(gap) < 0.06 and (center[2] - half_height < self.bin_high[2] + 0.01):
            direction = center[:2] - self.bin_center[:2]
            length = np.linalg.norm(direction)
            if length < 1e-06:
                raise RuntimeError('Horizontal payload starts over the bin cavity')
            target[:2] += 0.1 * direction / length
        return target

    def plan_handover_path(self, giver, label, start, position, rotation, deadline=None):
        try:
            return self.curobo_backend.plan_pose(giver.index, start, position, rotation, 'handover_stage', label)
        except RuntimeError as exc:
            if not any((token in str(exc) for token in ('winding route rejected', 'leaves route corridor'))):
                raise
            origin = giver.kine.fk(start)
            delta = Rotation.from_matrix(rotation @ origin[:3, :3].T).as_rotvec()
            middle_rotation = Rotation.from_rotvec(delta * 0.5).as_matrix() @ origin[:3, :3]
            middle = (origin[:3, 3] + position) / 2
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError('handover candidate budget exhausted')
            first = self.curobo_backend.plan_pose(giver.index, start, middle, middle_rotation, 'handover_stage', label)
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError('handover candidate budget exhausted')
            second = self.curobo_backend.plan_pose(giver.index, first[-1], position, rotation, 'handover_stage', label)
            path = np.concatenate([first, second[1:]])
            return checked_route(path, giver.kine, self.curobo_backend.route_bounds, 'handover_stage')

    def plan_handover_stage(self, giver, label, offset, relative, start):
        lever = relative.T @ offset
        radial = np.array([lever[0], lever[1], 0.0])
        if np.linalg.norm(radial) < 0.02:
            raise RuntimeError(f'{label}: no radial clearance for handover')
        radial /= np.linalg.norm(radial)
        axial = np.array([0.0, 0.0, 1.0])
        local = np.column_stack([radial, np.cross(axial, radial), axial])
        axis = np.array([0.0, 1.0, 0.0])
        world_radial = np.array([1.0 if giver.index == 0 else -1.0, 0.0, 0.0])
        object_rotation = np.column_stack([world_radial, np.cross(axis, world_radial), axis]) @ local.T
        front = min(-0.22, self.bin_low[1] - 0.13)
        centers = [np.array([x, front + dy, z]) for (x, dy, z) in ((0.0, 0.0, 0.99), (0.04 * world_radial[0], 0.0, 0.99), (0.0, -0.04, 0.99), (0.0, 0.0, 0.94), (0.0, 0.0, 1.04), (-0.04 * world_radial[0], 0.0, 0.99))]
        candidates = [(center, object_rotation) for center in centers]
        candidates += [(center, Rotation.from_rotvec(axis * np.radians(angle)).as_matrix() @ object_rotation) for angle in (-20.0, 20.0) for center in centers[:3]]
        key = (label, giver.index)
        hints = self.__dict__.setdefault('handover_targets', {})
        if label in getattr(self, 'payload_offsets', {}) and key in hints:
            candidates.insert(0, hints[key])
        started = time.monotonic()
        budget = 12.0
        deadline = getattr(self, 'search_deadline', None)
        if deadline is not None:
            budget = min(budget, max(0.0, (deadline - started) / 2))
        attempts = []
        audit = dict(label=label, arm=giver.index, attempts=attempts, passed=False)
        self.__dict__.setdefault('result', {}).setdefault('handover_search', []).append(audit)
        for (center, desired_object_rotation) in candidates:
            self.check_time_budget()
            if time.monotonic() - started >= budget:
                break
            tool_rotation = desired_object_rotation @ relative.T
            row = dict(center_m=center.tolist(), object_quaternion_wxyz=quaternion(desired_object_rotation))
            try:
                path = self.plan_handover_path(giver, label, start, center - tool_rotation @ offset, tool_rotation, deadline=started + budget)
            except RuntimeError as exc:
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                row.update(reachable=False, error=str(exc))
                attempts.append(row)
                continue
            row['reachable'] = True
            attempts.append(row)
            hints[key] = (center.copy(), desired_object_rotation.copy())
            audit['passed'] = True
            return (center, tool_rotation, path)
        audit['budget_exhausted'] = time.monotonic() - started >= budget
        raise RuntimeError(f'{label}: no verified handover stage within candidate budget')

    def handover(self, giver, label):
        receiver = self.arms[1 - giver.index]
        (center, giver_r, path) = self.plan_handover_stage(giver, label, self.payload_offsets[label], self.payload_rotations[label], giver.robot.get_joint_positions()[giver.arm])
        self.move_object(giver, label, center, giver_r, 'handover_stage', path=path)
        (center, object_r) = self.pose(label)
        direction = np.array([1.0 if receiver.index == 0 else -1.0, 0.0, 0.0])
        side = np.array([0.0, 0.0, 1.0])
        recipient_r = np.column_stack([direction, side, np.cross(direction, side)])
        contact = center - 0.065 * object_r[:, 2]
        target = contact - recipient_r @ TCP
        pre = target - 0.075 * direction
        receiver.target = label
        self.move(receiver, pre, recipient_r, 'handover_approach', label)
        self.move(receiver, target, recipient_r, 'handover_approach', label)
        self.close_on_contact(receiver, label)
        self.grip(giver, OPEN, 0.1)
        giver.target = None
        self.wait(0.04)
        (giver_p, giver_r) = giver.pose()
        away = np.array([-1.0 if giver.index == 0 else 1.0, 0.0, 0.0])
        self.move(giver, giver_p + 0.1 * away, giver_r, 'handover_retreat')
        (before, object_r) = self.pose(label)
        (tool_p, tool_r) = receiver.pose()
        self.payload_offsets[label] = tool_r.T @ (before - tool_p)
        self.payload_rotations[label] = tool_r.T @ object_r
        self.move_object(receiver, label, before + np.array([0, 0, 0.028]), tool_r, 'trial_lift')
        (after, _) = self.pose(label)
        if after[2] - before[2] < 0.01:
            raise RuntimeError(f'{label}: physical handover failed')
        self.handover_count += 1
        self.result.setdefault('handovers', []).append(dict(label=label, giver=giver.index, receiver=receiver.index, rise_m=float(after[2] - before[2])))
        receiver.mark('lift_clear')
        path = self.curobo_backend.plan_joints(giver.index, giver.robot.get_joint_positions()[giver.arm], self.parking[giver.index], 'return_to_origin')
        self.follow(giver, path, 'return_to_origin')
        return receiver

    def deposit_position(self, slot):
        axis = getattr(self, 'deposit_axis', self.bin_rotation[:, 0])
        return self.bin_center + axis * slot

    def release_center(self, slot, rotation, offset, half_height, ceiling, rim_clearance=None):
        center = self.deposit_position(slot)
        margin = getattr(self, 'release_clearance', 0.075) if rim_clearance is None else rim_clearance
        center[2] = max(self.bin_high[2] + margin, self.bin_high[2] + margin + float((rotation @ offset)[2]))
        for previous in self.deposit_slots:
            (position, object_r) = self.pose(previous)
            previous_half = np.abs(object_r) @ np.array([0.035, 0.035, 0.11])
            current_xy_half = 0.035 if half_height >= 0.09 else 0.11
            if np.all(np.abs(position[:2] - center[:2]) < previous_half[:2] + current_xy_half + 0.005):
                top = position[2] + previous_half[2]
                center[2] = max(center[2], top + half_height + 0.012)
        center[2] = min(center[2], ceiling)
        return center

    def pick_deposit_slot(self, index):
        preferred = -0.04 if index == 0 else 0.04
        if not self.deposit_slots:
            return preferred
        occupied = [self.pose(label)[0] for label in self.deposit_slots]

        def clearance(slot):
            center = self.deposit_position(slot)
            return min((float(np.linalg.norm(center[:2] - position[:2])) for position in occupied))
        return max((preferred, -preferred), key=clearance)

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        already_upright = object_r[2, 2] > 0.8
        lever = relative.T @ offset
        toward_base = arm.kine.base[:2, 3] - self.bin_center[:2]
        inward_yaw = float(np.degrees(np.arctan2(-toward_base[1], -toward_base[0]) - np.arctan2(lever[1], lever[0])))
        yaws = [inward_yaw + delta for delta in (0, -30, 30, -60, 60)] + [180, 90, 270, 0]
        orientations = ([(None, object_r)] if already_upright else []) + [(yaw, Rotation.from_euler('z', yaw, degrees=True).as_matrix()) for yaw in yaws]
        orientation_checks = []
        profile = getattr(getattr(self, 'args', None), 'grasp_profile', 0)
        margins = (0.045, 0.06, 0.075)
        placement_started = time.monotonic()
        placement_budget = getattr(getattr(self, 'args', None), 'placement_seconds', 15.0)
        search_deadline = getattr(self, 'search_deadline', None)
        if search_deadline is not None:
            placement_budget = min(placement_budget, max(0.0, (search_deadline - placement_started) / 2))
        failed_poses = {}

        def plan_pose(start_joints, position, rotation, phase):
            self.check_time_budget()
            if time.monotonic() - placement_started >= placement_budget:
                raise RuntimeError('placement candidate budget exhausted')
            key = (phase, np.asarray(start_joints).tobytes(), np.asarray(position).tobytes(), np.asarray(rotation).tobytes())
            if key in failed_poses:
                raise RuntimeError(failed_poses[key])
            try:
                return self.curobo_backend.plan_pose(arm.index, start_joints, position, rotation, phase, label)
            except RuntimeError as exc:
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                failed_poses[key] = str(exc)
                raise
        for (yaw, placement_r, rim_clearance, deposit_axis) in [(yaw, rotation, margin, axis) for (yaw, rotation) in orientations for margin in margins for axis in (np.array([1.0, 0.0, 0.0]), self.bin_rotation[:, 0])]:
            self.check_time_budget()
            if time.monotonic() - placement_started >= placement_budget:
                self.result.setdefault('placement_orientation_search', []).append(dict(label=label, attempts=orientation_checks, budget_exhausted=True))
                raise RuntimeError(label + ': no verified carry orientation within placement budget')
            self.deposit_axis = deposit_axis
            half_height = float((np.abs(placement_r) @ np.array([0.035, 0.035, 0.11]))[2])
            clearance_z = self.bin_high[2] + half_height + 0.02
            for previous in self.deposit_slots:
                (previous_p, previous_r) = self.pose(previous)
                previous_top = previous_p[2] + (np.abs(previous_r) @ np.array([0.035, 0.035, 0.11]))[2]
                clearance_z = max(clearance_z, previous_top + half_height + 0.025)
            slot = self.pick_deposit_slot(arm.index)
            desired_r = tool_rotation if already_upright and yaw is None else placement_r @ relative.T
            clearance_z = max(clearance_z, self.bin_high[2] + rim_clearance + float((desired_r @ offset)[2]))
            high = max(current[2], 0.95, self.bin_high[2] + rim_clearance + float((desired_r @ offset)[2]))
            target = np.array([current[0], current[1], high])
            try:
                reorient_path = plan_pose(start, target - desired_r @ offset, desired_r, 'reorient')
                raised = target.copy()
                raised[2] = clearance_z
                raised_path = plan_pose(reorient_path[-1], raised - desired_r @ offset, desired_r, 'transfer_above_bin')
                over = np.array([*self.deposit_position(slot)[:2], raised[2]])
                over_path = plan_pose(raised_path[-1], over - desired_r @ offset, desired_r, 'transfer_above_bin')
                lower = self.release_center(slot, desired_r, offset, half_height, clearance_z, rim_clearance)
                lower_path = plan_pose(over_path[-1], lower - desired_r @ offset, desired_r, 'lower_into_bin')
                if hasattr(self, 'parking'):
                    self.curobo_backend._preflight_released = label
                    try:
                        try:
                            self.curobo_backend.plan_joints(arm.index, lower_path[-1], self.parking[arm.index], 'release_retreat')
                        except RuntimeError as escape_error:
                            if any((token in str(escape_error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                                raise
                            endpoint = arm.kine.fk(lower_path[-1])
                            away = -endpoint[:3, 0].copy()
                            away[2] = 0.0
                            if np.linalg.norm(away) < 0.1:
                                away = arm.kine.base[:3, 3] - endpoint[:3, 3]
                                away[2] = 0.0
                            away /= np.linalg.norm(away)
                            escape_path = self.curobo_backend.plan_pose(arm.index, lower_path[-1], endpoint[:3, 3] + 0.1 * away, endpoint[:3, :3], 'release_retreat', label)
                            self.curobo_backend.plan_joints(arm.index, escape_path[-1], self.parking[arm.index], 'release_retreat')
                    finally:
                        self.curobo_backend._preflight_released = None
            except RuntimeError as exc:
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                orientation_checks.append(dict(yaw_deg=yaw, reachable=False, error=str(exc)))
                continue
            orientation_checks.append(dict(yaw_deg=yaw, reachable=True, reorient_center_z_m=high, wrist_clearance_m=rim_clearance, deposit_axis_world=deposit_axis.tolist()))
            self.release_clearance = rim_clearance
            break
        else:
            self.result.setdefault('placement_orientation_search', []).append(dict(label=label, attempts=orientation_checks))
            raise RuntimeError(f'{label}: no verified carry orientation')
        self.result.setdefault('placement_orientation_search', []).append(dict(label=label, attempts=orientation_checks))
        return (target, desired_r, reorient_path, placement_r, already_upright, clearance_z, slot, half_height)

    def settle_release(self, label):
        window = deque(maxlen=max(2, round(0.12 / self.physics_dt) + 1))
        for _ in range(round(1.2 / self.physics_dt)):
            state = self.state(label)
            window.append(state)
            if len(window) == window.maxlen:
                points = np.array([x['position_m'] for x in window])
                rotations = Rotation.from_quat([np.roll(x['quaternion_wxyz'], -1) for x in window])
                distance = float(np.max(np.linalg.norm(points - points[0], axis=1)))
                angle = float(np.max((rotations * rotations[0].inv()).magnitude()))
                if distance < 0.001 and angle < np.radians(1.0):
                    self.result.setdefault('release_settling', []).append(dict(label=label, window_s=0.12, measured_position_range_m=distance, measured_orientation_range_deg=float(np.degrees(angle)), sdk_linear_speed_m_s=float(np.linalg.norm(state['linear_velocity_m_s'])), sdk_angular_speed_rad_s=float(np.linalg.norm(state['angular_velocity_rad_s']))))
                    return
            self.step()
        raise RuntimeError(f'{label}: held bottle did not settle before release')

    def place(self, arm, label, allow_handover=True):
        if getattr(self, 'direct_pickups', {}).get(label, False):
            return self.place_direct(arm, label, allow_handover)
        (current, object_r) = self.pose(label)
        try:
            plan = self.plan_placement(arm, label, current, object_r, self.payload_offsets[label], self.payload_rotations[label], arm.robot.get_joint_positions()[arm.arm], arm.pose()[1])
        except RuntimeError as exc:
            if not allow_handover or 'no verified carry orientation' not in str(exc):
                raise
            receiver = self.handover(arm, label)
            return self.place(receiver, label, allow_handover=False)
        (target, desired_r, reorient_path, placement_r, already_upright, clearance_z, slot_x, half_height) = plan
        self.move_object(arm, label, target, desired_r, 'reorient', path=reorient_path)
        (aligned, _) = self.pose(label)
        clearance = np.array([aligned[0], aligned[1], clearance_z])
        self.move_object(arm, label, clearance, desired_r, 'transfer_above_bin')
        bin_xy = self.deposit_position(slot_x)[:2]
        above = np.array([bin_xy[0], bin_xy[1], clearance_z])
        try:
            self.move_object(arm, label, above, desired_r, 'transfer_above_bin')
        except RuntimeError as exc:
            if not allow_handover or ('cuRobo' not in str(exc) and 'planning' not in str(exc)):
                raise
            arm = self.handover(arm, label)
            desired_r = placement_r @ self.payload_rotations[label].T
            slot_x = self.pick_deposit_slot(arm.index)
            bin_xy = self.deposit_position(slot_x)[:2]
            above = np.array([bin_xy[0], bin_xy[1], clearance_z])
            self.move_object(arm, label, above, desired_r, 'transfer_above_bin')
        lower = self.release_center(slot_x, desired_r, self.payload_offsets[label], half_height, above[2])
        self.move_object(arm, label, lower, desired_r, 'lower_into_bin')
        return self.finish_deposit(arm, label, slot_x)

    def finish_deposit(self, arm, label, slot_x, *, verify_opening=False):
        self.settle_release(label)
        if verify_opening:
            self.verify_release_opening(label)
        self.grip(arm, OPEN, 0.1)
        self.wait(0.25)
        self.deposited.add(label)
        self.deposit_slots[label] = slot_x
        (tool_p, tool_r) = arm.pose()
        away = -tool_r[:, 0].copy()
        away[2] = 0.0
        if np.linalg.norm(away) < 0.1:
            away = arm.kine.base[:3, 3] - tool_p
            away[2] = 0.0
        away /= np.linalg.norm(away)
        retreat_candidates = [(0.04, 0.1), (0.07, 0.12), (0.1, 0.15)]
        if tool_p[2] >= self.bin_high[2] + 0.075:
            retreat_candidates.insert(0, (0.0, 0.075))
        for (rise, rim_clearance) in retreat_candidates:
            clear = tool_p.copy()
            clear[2] = max(tool_p[2] + rise, self.bin_high[2] + rim_clearance)
            current = arm.robot.get_joint_positions()[arm.arm]
            try:
                up_path = self.curobo_backend.plan_pose(arm.index, current, clear, tool_r, 'release_retreat') if rise else None
                away_path = self.curobo_backend.plan_pose(arm.index, up_path[-1] if up_path is not None else current, clear + 0.1 * away, tool_r, 'release_retreat')
            except RuntimeError as exc:
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                self.result.setdefault('release_retreat_search', []).append(dict(arm=arm.index, rise_m=rise, reachable=False, reason=str(exc)))
                if rise == 0.1:
                    rotations = [Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ tool_r for yaw in (-15.0, 15.0, -30.0, 30.0)]
                    rotations.append(arm.kine.fk(self.parking[arm.index])[:3, :3])
                    fallback = None
                    for rotation in rotations:
                        target = tool_p + 0.1 * away
                        try:
                            path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], target, rotation, 'release_retreat')
                        except RuntimeError as alternative_error:
                            if any((token in str(alternative_error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                                raise
                            continue
                        fallback = (target, rotation, path)
                        break
                    if fallback is None:
                        targets = [self.parking[arm.index]]
                        endpoints = getattr(self, 'route_endpoints', {}).get(arm.index, [])
                        targets += [q for (phase, q) in reversed(endpoints) if phase in ('transfer_above_bin', 'reorient', 'lift_clear')][:6]
                        for (number, goal) in enumerate(targets):
                            try:
                                path = self.curobo_backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], goal, 'release_retreat')
                            except RuntimeError as joint_error:
                                if any((token in str(joint_error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                                    raise
                                if number == len(targets) - 1:
                                    raise
                            else:
                                break
                        self.result.setdefault('release_retreat_search', []).append(dict(arm=arm.index, reachable=True, native_joint_return=True, previous_verified_waypoint=number > 0))
                        self.follow(arm, path, 'release_retreat')
                        break
                    (target, rotation, path) = fallback
                    self.result.setdefault('release_retreat_search', []).append(dict(arm=arm.index, reachable=True, free_empty_wrist_orientation=True))
                    self.move(arm, target, rotation, 'release_retreat', path=path)
                    break
                continue
            self.result.setdefault('release_retreat_search', []).append(dict(arm=arm.index, rise_m=rise, reachable=True))
            if up_path is not None:
                self.move(arm, clear, tool_r, 'release_retreat', path=up_path)
            self.move(arm, clear + 0.1 * away, tool_r, 'release_retreat', path=away_path)
            break
        arm.target = None
        self.result.setdefault('deposits', []).append(dict(label=label, arm=arm.index, bin_center_m=self.bin_center.tolist()))
        path = self.curobo_backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], self.parking[arm.index], 'return_to_origin')
        self.follow(arm, path, 'return_to_origin')
        return arm

    def evaluate(self):
        window = list(self.history)[-max(1, round(0.4 / self.physics_dt)):]
        checks = dict(physical_lifts_verified=set(BOTTLES) <= self.lifted, released=all((min(a.robot.get_joint_positions()[a.grip]) > 0.04 for a in self.arms)), robots_parked=all((np.max(np.abs(a.robot.get_joint_positions()[a.arm] - self.parking[a.index])) < 0.06 for a in self.arms)), both_inside=True, stationary=len(window) >= round(0.35 / self.physics_dt))
        observations = {}
        for label in BOTTLES:
            rows = [row[label] for row in window]
            p = np.array([row['position_m'] for row in rows])
            v = np.array([row['linear_velocity_m_s'] for row in rows])
            w = np.array([row['angular_velocity_rad_s'] for row in rows])
            inside = bin_contains_centers(p, self.bin_center, self.bin_rotation, self.bin_low, self.bin_high, xy_limit=0.085 * np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))[:2])
            stable = bool(np.max(np.linalg.norm(v, axis=1)) < 0.035 and np.max(np.linalg.norm(w, axis=1)) < 0.35)
            observations[label] = dict(inside=inside, stable=stable, final_position_m=p[-1].tolist(), max_linear_speed_m_s=float(np.max(np.linalg.norm(v, axis=1))))
            checks['both_inside'] &= inside
            checks['stationary'] &= stable
        checks['observations'] = observations
        checks['success'] = all((value for (key, value) in checks.items() if key != 'observations'))
        return checks

    def pickup_order(self):
        if getattr(self.args, 'transfer_mode', 'legacy') == 'direct':
            scores = []
            preferred = tuple(reversed(BOTTLES)) if getattr(self.args, 'grasp_profile', 0) == 1 else BOTTLES
            for label in BOTTLES:
                (center, rotation) = self.pose(label)
                approach = min((float(np.linalg.norm(center[:2] - arm.kine.base[:2, 3])) for arm in self.arms))
                transfer = float(np.linalg.norm(center[:2] - self.bin_center[:2]))
                upright = bool(abs(rotation[2, 2]) > 0.8)
                scores.append((not upright, preferred.index(label), approach + transfer, label))
            scores.sort()
            self.result.setdefault('pickup_order_decisions', []).append([dict(label=label, upright=not tilted, route_distance_estimate_m=score) for (tilted, _, score, label) in scores])
            return tuple((label for (_, _, _, label) in scores))
        profile = getattr(self.args, 'grasp_profile', 0)
        if profile == 1:
            return tuple(reversed(BOTTLES))
        if profile == 2:
            return tuple(sorted(BOTTLES, key=lambda label: float(np.linalg.norm(self.pose(label)[0][:2] - self.bin_center[:2]))))
        return BOTTLES

    def check_open_approach(self, label):
        (arm, pre, grasp, rotation, first) = self.search_pick(label)
        (center, object_r) = self.pose(label)
        self.preclamp_guard = dict(label=label, position=center.copy(), rotation=object_r.copy())
        arm.target = label
        try:
            self.move(arm, pre, rotation, 'approach', path=first)
            self.move(arm, grasp, rotation, 'descend', label)
            self.verify_next_open_pose(arm, arm.robot.get_joint_positions()[arm.arm])
            path = self.curobo_backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], self.parking[arm.index], 'return_to_origin')
            self.verify_open_hand_path(arm, path, 'return_to_origin')
            self.follow(arm, path, 'return_to_origin')
            (position, new_r) = self.pose(label)
            self.result.setdefault('pregrasp_diagnostics', []).append(dict(label=label, passed=True, bottle_displacement_m=float(np.linalg.norm(position - center)), bottle_angle_change_deg=float(np.degrees(Rotation.from_matrix(new_r @ object_r.T).magnitude())), fingers_open=True))
        finally:
            self.preclamp_guard = None
            self.clearance_target = None
            arm.target = None

    def run(self):
        if getattr(self.args, 'control_check', False):
            self.result.update(expert_collection_skipped=True, control_check_passed=False)
        else:
            self.setup_video()
        self.wait(0.2)
        if self.args.scene_check:
            self.wait(0.5)
            self.result.update(diagnostic_passed=True, expert_collection_skipped=True)
            return
        self.curobo_backend = Backend(self)
        if getattr(self.args, 'pregrasp_check', None):
            self.result['expert_collection_skipped'] = True
            for label in BOTTLES if self.args.pregrasp_check == 'both' else [self.args.pregrasp_check]:
                self.check_open_approach(label)
            self.result.update(pregrasp_check_passed=True, diagnostic_passed=True)
            if getattr(self.args, 'control_check', False):
                self.result['control_check_passed'] = True
            return
        if self.args.planning_check:
            for label in BOTTLES:
                self.search_pick(label)
            self.result.update(planning_check_passed=True, expert_collection_skipped=True)
            return
        if self.args.pickup_check:
            self.pickup(self.args.pickup_check)
            self.result.update(pickup_check_passed=True, expert_collection_skipped=True)
            return
        order = self.pickup_order()
        self.result['pickup_order'] = list(order)
        if getattr(self.args, 'transfer_mode', 'legacy') == 'direct':
            pending = list(order)
            self.result['executed_pickup_order'] = []
            while pending:
                self._allow_handover_search = False
                for label in tuple(pending):
                    try:
                        arm = self.pickup(label)
                    except NoDirectPickup:
                        continue
                    self.place(arm, label, allow_handover=False)
                    pending.remove(label)
                    self.result['executed_pickup_order'].append(label)
                    break
                else:
                    label = pending[0]
                    self.result.setdefault('necessary_handover_searches', []).append(dict(label=label, same_arm_routes_exhausted=list(pending)))
                    self._allow_handover_search = True
                    try:
                        arm = self.pickup(label)
                        self.place(arm, label)
                    finally:
                        self._allow_handover_search = False
                    pending.remove(label)
                    self.result['executed_pickup_order'].append(label)
        else:
            for label in order:
                arm = self.pickup(label)
                self.place(arm, label)
        checks = {}
        for tick in range(round(6.0 / self.physics_dt)):
            self.step()
            if tick % max(1, round(0.1 / self.physics_dt)):
                continue
            checks = self.evaluate()
            (self.args.output_dir / 'settling_report.json').write_text(json.dumps(checks, indent=2) + '\n')
            if checks['success']:
                break
        self.result.update(success=bool(checks['success']), success_contract=checks, handover_count=self.handover_count)
        if getattr(self.args, 'control_check', False):
            self.result['control_check_passed'] = bool(checks['success'])
        if not checks['success']:
            self.result['failure_reasons'].append('Measured two-bottle bin contract failed')

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.close_recording(getattr(getattr(self, 'curobo_backend', None), 'route_bounds', None))
        finally:
            if self.native_env is not None:
                self.native_env.close()
