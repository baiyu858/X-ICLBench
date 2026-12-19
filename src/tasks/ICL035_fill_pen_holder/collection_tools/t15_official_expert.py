"""Collect the spatial single-pen task in the official scene using cuRobo."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import copy
import fcntl
from itertools import product
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
from core.common.native_x5 import NativeJointView, NativeX5Arm, numpy_value
from core.common.native_curobo import NativeCuroboBackend
from core.common.curobo_planning import quaternion
from t15_motion_quality import bounded_robot, check_path, timed_path, audit_trajectory
from t15_interaction import audit_interactions, holder_parts, hollow_holder_loading

def upright_rotation(tool_rotation, pen_axis, pen_tip, robot_base, yaw_offset=0.0):
    """Keep the pen upright with the wrist on the robot's side of the pen."""
    align = Rotation.align_vectors(np.array([[0.0, 0.0, 1.0]]), np.asarray(pen_axis)[None, :])[0]
    aligned = align.as_matrix() @ tool_rotation
    toward = np.asarray(pen_tip)[:2] - np.asarray(robot_base)[:2]
    if np.linalg.norm(toward) < 1e-06:
        raise RuntimeError('Cannot choose upright wrist direction at the robot base')
    yaw = np.arctan2(toward[1], toward[0]) + yaw_offset - np.arctan2(aligned[1, 0], aligned[0, 0])
    return Rotation.from_euler('z', yaw).as_matrix() @ aligned

def insertion_heights(holder_spec):
    start = holder_spec['rim_z_m'] + 0.04
    finish = max(holder_spec['floor_z_m'] + 0.003, min(holder_spec['floor_z_m'] + 0.025, holder_spec['rim_z_m'] - 0.04))
    return np.linspace(start, finish, int(np.ceil((start - finish) / 0.025)) + 1)

class Backend(NativeCuroboBackend):

    def initialize_motion_scene(self):
        original = self.planner.robot_cfg
        limited = copy.deepcopy(original)
        config = limited['robot_cfg']['kinematics']
        self.route_bounds = bounded_robot(config['urdf_path'], self.env.args.output_dir / 'bounded_x5.urdf')
        config['urdf_path'] = str(self.env.args.output_dir / 'bounded_x5.urdf')
        try:
            self.planner.robot_cfg = limited
            super().initialize_motion_scene()
        finally:
            self.planner.robot_cfg = original
        self.env.result['route_joint_bounds_rad'] = self.route_bounds.tolist()

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        path = super().plan_pose(index, current, position, orientation, phase, carried)
        return check_path(path, self.env.arms[index].kine, self.route_bounds, phase)

    def plan_joints(self, index, current, goal, phase):
        path = super().plan_joints(index, current, goal, phase)
        return check_path(path, self.env.arms[index].kine, self.route_bounds, phase)

    def exclude_obstacle(self, name, carried, phase):
        return name in self.env.native_objects

    def scene(self, index, carried, phase=None):
        model = super().scene(index, carried, phase)
        (holder_p, holder_r) = self.env.pose('pen_holder')
        base = self.env.arms[index].kine.base
        for (label, bounds) in self.env.object_bounds.items():
            (p, r) = self.env.pose(label)
            (low, high) = (np.asarray(bounds[0]), np.asarray(bounds[1]))
            center = base[:3, :3].T @ (p + r @ ((low + high) / 2) - base[:3, 3])
            if label == carried or (label == self.env.active_target_name and phase in ('descend_grasp', 'close_gripper')):
                center = np.array([100.0, 100.0, 100.0])
            model.setdefault('cuboid', {})['pen_' + label] = {'dims': (high - low).tolist(), 'pose': center.tolist() + quaternion(base[:3, :3].T @ r)}
        for part in self.env.holder_collision_parts:
            yaw = Rotation.from_euler('z', part['yaw_rad']).as_matrix()
            points = part['points'] @ yaw
            (low, high) = (points.min(0), points.max(0))
            center = holder_p + holder_r @ yaw @ ((low + high) / 2)
            orientation = base[:3, :3].T @ holder_r @ yaw
            model.setdefault('cuboid', {})['holder_' + part['name']] = {'dims': (high - low).tolist(), 'pose': (base[:3, :3].T @ (center - base[:3, 3])).tolist() + quaternion(orientation)}
        return model

class Arm(NativeX5Arm):
    tcp = np.array([0.151, 0.0, -0.000244])

    def move(self, position, orientation, seconds=1.5, grip=0.044, phase='move'):
        self.mark(phase)
        position = np.asarray(position, float)
        current = self.robot.get_joint_positions()[self.arm].copy()
        carried = self.target if grip < 0.035 else None
        path = self.env.curobo_backend.plan_pose(self.index, current, position, orientation, phase, carried)
        for joints in timed_path(path, self.kine, self.env.physics_dt, max(1, int(seconds * self.env.args.motion_time_scale / self.env.physics_dt))):
            self.command(joints, grip)
            yield
        for _ in range(round(0.01 / self.env.physics_dt)):
            self.command(path[-1], grip)
            yield
        for _ in range(round(0.12 / self.env.physics_dt)):
            (actual_p, actual_r) = self.pose()
            pe = float(np.linalg.norm(actual_p - position))
            re = float(np.degrees(Rotation.from_matrix(orientation @ actual_r.T).magnitude()))
            if pe <= 0.006 and re <= 3.0:
                break
            self.command(path[-1], grip)
            yield
        (actual_p, actual_r) = self.pose()
        pe = float(np.linalg.norm(actual_p - position))
        re = float(np.degrees(Rotation.from_matrix(orientation @ actual_r.T).magnitude()))
        if pe > 0.015 or re > 10.0:
            self.env.result['tracking_failure'] = dict(phase=phase, arm=self.index, requested_position=position.tolist(), measured_position=actual_p.tolist(), position_error_m=pe, angle_error_deg=re, held_object_state=self.env.state(self.target) if self.target else None)
            print('[T15 TRACKING] ' + json.dumps(self.env.result['tracking_failure']), flush=True)
            raise RuntimeError(f'{phase}: cuRobo tracking error arm {self.index}: {pe:.4f}m/{re:.2f}deg')

    def park(self):
        self.mark('return_to_origin')
        current = self.robot.get_joint_positions()[self.arm].copy()
        path = self.env.curobo_backend.plan_joints(self.index, current, self.env.parking[self.index], 'return_to_origin')
        for joints in timed_path(path, self.kine, self.env.physics_dt, round(0.5 * self.env.args.motion_time_scale / self.env.physics_dt)):
            self.command(joints, 0.044)
            yield

class Episode:

    def __init__(self, args, app, result, layout, metadata):
        from omegaconf import OmegaConf
        from core.common.official_scene import create_official_scene
        from isaacsim.core.api import SimulationContext
        (self.args, self.repo, self.result) = (args, args.robodojo_root, result)
        self.metadata = metadata
        self.native_env = self.stream = self.recorder = self.video_index = None
        self.depth_writer = None
        self.previous_ee_pose = {}
        self._closed = False
        self.step_count = self.frame_count = 0
        self.active_target_name = None
        self.specs = metadata['geometry']['pens']
        self.holder_spec = metadata['geometry']['holder']
        self.holder_collision_parts = holder_parts(self.holder_spec)
        try:
            native_repo = str(Path(self.repo).resolve())
            if native_repo not in sys.path:
                sys.path.insert(0, native_repo)
            from core.common.asset_paths import asset_root
            import env.global_configs as native_paths
            assets = asset_root(self.repo)
            native_paths.ASSETS_PATH = str(assets)
            native_paths.OBJECTS_PATH = str(assets / 'Object' / 'RoboDojo')
            native_paths.ROBOTS_PATH = str(assets / 'Robots')
            with hollow_holder_loading(metadata.get('holder_collision_geometry', self.holder_spec)) as repairs:
                (self.native_env, cfg, visuals) = create_official_scene(self.repo, 'fill_pen_holder', args.render_gpu, args.seed, app, layout, enable_scene_query_support=True, capture_depth=True)
            self.scene_query_enabled = bool(cfg.sim.enable_scene_query_support)
            if not self.scene_query_enabled or not visuals.get('scene_query_support', False):
                raise RuntimeError('Scene-query support was not enabled in the official TaskEnv config')
            if not repairs:
                raise RuntimeError('Native loader did not install the open holder collision shell')
            from core.common.official_environment import CLEAN_TABLE_COLOR_RGB
            if tuple(visuals.get('color_rgb', [])) != tuple(CLEAN_TABLE_COLOR_RGB):
                raise RuntimeError('T15 fixed shared table color was not applied')
            self.manager = self.native_env.robot_manager
            self.manager.set_origin_endpose()
            self.manager.set_robot_init_state()
            self.native_env.reward_manager.init_state()
            self.stage = self.native_env.scene_manager.stage
            self.physics_dt = float(cfg.sim.dt)
            simulation = SimulationContext.instance()
            simulation.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
            simulation.get_physics_context().set_enable_scene_query_support(True)
            self.result['native_query_attribute'] = bool(simulation.get_physics_context().get_enable_scene_query_support())
            self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
            self.robots = [NativeJointView(key) for key in self.manager.robot_key]
            self.pending_controls = {}
            self.native_objects = {str(obj.instance_config['label']): obj for obj in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()}
            if set(self.native_objects) != set(metadata['target_labels']) | {'pen_holder'}:
                raise RuntimeError('Official fill_pen_holder scene is missing an object')
            self.object_bounds = {}
            for label in self.native_objects:
                if label == 'pen_holder':
                    continue
                if label in self.specs:
                    self.object_bounds[label] = (self.specs[label]['low_m'], self.specs[label]['high_m'])
                else:
                    source = _public_loads(Path(metadata['assets'][label]['metadata']).read_text())
                    vertices = np.asarray(source['geometry']['aligned_bbox']['vertices'])
                    self.object_bounds[label] = (vertices.min(0), vertices.max(0))
            self.parking = [r.get_joint_positions()[[r.dof_names.index(f'joint{i}') for i in range(1, 7)]].copy() for r in self.robots]
            self.arms = [Arm(self, i) for i in range(2)]
            self.stream = (args.output_dir / 'trajectory.jsonl').open('w')
            from core.common.lerobot_storage import DepthParquetWriter
            self.depth_writer = DepthParquetWriter(args.output_dir / 'depth.parquet')
            self.result.update(environment='official', task='put_pen_in_cup', target_count=len(self.specs), target_labels=metadata['target_labels'], task_scope=metadata['task_scope'], planner_backend='curobo', physics_dt_s=self.physics_dt, state_hz=1 / self.physics_dt, video_fps=30, camera_profile=visuals['camera_profile'], visual_overrides=visuals, scene_profile=visuals['scene_interface'], robot_configs=self.configs, holder_collision_override=repairs[-1], success_contract_version='t15_spatial_single_pen_cup_A_v1', environment_overrides=['shared_head_camera', 'shared_table_color', 'dynamic_open_holder_collision_shell'], original_four_pen_reward_used=False)
            if getattr(args, 'hard', False):
                from t15_hard import validate_camera_stand
                self.result['camera_stand_validation'] = validate_camera_stand(self.native_env)
                from core.common.task_hard import apply_scene
                visuals = apply_scene(self, 'ICL035_fill_pen_holder', visuals)
                self.result['visual_overrides'] = visuals
            self.result['interaction_audit'] = {}
            audit_interactions(self.stage, self.native_objects, self.result['interaction_audit'], expected_holder_parts=len(self.holder_collision_parts))
            (args.output_dir / 'official_scene.json').write_text(json.dumps({'config': OmegaConf.to_container(cfg, resolve=True), 'visuals': visuals}, indent=2) + '\n')
            self.sample()
        except BaseException:
            self.close()
            raise

    def pose(self, label):
        (p, q) = self.native_objects[label].get_world_pose()
        return (numpy_value(p).reshape(3), Rotation.from_quat(np.roll(numpy_value(q).reshape(4), -1)).as_matrix())

    def state(self, label):
        obj = self.native_objects[label]
        (p, r) = self.pose(label)
        value = {'position_m': p.tolist(), 'quaternion_wxyz': quaternion(r), 'linear_velocity_m_s': numpy_value(obj.get_linear_velocity()).reshape(3).tolist(), 'angular_velocity_rad_s': numpy_value(obj.get_angular_velocity()).reshape(3).tolist()}
        if label in self.specs:
            spec = self.specs[label]
            value.update(tip_m=(p + r @ spec['tip_local_m']).tolist(), axis=(r @ spec['axis_local']).tolist())
        return value

    def sample(self):
        robots = []
        for arm in self.arms:
            (p, r) = arm.pose()
            pose = np.r_[p, quaternion(r)]
            previous = self.previous_ee_pose.get(arm.index)
            delta = np.zeros(6) if previous is None else np.r_[p - previous[:3], (Rotation.from_quat(np.roll(pose[3:], -1)) * Rotation.from_quat(np.roll(previous[3:], -1)).inv()).as_rotvec()]
            self.previous_ee_pose[arm.index] = pose.copy()
            robots.append({'arm': 'left' if arm.index == 0 else 'right', 'joint_names': arm.names, 'positions': arm.robot.get_joint_positions().tolist(), 'velocities': arm.robot.get_joint_velocities().tolist(), 'joint_position_command': arm.commanded.tolist(), 'ee_pose_world_xyz_wxyz': pose.tolist(), 'ee_delta_world_xyz_rotvec': delta.tolist(), 'phase': arm.phase, 'held_object': arm.target})
        self.stream.write(json.dumps({'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'robots': robots, 'objects': {label: self.state(label) for label in self.native_objects}}) + '\n')

    def step(self):
        from env.robot_manager.control_manager import MetaControl
        if self.args.max_video_seconds and self.frame_count >= int(self.args.max_video_seconds * 30):
            raise RuntimeError('Video duration budget exhausted before physical completion')
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        self.sample()
        if getattr(self, 'hard_guard', None) is not None:
            self.hard_guard.check()
        if self.recorder is not None and self.step_count * self.physics_dt + 1e-09 >= self.next_capture:
            if getattr(self, 'hard_guard', None) is not None:
                self.hard_guard.check(check_view=True)
            self.recorder.capture(force=True)
            self.frame_count = self.recorder.frame_count
            self.next_capture += 1 / 30

    def record_depth(self, camera_name, depth):
        return self.depth_writer.record(camera_name, depth)

    def record_frame(self, index, depth_metadata=None):
        self.video_index.write(json.dumps({'frame': index, 'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'depth': depth_metadata or {}}) + '\n')

    def setup_video(self):
        from core.common.tiled_video_capture import RGBVideoRecorder
        self.video_index = (self.args.output_dir / 'video_frames.jsonl').open('w')
        self.recorder = RGBVideoRecorder(self.native_env, self.args.output_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True, episode_writer=self)
        self.recorder.warmup(render_frames=10)
        self.result['camera_videos'] = self.recorder.camera_videos
        self.next_capture = self.step_count * self.physics_dt
        if getattr(self, 'hard_guard', None) is not None:
            self.hard_guard.check(check_view=True)
        self.recorder.capture(force=True)
        self.frame_count = self.recorder.frame_count
        self.next_capture += 1 / 30

    def execute(self, generator):
        for _ in generator:
            self.step()

    def cavity_query(self):
        from omni.physx import get_physx_scene_query_interface
        enabled = self.scene_query_enabled
        self.result['scene_query_runtime'] = {'enable_scene_query_support': enabled, 'source': 'official TaskEnv config returned by create_official_scene', 'native_scene_factory_validation': 'passed'}
        if not enabled:
            raise RuntimeError('Isaac simulation scene queries are disabled; task config was not applied')
        query = get_physx_scene_query_interface()
        (p, r) = self.pose('pen_holder')
        spec = self.holder_spec
        center = np.r_[spec['center_xy_m'], spec['rim_z_m'] + 0.02]
        distance = spec['rim_z_m'] + 0.02 - spec['floor_z_m']
        hit = query.raycast_closest(tuple(p + r @ center), tuple(-r[:, 2]), distance + 0.02)
        body = str(hit.get('rigidBody', ''))
        passed = bool(hit.get('hit') and body.startswith(self.native_objects['pen_holder'].prim_path) and (abs(float(hit.get('distance', -1)) - distance) < 0.004))
        if not passed:
            from pxr import UsdGeom, Usd
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
            bounds = {}
            for path in self.result['interaction_audit']['pen_holder']['colliders'][:3]:
                box = cache.ComputeWorldBound(self.stage.GetPrimAtPath(path)).ComputeAlignedRange()
                bounds[path] = {'min': list(box.GetMin()), 'max': list(box.GetMax())}
            self.result['query_diagnostics'] = {'cup_position': p.tolist(), 'collider_bounds': bounds, 'table_ray': str(query.raycast_closest((0.0, -0.1, 1.3), (0.0, 0.0, -1.0), 2.0)), 'floor_ray_raw': str(hit)}
            print('[T15 QUERY] ' + json.dumps(self.result['query_diagnostics']), flush=True)
        report = {'passed': passed, 'expected_floor_distance_m': distance, 'measured_distance_m': float(hit.get('distance', -1)), 'hit_body': body}
        walls = []
        ring = np.asarray(spec['inner_ring_xy_m'])
        origin = np.r_[spec['center_xy_m'], (spec['floor_z_m'] + spec['rim_z_m']) / 2]
        for i in range(len(ring)):
            end = (ring[i] + ring[(i + 1) % len(ring)]) / 2
            delta = np.r_[end - origin[:2], 0.0]
            expected = float(np.linalg.norm(delta))
            hit_wall = query.raycast_closest(tuple(p + r @ origin), tuple(r @ (delta / expected)), expected + 0.01)
            measured = float(hit_wall.get('distance', -1))
            walls.append({'wall': i, 'distance_m': measured, 'expected_m': expected, 'passed': bool(hit_wall.get('hit') and str(hit_wall.get('rigidBody', '')).startswith(self.native_objects['pen_holder'].prim_path) and (abs(measured - expected) < 0.004))})
        report['walls'] = walls
        passed = passed and all((wall['passed'] for wall in walls))
        report['passed'] = passed
        self.result['cooked_cavity_query'] = report
        if not passed:
            raise RuntimeError(f'PhysX cavity query failed; inspect query_diagnostics before interpreting holder geometry: {report}')

    def pickup(self, label, slot):
        self.active_target_name = label
        state = self.state(label)
        spec = self.specs[label]
        (tip, axis) = (np.asarray(state['tip_m']), np.asarray(state['axis']))
        along = axis.copy()
        along[2] = 0.0
        if np.linalg.norm(along) < 0.5:
            raise RuntimeError(f'{label}: initial pen is not lying on the official table')
        along /= np.linalg.norm(along)
        contact = tip + 0.8 * spec['length_m'] * axis
        candidates = []
        preferred = None
        if self.args.reference_episode:
            original = _public_loads((self.args.reference_episode / 'result.json').read_text())
            preferred = next((c for c in original.get('pickup_search', {}).get(label, []) if c.get('passed')), None)
        arms = sorted(self.arms, key=lambda a: (0 if preferred and a.index == preferred['arm'] else 1, np.linalg.norm(contact - np.asarray(self.configs[a.index]['default_root_pos']))))
        for arm in arms:
            choices = list(product((0.8, 0.65, 0.5), (1.0, -1.0), (20.0, -20.0, 35.0, -35.0)))
            if preferred and arm.index == preferred['arm']:
                choices.sort(key=lambda c: 0 if c == (preferred['grasp_fraction'], preferred['sign'], preferred['upright_yaw_degrees']) else 1)
            for (grasp_fraction, sign, yaw_degrees) in choices:
                contact = tip + grasp_fraction * spec['length_m'] * axis
                down = np.array([0.0, 0.0, -1.0])
                z = sign * along
                rotation = np.column_stack([down, np.cross(z, down), z])
                grasp = contact - rotation @ arm.tcp
                pre = grasp + [0.0, 0.0, 0.12]
                current = arm.robot.get_joint_positions()[arm.arm].copy()
                (_, neutral) = arm.pose()
                try:
                    for (pos, rot, phase, carried) in ((pre, neutral, 'enter_above_pen', None), (pre, rotation, 'rotate_above_pen', None), (grasp, rotation, 'descend_grasp', None), (grasp + [0.0, 0.0, 0.015], rotation, 'trial_lift', label), (grasp + [0.0, 0.0, 0.04], rotation, 'lift', label)):
                        current = self.curobo_backend.plan_pose(arm.index, current, pos, rot, phase, carried)[-1]
                    relative_tip = rotation.T @ (tip - grasp)
                    (holder_p, holder_r) = self.pose('pen_holder')
                    center = np.asarray(self.holder_spec['center_xy_m']) + ([0.0, 0.0] if len(self.specs) == 1 else [-0.012 if slot == 0 else 0.012, 0.0])
                    above = holder_p + holder_r @ np.r_[center, self.holder_spec['rim_z_m'] + 0.04]
                    lifted_tip = tip + [0.0, 0.0, 0.04]
                    desired_r = upright_rotation(rotation, axis, lifted_tip, self.configs[arm.index]['default_root_pos'], np.radians(yaw_degrees))
                    upright = desired_r
                    current = self.curobo_backend.plan_pose(arm.index, current, lifted_tip - upright @ relative_tip, upright, 'preflight_upright', label)[-1]
                    count = max(1, int(np.ceil(np.linalg.norm(above - lifted_tip) / 0.04)))
                    for fraction in np.linspace(1 / count, 1.0, count):
                        desired_tip = lifted_tip + (above - lifted_tip) * fraction
                        current = self.curobo_backend.plan_pose(arm.index, current, desired_tip - upright @ relative_tip, upright, 'preflight_above_holder', label)[-1]
                    for height in insertion_heights(self.holder_spec):
                        desired_tip = holder_p + holder_r @ np.r_[center, height]
                        insertion_ee = desired_tip - upright @ relative_tip
                        current = self.curobo_backend.plan_pose(arm.index, current, insertion_ee, upright, 'preflight_insert', label)[-1]
                    current = self.curobo_backend.plan_pose(arm.index, current, insertion_ee + [0.0, 0.0, 0.08], upright, 'preflight_retreat', None)[-1]
                    self.curobo_backend.plan_joints(arm.index, current, self.parking[arm.index], 'preflight_return_to_origin')
                    candidates.append({'arm': arm.index, 'sign': sign, 'grasp_fraction': grasp_fraction, 'upright_yaw_degrees': yaw_degrees, 'passed': True})
                    self.result.setdefault('pickup_search', {})[label] = candidates
                    arm.target = label
                    arm.grasp_fraction = grasp_fraction
                    arm.upright_yaw_offset = np.radians(yaw_degrees)
                    return (arm, pre, grasp, rotation)
                except RuntimeError as exc:
                    candidates.append({'arm': arm.index, 'sign': sign, 'grasp_fraction': grasp_fraction, 'upright_yaw_degrees': yaw_degrees, 'passed': False, 'failure': str(exc)})
        self.result.setdefault('pickup_search', {})[label] = candidates
        raise RuntimeError(f'{label}: no cuRobo pickup-to-holder candidate for either arm')

    def move_pen_tip(self, arm, label, tip, desired_r, grip, phase, seconds=0.5):
        (ee_p, ee_r) = arm.pose()
        actual = self.state(label)
        relative = ee_r.T @ (np.asarray(actual['tip_m']) - ee_p)
        contact = np.asarray(actual['tip_m']) + arm.grasp_fraction * self.specs[label]['length_m'] * np.asarray(actual['axis'])
        material = ee_r.T @ (contact - ee_p)
        drift = float(np.linalg.norm(material - self.grasp_material))
        if drift > 0.02:
            raise RuntimeError(f'{label}: grasp material point slipped {drift:.4f} m during {phase}')
        self.execute(arm.move(np.asarray(tip) - desired_r @ relative, desired_r, seconds, grip, phase))

    def put_pen(self, label, slot):
        (arm, pre, grasp, tool_r) = self.pickup(label, slot)
        grip = self.specs[label]['closed_grip_m']
        (_, neutral) = arm.pose()
        self.execute(arm.move(pre, neutral, 0.5, 0.044, 'enter_above_pen'))
        self.execute(arm.move(pre, tool_r, 0.4, 0.044, 'rotate_above_pen'))
        self.execute(arm.move(grasp, tool_r, 0.5, 0.044, 'descend_grasp'))
        arm.mark('close_gripper')
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for tick in range(round(0.15 / self.physics_dt)):
            arm.command(q, 0.044 + (grip - 0.044) * min(1.0, (tick + 1) * self.physics_dt / 0.12))
            self.step()
        initial_tip = np.asarray(self.state(label)['tip_m'])
        (ee_p, ee_r) = arm.pose()
        self.execute(arm.move(ee_p + [0.0, 0.0, 0.015], ee_r, 0.35, grip, 'trial_lift'))
        lift = float(self.state(label)['tip_m'][2] - initial_tip[2])
        self.result.setdefault('grasp_trials', {})[label] = {'arm': arm.index, 'lift_m': lift, 'passed': lift >= 0.01}
        if lift < 0.01:
            raise RuntimeError(f'{label}: pen failed the 15 mm physical trial lift')
        (ee_p, ee_r) = arm.pose()
        actual = self.state(label)
        contact = np.asarray(actual['tip_m']) + arm.grasp_fraction * self.specs[label]['length_m'] * np.asarray(actual['axis'])
        self.grasp_material = ee_r.T @ (contact - ee_p)
        self.execute(arm.move(ee_p + [0.0, 0.0, 0.025], ee_r, 0.5, grip, 'lift'))
        actual = self.state(label)
        (ee_p, start_r) = arm.pose()
        tip = np.asarray(actual['tip_m'])
        axis = np.asarray(actual['axis'])
        upright_r = upright_rotation(start_r, axis, tip, self.configs[arm.index]['default_root_pos'], arm.upright_yaw_offset)
        desired_r = upright_r
        self.move_pen_tip(arm, label, tip, desired_r, grip, 'rotate_pen_upright', 0.5)
        (holder_p, holder_r) = self.pose('pen_holder')
        center = np.asarray(self.holder_spec['center_xy_m']) + np.array([0.0, 0.0] if len(self.specs) == 1 else [-0.012 if slot == 0 else 0.012, 0.0])
        above = holder_p + holder_r @ np.r_[center, self.holder_spec['rim_z_m'] + 0.04]
        self.move_pen_tip(arm, label, above, desired_r, grip, 'transfer_above_holder', 0.8)
        errors = []
        for _ in range(3):
            actual = self.state(label)
            error = float(np.degrees(np.arccos(np.clip(actual['axis'][2], -1.0, 1.0))))
            errors.append(error)
            if error <= 3.0:
                break
            (_, current_r) = arm.pose()
            desired_r = upright_rotation(current_r, actual['axis'], actual['tip_m'], self.configs[arm.index]['default_root_pos'], arm.upright_yaw_offset)
            self.move_pen_tip(arm, label, actual['tip_m'], desired_r, grip, 'align_before_insertion', 0.35)
        self.result.setdefault('insertion_axis_errors_deg', {})[label] = errors
        if float(self.state(label)['axis'][2]) < np.cos(np.radians(3.0)):
            raise RuntimeError(f'{label}: pen did not align upright before insertion')
        for height in insertion_heights(self.holder_spec):
            (holder_p, holder_r) = self.pose('pen_holder')
            target = holder_p + holder_r @ np.r_[center, height]
            self.move_pen_tip(arm, label, target, desired_r, grip, 'insert_pen', 0.35)
        arm.mark('release_pen')
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for tick in range(round(0.15 / self.physics_dt)):
            arm.command(q, grip + (0.044 - grip) * min(1.0, (tick + 1) * self.physics_dt / 0.12))
            self.step()
        arm.target = None
        self.active_target_name = None
        (ee_p, ee_r) = arm.pose()
        self.execute(arm.move(ee_p + [0.0, 0.0, 0.08], ee_r, 0.45, 0.044, 'retreat_above_holder'))
        self.execute(arm.park())

    def final_checks(self, window, probe=False):
        from t15_official_success import evaluate
        checks = evaluate(window, self.specs, self.holder_spec, self.physics_dt, expected_count=len(self.specs))
        native = {label: {'tip_down': all((row[label]['axis'][2] > 0.707 for row in window))} for label in self.metadata['target_labels']}
        checks['physical_per_pen_checks'] = native
        checks['grippers_open'] = all((min(a.robot.get_joint_positions()[a.grip]) > 0.035 for a in self.arms))
        checks['robots_at_origin'] = all((np.max(np.abs(a.robot.get_joint_positions()[a.arm] - self.parking[a.index])) < 0.05 for a in self.arms))
        checks['success'] = checks['success'] and all((all(row.values()) for row in native.values())) and checks['grippers_open'] and checks['robots_at_origin']
        if not probe and (not all((self.result.get('grasp_trials', {}).get(label, {}).get('passed') for label in self.specs))):
            checks['success'] = False
        return checks

    def run(self):
        self.setup_video()
        for _ in range(round(0.1 / self.physics_dt)):
            self.step()
        if getattr(self.args, 'hard_smoke_seconds', 0):
            for _ in range(round(self.args.hard_smoke_seconds / self.physics_dt)):
                self.step()
            self.result.update(hard_smoke_passed=True, expert_collection_skipped=True, success=False)
            return
        if self.args.planning_check:
            self.curobo_backend = Backend(self)
            for (slot, label) in enumerate(self.metadata['target_labels']):
                self.pickup(label, slot)
            self.result.update(planning_check_passed=True, expert_collection_skipped=True)
            return
        self.cavity_query()
        if self.args.audit_only:
            self.result.update(audit_passed=True, expert_collection_skipped=True)
            return
        if self.args.physics_probe:
            for (slot, label) in enumerate(self.metadata['target_labels']):
                spec = self.specs[label]
                (holder_p, holder_r) = self.pose('pen_holder')
                r = holder_r @ Rotation.align_vectors(np.array([[0.0, 0.0, 1.0]]), np.array([spec['axis_local']]))[0].as_matrix()
                center = np.asarray(self.holder_spec['center_xy_m']) + ([0.0, 0.0] if len(self.specs) == 1 else [-0.012 if slot == 0 else 0.012, 0.0])
                tip = holder_p + holder_r @ np.r_[center, self.holder_spec['rim_z_m'] + 0.025]
                self.native_objects[label].set_world_pose(position=tip - r @ spec['tip_local_m'], orientation=quaternion(r))
                self.native_objects[label].set_linear_velocity(np.zeros(3))
                self.native_objects[label].set_angular_velocity(np.zeros(3))
                self.result['object_pose_commands_after_reset'] += 1
        else:
            self.curobo_backend = Backend(self)
            for (slot, label) in enumerate(self.metadata['target_labels']):
                self.put_pen(label, slot)
        window = []
        for tick in range(round(0.5 / self.physics_dt)):
            self.step()
            window.append({label: self.state(label) for label in self.native_objects})
        checks = self.final_checks(window, probe=self.args.physics_probe)
        if self.args.physics_probe:
            self.result.update(physics_probe={'passed': checks['success'], 'checks': checks}, expert_collection_skipped=True)
            if not checks['success']:
                raise RuntimeError('Physical pen-in-cup drop probe failed')
        else:
            self.result.update(success=checks['success'], success_contract=checks)
            if not checks['success']:
                self.result['failure_reasons'].append('Released target pens must pass insertion and physical stability checks')

    def close(self):
        if self._closed:
            return
        self._closed = True
        errors = []
        for name in ('stream', 'video_index', 'recorder', 'depth_writer'):
            item = getattr(self, name, None)
            if item is not None:
                try:
                    item.close()
                except Exception as exc:
                    errors.append(f'{name}: {exc}')
        if self.stream is not None:
            try:
                from core.common.five_camera_dataset import export_trajectories
                from t15_dataset import validate_dataset
                self.result['trajectory_export'] = export_trajectories(self.args.output_dir)
                files = self.result.setdefault('dataset_files', [])
                files.extend(name for name in ('trajectory.jsonl', *self.result['trajectory_export'], 'depth.parquet') if name not in files)
                if hasattr(self, 'curobo_backend'):
                    self.result['trajectory_quality'] = audit_trajectory(self.args.output_dir, self.physics_dt, self.curobo_backend.route_bounds)
                if self.frame_count:
                    self.result['dataset_validation'] = validate_dataset(self.args.output_dir, self.result, self.frame_count, self.step_count)
            except Exception as exc:
                errors.append(f'dataset: {exc}')
        if self.native_env is not None:
            try:
                if getattr(self.args, 'hard', False):
                    from core.common.hard_scene import detach_hard_scene_layer
                    detach_hard_scene_layer(self.native_env)
                    self.result['native_environment_teardown'] = 'delegated_to_kit_shutdown'
                else:
                    self.native_env.close()
            except Exception as exc:
                message = str(exc)
                if getattr(self.args, 'hard', False) and 'Failed to get rigid body disable gravities from backend' in message:
                    self.result['native_environment_close_warning'] = message
                else:
                    errors.append(f'native_env: {exc}')
        if errors:
            raise RuntimeError('; '.join(errors))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, required=True)
    default_repo = _PublicPath(_public_path('${ROBODOJO_ROOT}'))
    parser.add_argument('--robodojo-root', type=Path, default=default_repo)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--reference-episode', type=Path, help='Require exactly the original runtime layout before simulation')
    parser.add_argument('--motion-time-scale', type=float, default=1.0)
    parser.add_argument('--max-video-seconds', type=float, default=0.0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--audit-only', action='store_true')
    modes.add_argument('--planning-check', action='store_true', help='cuRobo candidate diagnostics only; never a success demonstration')
    modes.add_argument('--physics-probe', action='store_true')
    modes.add_argument('--prepare-only', action='store_true')
    from core.common.task_hard import add_arguments, validate_arguments
    add_arguments(parser)
    args = parser.parse_args()
    if not np.isfinite(args.motion_time_scale) or not 0.5 <= args.motion_time_scale <= 2.0:
        parser.error('--motion-time-scale must be in [0.5, 2]')
    if not np.isfinite(args.max_video_seconds) or args.max_video_seconds < 0:
        parser.error('--max-video-seconds must be finite and nonnegative')
    validate_arguments(parser, args, 'ICL035_fill_pen_holder')
    args.seed = 151500 if args.seed is None else args.seed
    if args.render_gpu < 0 or not 0 <= args.seed < 2 ** 32:
        parser.error('Invalid GPU or unsigned 32-bit seed')
    args.output_dir = (args.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL035_fill_pen_holder/expert')) / ('episode_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    args.output_dir.mkdir(parents=True)
    result = {'success': False, 'seed': args.seed, 'failure_reasons': [], 'events': [], 'planner_backend': 'curobo', 'environment': 'official', 'target_count': 1, 'object_pose_commands_after_reset': 0, 'grasp_attachment_constraints': 0}
    app = episode = worker_lock = None
    try:
        if args.hard:
            from t15_hard import prepare_hard_episode
            (layout, metadata) = prepare_hard_episode(args.output_dir, args.seed)
        else:
            from t15_spatial_scene import prepare_spatial_episode
            (layout, metadata) = prepare_spatial_episode(args.seed, args.output_dir)
        result['scene_metadata'] = metadata
        if args.reference_episode:
            original_layout = _public_loads((args.reference_episode / 'runtime_layout.json').read_text())
            if layout != original_layout:
                raise RuntimeError('Reference episode initial layout differs; refusing layout substitution')
            result['source_episode'] = str(args.reference_episode.resolve())
            result['reference_layout_identical'] = True
        result['motion_time_scale'] = args.motion_time_scale
        result['max_video_seconds'] = args.max_video_seconds
        if args.prepare_only:
            if args.hard:
                from t15_hard import prepare_scene_plan
                result['hard_scene_preflight'] = prepare_scene_plan(layout, metadata, args.seed, args.hard_episode_index, args.hard_batch_seed, args.output_dir)
            result.update(preparation_passed=True, expert_collection_skipped=True)
        else:
            worker_slot = os.environ.get('ROBODOJO_T15_WORKER_SLOT', str(args.render_gpu))
            worker_lock = (_PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL035_fill_pen_holder')) / f'.t15_worker_{worker_slot}.lock').open('a')
            try:
                fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Another T15 simulation worker is already running') from exc
            from core.common.official_launch import launch_official_app
            from core.common.gpu_identity import resolve_gpu_selection
            selection = resolve_gpu_selection(args.render_gpu, graphics_order='kit_pci')
            result['gpu_selection'] = selection
            os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
            os.environ['CUDA_VISIBLE_DEVICES'] = selection['cuda_visible_devices']
            import torch
            torch.cuda.set_device(0)
            if torch.cuda.device_count() != 1:
                raise RuntimeError('Expected one isolated CUDA GPU')
            torch.zeros(1, device='cuda:0')
            torch.cuda.synchronize()
            app = launch_official_app(args.robodojo_root, args.render_gpu, gpu_selection=selection, isolate_cuda=True)
            args.render_gpu = selection['cuda_gpu']
            episode = Episode(args, app, result, layout, metadata)
            episode.run()
    except Exception as exc:
        result['success'] = False
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if episode is not None:
            result.update(steps_completed=episode.step_count, video_frames=episode.frame_count)
            try:
                episode.close()
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append('Cleanup failed: ' + str(exc))
            if result['success'] or result.get('physics_probe', {}).get('passed') or result.get('audit_passed') or result.get('planning_check_passed') or result.get('hard_smoke_passed'):
                validation = result.get('dataset_validation', {})
                if validation.get('passed'):
                    result['camera_validation'] = validation['video_frames']
                else:
                    result['success'] = False
                    result['failure_reasons'].append('Five-camera dataset validation did not pass')
        if args.hard and (result.get('success') or result.get('hard_smoke_passed')):
            try:
                from core.common.task_hard import validate_episode as validate_hard
                validate_hard(args.output_dir, result, 'ICL035_fill_pen_holder', args.hard_episode_index, args.hard_batch_seed)
            except Exception as exc:
                result['success'] = False
                result['hard_smoke_passed'] = False
                result['failure_reasons'].append(f'Hard validation: {exc}')
        if args.max_video_seconds and episode is not None:
            seconds = result.get('video_frames', 0) / 30
            simulation_seconds = result.get('steps_completed', 0) * episode.physics_dt
            passed_duration = seconds <= args.max_video_seconds and simulation_seconds <= args.max_video_seconds
            result['duration_validation'] = dict(passed=passed_duration, video_seconds=seconds, simulation_seconds=simulation_seconds, maximum_seconds=args.max_video_seconds)
            if not passed_duration:
                result['success'] = False
                result['failure_reasons'].append('Episode exceeds requested video duration limit')
        result['dataset_schema_version'] = 't15_spatial_five_camera_three_trajectory_depth_parquet_v1'
        result['expert_data_eligible'] = bool(result['success'] and result.get('trajectory_quality', {}).get('passed') and result.get('dataset_validation', {}).get('passed'))
        (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        passed = result['success'] or result.get('preparation_passed') or result.get('audit_passed') or result.get('physics_probe', {}).get('passed') or result.get('planning_check_passed') or result.get('hard_smoke_passed')
        exit_code = 0 if passed and (not result['failure_reasons']) else 1
        print('[T15 RESULT] ' + json.dumps({'success': result['success'], 'failure_reasons': result['failure_reasons'], 'output': str(args.output_dir)}), flush=True)
        from t15_process import publish_completion
        publish_completion(args.output_dir, exit_code)
        if app is not None:
            try:
                app.close(wait_for_replicator=False)
            except SystemExit:
                pass
        if worker_lock is not None:
            worker_lock.close()
    return exit_code
if __name__ == '__main__':
    raise SystemExit(main())
