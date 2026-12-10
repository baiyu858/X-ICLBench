"""ICL038 cuRobo routes executed through native X5 motor controls.

This module provides empty-hand Cartesian/joint motions. It does not attach
the eraser or replace the missing retrieval/grasp/contact expert policy.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.native_curobo import NativeCuroboBackend
from core.common.native_x5 import NativeJointView, NativeX5Arm
from core.common.motion_quality import bounded_robot, check_path, timed_path
from tasks.ICL038_retrieve_use_return_tool.collection_tools.motion_profile import PROFILE

def limit_working_face_descent(sequence, kine, relative, size, dt, speed=0.0005):
    """Stretch time only; retain every cuRobo and motor-resampling waypoint.

    Bound downward motion of all four working-face envelope corners, not
    only the flange speed. Rotation of the held offset also moves the face.
    """
    from itertools import product
    corners = np.array([[x, y, -0.002] for (x, y) in product((-size[0] / 2, size[0] / 2), (-size[1] / 2, size[1] / 2))])
    sequence = np.asarray(sequence, float)
    for _ in range(4):
        poses = np.array([kine.fk(q) for q in sequence])
        roots = poses[:, :3, 3] + poses[:, :3, :3] @ relative[0]
        rotations = poses[:, :3, :3] @ relative[1]
        z = roots[:, None, 2] + np.einsum('nij,kj->nki', rotations, corners)[:, :, 2]
        descent = np.maximum(z[:-1] - z[1:], 0.0).max(axis=1)
        intervals = np.maximum(1, np.ceil(descent / (speed * dt)).astype(int))
        if intervals.max(initial=1) == 1:
            return sequence
        knots = np.r_[0, np.cumsum(intervals)]
        sequence = np.column_stack([np.interp(np.arange(knots[-1] + 1), knots, sequence[:, j]) for j in range(6)])
    raise RuntimeError('Working-face descent speed could not be bounded')

class TaskBackend(NativeCuroboBackend):

    def initialize_motion_scene(self):
        original = self.planner.robot_cfg
        limited = copy.deepcopy(original)
        config = limited['robot_cfg']['kinematics']
        self.route_bounds = bounded_robot(config['urdf_path'], self.env.args.output_dir / 'bounded_x5.urdf', joint_speed=self.env.joint_speed)
        config['urdf_path'] = str(self.env.args.output_dir / 'bounded_x5.urdf')
        import xml.etree.ElementTree as ET
        tree = ET.parse(config['urdf_path'])
        limit = tree.getroot().find("joint[@name='joint3']/limit")
        lower = max(float(limit.get('lower')), -0.0001)
        limit.set('lower', str(lower))
        tree.write(config['urdf_path'], encoding='utf-8', xml_declaration=True)
        self.route_bounds[2, 0] = lower
        self.env.result['task_elbow_branch_policy'] = dict(joint='joint3', lower_rad=lower, reason='avoid the observed negative-elbow native contact/release spike', native_asset_limits_modified=False)
        spheres = config['collision_spheres']['base_link']
        self.mount_half_width = max((abs(sphere['center'][axis]) + sphere['radius'] for sphere in spheres for axis in (0, 1))) + 0.02
        try:
            self.planner.robot_cfg = limited
            super().initialize_motion_scene()
        finally:
            self.planner.robot_cfg = original

    def scene(self, index, carried, phase=None):
        model = super().scene(index, carried, phase)
        table = model['cuboid'].pop('table')
        if not np.allclose(table['pose'][:2], 0.0) or not np.allclose(table['pose'][3:], [1.0, 0.0, 0.0, 0.0]):
            raise RuntimeError('Mount exemption requires the native centered, axis-aligned table')
        (x, y, z) = table['dims']
        h = self.mount_half_width
        if h >= min(x, y) / 2:
            raise RuntimeError('Invalid fixed-base mounting footprint')
        for (name, dims, center) in (('left', [x / 2 - h, y, z], [-(x / 2 + h) / 2, 0.0]), ('right', [x / 2 - h, y, z], [(x / 2 + h) / 2, 0.0]), ('front', [2 * h, y / 2 - h, z], [0.0, -(y / 2 + h) / 2]), ('back', [2 * h, y / 2 - h, z], [0.0, (y / 2 + h) / 2])):
            model['cuboid']['table_' + name] = dict(dims=dims, pose=center + [table['pose'][2], 1.0, 0.0, 0.0, 0.0])
        self.env.result['fixed_mount_contact_policy'] = dict(table_top_world_m=0.765, planning_cutout_half_width_m=h, exempt_link='base_link', robot_collision_spheres_modified=False, moving_links_full_table_check='all resampled motor waypoints, before execution', physics_table_modified=False)
        return model

    def check_full_table(self, index, sequence):
        """Fail closed if any moving sphere enters the uncut physical tabletop."""
        import torch
        from curobo.types import JointState
        kine = self.planner.motion_planner.kinematics
        config = kine.config.kinematics_config
        base_indices = config.get_sphere_index_from_link_name('base_link').cpu().numpy()
        moving = np.ones(kine.total_spheres, dtype=bool)
        moving[base_indices] = False
        base = self.env.arms[index].kine.base
        if not np.allclose(base[:3, 2], [0.0, 0.0, 1.0], atol=1e-06):
            raise RuntimeError('Full table check requires an upright robot mount')
        table = self.table['cuboid']['table']
        top = table['pose'][2] + table['dims'][2] / 2
        minimum = float('inf')
        for start in range(0, len(sequence), 256):
            joints = torch.as_tensor(np.asarray(sequence[start:start + 256]), dtype=torch.float32, device=self.planner.device_cfg.device)
            state = kine.compute_kinematics(JointState.from_position(joints, joint_names=self.planner.cspace_joint_names))
            spheres = state.get_link_spheres().detach().cpu().numpy().reshape(len(joints), -1, 4)[:, moving]
            valid = spheres[..., 3] > 0
            clearance = spheres[..., 2] - spheres[..., 3] - top
            minimum = min(minimum, float(clearance[valid].min()))
        if minimum < -1e-05:
            raise RuntimeError(f'Moving robot sphere penetrates full tabletop: {minimum} m')
        return minimum

    def planning_bounds(self, name, low, high):
        if name == 'eraser':
            (position, quaternion) = self.env.pose()
            rotation = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()
            half = np.abs(rotation) @ (self.env.size / 2)
            center = position + rotation @ np.array([0.0, 0.0, self.env.size[2] / 2])
            return (center - half - 0.003, center + half + 0.003)
        return (low - 0.002, high + 0.002)

    def exclude_obstacle(self, name, carried, phase):
        if carried is not None:
            raise RuntimeError('ICL038 payload planning requires a verified grasp/attachment model')
        return name == 'eraser' and phase is not None and phase.startswith('eraser_grasp_candidate_')

class CuroboMotion:
    """Plan from measured joints and require measured motor convergence."""

    def __init__(self, episode, backend_type=TaskBackend):
        self.env = episode
        episode.native_env = episode.env
        episode.configs = episode.result['native_robot_configs']
        episode.robots = [NativeJointView(key) for key in episode.manager.robot_key]
        episode.pending_controls = {}
        episode.manager.set_origin_endpose()
        episode.manager.set_robot_init_state()
        episode.arms = [NativeX5Arm(episode, i) for i in range(len(episode.robots))]
        self.arms = episode.arms
        for arm in self.arms:
            arm.gripper_target = float(arm.robot.get_joint_positions()[arm.grip[0]])
        episode.native_objects = {'eraser': SimpleNamespace(prim_path=episode.layout['eraser_path'])}
        for link in ('base', 'link_0', 'link_1', 'link_2', 'link_3'):
            path = episode.layout['cabinet_path'] + '/' + link
            if episode.stage.GetPrimAtPath(path).IsValid():
                episode.native_objects['cabinet/' + link] = SimpleNamespace(prim_path=path)
        for name in ('Surface', 'Left', 'Right', 'Back', 'Front'):
            episode.native_objects['board/' + name] = SimpleNamespace(prim_path='/World/ICL038/Whiteboard/' + name)
        self.backend = backend_type(episode)
        self.origin = [self.joints(i) for i in range(len(self.arms))]
        self.trace = (episode.args.output_dir / 'robot_motion_trace.jsonl').open('w')
        self.executions = []
        episode.result.update(robot_motion_executed=False, planning_fallback_used=False, motion_collision_scope='self/table, task objects, native geometry and other arm AABB proxies; cavities conservatively filled')

    def joints(self, index):
        arm = self.arms[index]
        return arm.robot.get_joint_positions()[arm.arm].copy()

    def record(self):
        rows = []
        for (index, arm) in enumerate(self.arms):
            (position, rotation) = arm.pose()
            rows.append(dict(arm=index, joints_rad=self.joints(index).tolist(), commanded_joints_rad=np.asarray(arm.commanded)[arm.arm].tolist(), link6_position_m=position.tolist(), link6_quaternion_wxyz=np.roll(Rotation.from_matrix(rotation).as_quat(), 1).tolist()))
        self.trace.write(json.dumps(dict(step=self.env.steps, time_s=self.env.steps * self.env.dt, phase=self.env.phase, robots=rows)) + '\n')

    def _plan(self, method, *args):
        self.env.result['planner_calls'] += 1
        return method(*args)

    def move_pose(self, index, position, orientation, phase, carried=None):
        """World-frame link6 pose, not an uncalibrated gripper TCP pose."""
        path = self.plan_pose(index, position, orientation, phase, carried)
        self.execute_pose(index, position, orientation, phase, path)

    def plan_pose(self, index, position, orientation, phase, carried=None):
        """Plan and check without moving, for finite grasp candidate selection."""
        path = self._plan(self.backend.plan_pose, index, self.joints(index), np.asarray(position), np.asarray(orientation), phase, carried)
        predicted = self.arms[index].kine.fk(path[-1])
        fk_error = float(np.linalg.norm(predicted[:3, 3] - position))
        fk_angle = float(Rotation.from_matrix(orientation @ predicted[:3, :3].T).magnitude())
        if fk_error > 0.005 or fk_angle > np.deg2rad(3):
            raise RuntimeError(f'{phase}: cuRobo endpoint FK mismatch {fk_error} m/{fk_angle} rad')
        self.check_route(index, path, phase)
        return path

    def execute_pose(self, index, position, orientation, phase, path):
        """Execute a selected cuRobo solution and verify measured arrival."""
        self.follow(index, path, phase)
        (actual, rotation) = self.arms[index].pose()
        error = float(np.linalg.norm(actual - position))
        angle = float(np.rad2deg(Rotation.from_matrix(orientation @ rotation.T).magnitude()))
        self.executions[-1].update(position_error_m=error, angle_error_deg=angle)
        if error > 0.008 or angle > 3:
            raise RuntimeError(f'{phase}: measured EE tracking error {error} m/{angle} degrees')

    def move_joints(self, index, goal, phase):
        path = self._plan(self.backend.plan_joints, index, self.joints(index), np.asarray(goal), phase)
        self.follow(index, path, phase)

    def check_route(self, index, path, phase):
        arm = self.arms[index]
        check_path(path, arm.kine, self.backend.route_bounds, phase)
        joint_speed = getattr(self.env, 'joint_speed', 0.7)
        ee_speed = getattr(self.env, 'ee_speed', 0.15)
        if phase == 'board_contact_touch':
            joint_speed = min(joint_speed, PROFILE['touch_joint_speed_rad_s'])
            ee_speed = min(ee_speed, PROFILE['touch_link6_speed_m_s'])
        elif phase.startswith('wipe_'):
            joint_speed = min(joint_speed, PROFILE['wipe_joint_speed_rad_s'])
            ee_speed = min(ee_speed, PROFILE['wipe_link6_speed_m_s'])
        elif phase == 'drawer_close_clearance':
            joint_speed = min(joint_speed, PROFILE['joint_speed_rad_s'])
            ee_speed = min(ee_speed, PROFILE['link6_speed_m_s'])
        sequence = timed_path(path, arm.kine, self.env.dt, round(getattr(self.env, 'minimum_motion_seconds', 1.0) / self.env.dt), joint_speed=joint_speed, ee_speed=ee_speed)
        if phase.startswith('wipe_') and getattr(self.env, 'held', None) is not None:
            sequence = limit_working_face_descent(sequence, arm.kine, self.env.held, self.env.size, self.env.dt, speed=PROFILE['working_face_descent_speed_m_s'])
            self.env.result['wipe_contact_speed_policy'] = dict(commanded_working_face_down_speed_m_s=0.0005, envelope='four working-face bounding corners, including held offset and rotation', timing_only=True, curobo_waypoints_preserved=True)
        table_clearance = self.backend.check_full_table(index, sequence)
        if hasattr(self.env, 'validate_route'):
            self.env.validate_route(index, sequence, phase)
        return (sequence, table_clearance)

    def follow(self, index, path, phase):
        arm = self.arms[index]
        current = self.joints(index)
        if np.max(np.abs(path[0] - current)) > 0.03:
            raise RuntimeError(f'{phase}: trajectory start differs from measured state')
        self.env.phase = phase
        start_step = self.env.steps
        (sequence, table_clearance) = self.check_route(index, path, phase)
        print(f'[ICL038 CUROBO] execute {phase}: {len(path)} planned, {len(sequence)} motor steps', flush=True)
        executed_steps = 0
        contact_stop = False
        for joints in sequence:
            arm.command(joints, arm.gripper_target)
            self.env.tick(self.env.dt)
            executed_steps += 1
            if phase == 'board_contact_touch' and self.env.force() > 0.08:
                contact_stop = True
                break
        self.env.tick(getattr(self.env, 'motion_settle_seconds', 0.35))
        measured = self.joints(index)
        error = float(np.max(np.abs(measured - path[-1])))
        record = dict(arm=index, phase=phase, start_step=start_step, end_step=self.env.steps, planned_waypoints=len(path), motor_steps=executed_steps, contact_guard_stopped=contact_stop, measured_motion_rad=float(np.max(np.abs(measured - current))), moving_sphere_min_table_clearance_m=table_clearance, joint_tracking_error_rad=error)
        self.executions.append(record)
        self.env.result['motion_executions'] = self.executions
        if error > 0.03:
            raise RuntimeError(f'{phase}: measured joint tracking error {error} rad')

    def validate_motion(self):
        self.env.result['curobo_motion_check'] = dict(passed=False)
        for index in range(len(self.arms)):
            goal = self.joints(index)
            goal[0] += 0.08
            self.move_joints(index, goal, f'arm{index}_outbound')
            if self.executions[-1]['measured_motion_rad'] < 0.04:
                raise RuntimeError(f'arm {index}: commanded trajectory did not move the robot')
            self.move_joints(index, self.origin[index], f'arm{index}_return')
        index = 1
        arm = self.arms[index]
        initial = arm.kine.fk(self.joints(index))
        target = initial[:3, 3] + [0.0, 0.045, 0.045]
        self.move_pose(index, target, initial[:3, :3], 'board_approach_clearance')
        center = self.env.layout['board_center_xy']
        hover = np.array([center[0], center[1] - 0.16, self.env.layout['board_top_z'] + 0.22])
        self.move_pose(index, hover, initial[:3, :3], 'board_hover_empty_hand')
        self.move_joints(index, self.origin[index], 'board_approach_return')
        errors = [float(np.max(np.abs(self.joints(i) - self.origin[i]))) for i in range(len(self.arms))]
        self.env.result.update(robot_motion_executed=True, curobo_motion_check=dict(passed=True, executed_routes=len(self.executions), max_return_error_rad=max(errors), scope='both-arm joint excursions/returns and right-arm Cartesian clearance/board hover; empty hands'))

    def close(self):
        self.trace.close()
