"""ICL038 measured-contact drawer/tool expert and strict five-camera collector.

Only robot motor targets actuate task objects. A contact-gated native grasp
joint stabilizes a verified bilateral pinch; no external tool-force servo,
object teleport, or commanded drawer joint is used during the demonstration.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import signal
import sys
import traceback
import time
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]
_PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL038_retrieve_use_return_tool/runtime_tmp')).mkdir(parents=True, exist_ok=True)
os.environ.setdefault('TMPDIR', str(_PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL038_retrieve_use_return_tool/runtime_tmp'))))
import tempfile
tempfile.tempdir = os.environ['TMPDIR']
sys.path.insert(0, str(ROOT.parents[1]))
from tasks.ICL038_retrieve_use_return_tool.collection_tools.validate_scene import Diagnostic, REPO, save_json, array
from tasks.ICL038_retrieve_use_return_tool.collection_tools.curobo_motion import CuroboMotion
from tasks.ICL038_retrieve_use_return_tool.collection_tools.expert_support import ExpertBackend, robot_contact_reports
from tasks.ICL038_retrieve_use_return_tool.collection_tools.motion_profile import PROFILE
from tasks.ICL038_retrieve_use_return_tool.scene_assets import ICL038SceneAssets

class Episode(Diagnostic):
    backend_type = ExpertBackend

    def __init__(self, args, app, result):
        self.scene_assets = ICL038SceneAssets(args.output_dir)
        self.collecting = False
        self.held = None
        self.drawer_joint = None
        self.active_contacts = None
        self.contact_views = {}
        self.last_forces = {}
        self.previous = {}
        self.streams = {}
        self.erase_enabled = False
        self.tool_released = False
        self.released_tool_is_obstacle = False
        self.peak_wipe_force = 0.0
        self.maximum_drift = 0.0
        self.minimum_motion_seconds = PROFILE['minimum_motion_s']
        self.motion_settle_seconds = PROFILE['motion_settle_s']
        self.joint_speed = PROFILE['joint_speed_rad_s']
        self.ee_speed = PROFILE['link6_speed_m_s']
        super().__init__(args, app, result)
        self.set_drawer_setup_hold(True)
        self.repo = REPO
        from isaacsim.core.prims import RigidPrim
        self.body_views = {self.layout['eraser_path']: self.tool}
        for link in ('link_0', 'link_1', 'link_2', 'link_3'):
            path = self.layout['cabinet_path'] + '/' + link
            view = RigidPrim(prim_paths_expr=path, name='icl038_measured_' + link, reset_xform_properties=False)
            view.initialize()
            self.body_views[path] = view
        self.motion = CuroboMotion(self, backend_type=self.backend_type)
        for (i, arm) in enumerate(self.arms):
            for link in ('link7', 'link8'):
                view = RigidPrim(prim_paths_expr=arm.root_path + '/' + link, name=f'icl038_contact_{i}_{link}', track_contact_forces=True, contact_filter_prim_paths_expr=[self.layout['cabinet_path'] + '/link_2', self.layout['eraser_path']], max_contact_count=256, reset_xform_properties=False, disable_stablization=False)
                view.initialize()
                self.contact_views[i, link] = view
        self.result.update(physics_dt_s=self.dt, events=[], motion_profile=dict(PROFILE), expert_data_eligible=False, full_robot_sequence_tested=False, task_actuation='native robot motors; measured bilateral contact-gated PhysX grasp constraints', task_teleports_during_demonstration=0, external_tool_forces_during_demonstration=0, drawer_motor_targets_during_demonstration=0, scene_adjustment='cabinet moved between official mounts for reachable physical grasps; official robot/table/camera layout preserved')
        from tasks.ICL038_retrieve_use_return_tool.collection_tools.layout_variation import Policy
        self.policy = Policy(self)
        self.tool_arm = self.policy.index(1)
        self.result['physical_arm_roles'] = dict(drawer=self.policy.index(0), tool=self.tool_arm)
        self.contact_stream = (args.output_dir / 'grasp_contacts.jsonl').open('w')

    def event(self, phase, **values):
        self.phase = phase
        row = dict(phase=phase, step=self.steps, time_s=self.steps * self.dt, **values)
        self.result['events'].append(row)
        print('[ICL038 EXPERT]', json.dumps(row), flush=True)
        self.result['last_phase'] = phase
        save_json(self.args.output_dir / 'result.json', self.result)

    def drawer(self):
        return float(array(self.cabinet.get_joint_positions())[self.cabinet.get_dof_index('joint_2')])

    def set_drawer_setup_hold(self, enabled):
        if self.collecting:
            raise RuntimeError('Drawer drive changes are setup-only')
        controller = self.cabinet.get_articulation_controller()
        (kp, kd) = controller.get_gains()
        kp = array(kp).copy()
        kd = array(kd).copy()
        index = self.cabinet.get_dof_index('joint_2')
        kp[index] = 900.0 if enabled else 0.0
        kd[index] = 90.0 if enabled else 3.0
        controller.set_gains(kps=self.tensor(kp), kds=self.tensor(kd), save_to_usd=True)
        controller.set_max_efforts(np.array([50.0 if enabled else 3.0]), joint_indices=[index])
        (actual_kp, actual_kd) = controller.get_gains()
        self.result['drawer_drive_setup'] = dict(holding=enabled, native_stiffness=float(array(actual_kp)[index]), native_damping=float(array(actual_kd)[index]), before_demonstration=True)
        if not enabled and self.result['drawer_drive_setup']['native_stiffness'] != 0.0:
            raise RuntimeError('Middle drawer native closing spring remains enabled')

    def object_pose(self, path):
        (p, q) = self.body_views[path].get_world_poses()
        return (array(p)[0].astype(float), Rotation.from_quat(np.roll(array(q)[0], -1)).as_matrix())

    def eraser_transform(self):
        (p, q) = self.pose()
        return (p, Rotation.from_quat(np.roll(q, -1)).as_matrix())

    def record_state(self):
        robots = []
        for (i, arm) in enumerate(self.arms):
            (p, r) = arm.pose()
            q = np.roll(Rotation.from_matrix(r).as_quat(), 1)
            pose = np.r_[p, q]
            old = self.previous.get(i)
            delta = np.zeros(6) if old is None else np.r_[p - old[:3], (Rotation.from_quat(np.roll(q, -1)) * Rotation.from_quat(np.roll(old[3:], -1)).inv()).as_rotvec()]
            self.previous[i] = pose
            robots.append(dict(arm='left' if i == 0 else 'right', joint_names=arm.names, positions=arm.robot.get_joint_positions().tolist(), velocities=arm.robot.get_joint_velocities().tolist(), joint_position_command=arm.commanded.tolist(), ee_pose_world_xyz_wxyz=pose.tolist(), ee_delta_world_xyz_rotvec=delta.tolist()))
        (p, q) = self.pose()
        row = dict(step=self.steps, time_s=self.steps * self.dt, phase=self.phase, robots=robots, eraser_position_m=p.tolist(), eraser_quaternion_wxyz=q.tolist(), drawer_open_m=self.drawer(), ink_remaining=self.ink.remaining, eraser_board_force_n=self.force(), held=self.held is not None)
        self.streams['trajectory'].write(json.dumps(row) + '\n')

    def record_depth(self, name, depth):
        return self.depth_writer.record(name, depth, timestamp=self.steps * self.dt, step=self.steps, native_physics_step=self.steps + self.initial_steps)

    def record_frame(self, index, depth_metadata=None):
        self.streams['video_frames'].write(json.dumps(dict(frame=index, step=self.steps, time_s=self.steps * self.dt, depth=depth_metadata)) + '\n')

    def sample_contacts(self):
        for i in range(2):
            forces = []
            for link in ('link7', 'link8'):
                a = array(self.contact_views[i, link].get_contact_force_matrix(dt=self.dt))
                if a.size == 0:
                    raise RuntimeError('Finger contact filters have no physics shapes')
                forces.append(np.linalg.norm(a.reshape(-1, 2, 3).sum(0), axis=-1))
            self.last_forces[i] = np.array(forces)
        if self.collecting and (self.active_contacts is not None or self.steps % 5 == 0):
            self.contact_stream.write(json.dumps(dict(step=self.steps, phase=self.phase, forces_n={str(i): f.tolist() for (i, f) in self.last_forces.items()})) + '\n')

    def tick(self, seconds, servo=None, erase=False):
        if servo is not None:
            raise RuntimeError('External-force tool servo is forbidden in expert episodes')
        from env.robot_manager.control_manager import MetaControl
        for _ in range(max(1, round(seconds / self.dt))):
            self.env.step([MetaControl(copy.deepcopy(self.pending_controls))])
            self.env.sim_step(render=False)
            self.steps += 1
            self.sample_contacts()
            safety_error = None
            if self.held is not None:
                (ep, er) = self.arms[self.tool_arm].pose()
                (hp, hr) = self.eraser_transform()
                drift = float(np.linalg.norm(er.T @ (hp - ep) - self.held[0]))
                self.maximum_drift = max(self.maximum_drift, drift)
                if drift > 0.012:
                    safety_error = f'Eraser grasp slipped {drift:.4f} m'
                if self.phase.startswith(('board_contact', 'wipe_', 'board_lift')):
                    force = self.force()
                    self.peak_wipe_force = max(self.peak_wipe_force, force)
                    if force > 8.0:
                        safety_error = f'Board contact force exceeded 8 N: {force}'
                    if hp[2] < self.layout['board_top_z'] - 0.004:
                        safety_error = 'Tool penetrated the board height envelope'
            if self.erase_enabled:
                (p, r) = self.eraser_transform()
                force = self.force()
                self.peak_wipe_force = max(self.peak_wipe_force, force)
                if force > 8.0:
                    safety_error = f'Board contact force exceeded 8 N: {force}'
                if safety_error is None:
                    self.ink.erase(p[:2], r[:2, :2], self.size[:2] / 2, force, p[2], r[2, 2])
            if self.collecting:
                self.record_state()
                if self.steps % 5 == 0:
                    self.motion.record()
                if self.steps * self.dt + 1e-09 >= self.next_frame_time and self.recorder.frame_count < int(PROFILE['maximum_episode_s'] * PROFILE['video_fps']):
                    self.recorder.capture(force=True)
                    self.next_frame_time += 1 / 30
            if safety_error is not None:
                raise RuntimeError(safety_error)

    def validate_route(self, index, sequence, phase):
        geometry = self.gripper_geometry
        arm = self.arms[index]
        boxes = []
        from pxr import Usd, UsdGeom
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        for (name, path) in self.layout['cabinet_collision_parts'].items():
            if name in ('cabinet/link_2/panel_7', 'cabinet/link_2/panel_8', 'cabinet/link_2/panel_9') and phase.startswith(('drawer_pull', 'drawer_push')) and (self.drawer_joint is not None):
                continue
            b = cache.ComputeWorldBound(self.stage.GetPrimAtPath(path)).ComputeAlignedRange()
            (lo, hi) = (np.array(b.GetMin()), np.array(b.GetMax()))
            (lo, hi) = self.motion.backend.planning_bounds(name, lo, hi)
            boxes.append((name, (lo + hi) / 2, np.eye(3), hi - lo))
        if index == self.tool_arm and self.tool_released:
            (p, r) = self.eraser_transform()
            boxes.append(('released_eraser', p + r @ np.array([0.0, 0.0, self.size[2] / 2]), r, self.size))
        pushing = phase.startswith('drawer_push') and self.drawer_joint is not None
        if pushing:
            (p, r) = self.eraser_transform()
            boxes.append(('drawer_contents/eraser', p + r @ np.array([0.0, 0.0, self.size[2] / 2]), r, self.size))
        start = arm.pose()[0]
        for joints in sequence:
            pose = arm.kine.fk(joints)
            current_boxes = boxes
            if pushing:
                delta = np.array([0.0, pose[1, 3] - start[1], 0.0])
                current_boxes = [(name, center + delta if name.startswith(('cabinet/link_2/', 'drawer_contents/')) else center, r, size) for (name, center, r, size) in boxes]
            geometry.check_pose(pose[:3, 3], pose[:3, :3], arm.gripper_target, current_boxes, table_z=0.765, clearance_m=0.0001)
        if phase.startswith(('drawer_pull', 'drawer_push')):
            (p0, r0) = arm.pose()
            positions = np.array([arm.kine.fk(j)[:3, 3] for j in sequence])
            if np.max(np.abs(positions[:, [0, 2]] - p0[[0, 2]])) > 0.003:
                raise RuntimeError('Drawer route leaves 3 mm prismatic corridor')
            if pushing:
                future = self.drawer() - (positions[:, 1] - p0[1])
                if future.min() < -0.002 or future.max() > self.layout['drawer_open_target_m'] + 0.003:
                    raise RuntimeError('Predicted push leaves the previously opened slide corridor')
                angles = [Rotation.from_matrix(arm.kine.fk(q)[:3, :3] @ r0.T).magnitude() for q in sequence]
                if max(angles) > np.deg2rad(1.0):
                    raise RuntimeError('Drawer push rotates the handle more than one degree')
                self.motion.backend.check_drawer_push(index, sequence)

    def pinch(self, index, target):
        index = self.policy.index(index)
        self.event(target + '_pinch')
        self.active_contacts = (index, target)
        filt = 0 if target == 'drawer' else 1
        arm = self.arms[index]
        q = self.motion.joints(index)
        consecutive = 0
        closing = np.r_[np.linspace(arm.gripper_target, 0.0, round(0.5 / self.dt)), np.zeros(round(0.12 / self.dt))]
        for grip in closing:
            arm.command(q, float(grip))
            self.tick(self.dt)
            forces = self.last_forces[index][:, filt]
            consecutive = consecutive + 1 if np.all(forces > 0.02) else 0
            if consecutive >= 8:
                break
        if consecutive < 8:
            self.snapshot(target + '_failed_pinch')
            raise RuntimeError(f'{target}: no stable bilateral pinch, forces={forces.tolist()}')
        arm.gripper_target = float(grip)
        self.tick(0.04)
        if not np.all(self.last_forces[index][:, filt] > 0.02):
            raise RuntimeError(f'{target}: bilateral contact lost during hold')
        self.result[target + '_pinch'] = dict(passed=True, arm=index, grip_m=float(grip), finger_forces_n=self.last_forces[index][:, filt].tolist(), stable_steps=8)
        self.active_contacts = None

    def attach(self, index, path, name):
        index = self.policy.index(index)
        from pxr import Gf, Sdf, UsdPhysics
        if not self.result.get(name + '_pinch', {}).get('passed'):
            raise RuntimeError('Refusing unverified attachment')
        (ep, er) = self.arms[index].pose()
        (hp, hr) = self.object_pose(path)
        relative = (er.T @ (hp - ep), er.T @ hr)
        joint = UsdPhysics.FixedJoint.Define(self.stage, '/World/ICL038/' + name + '_Grasp')
        joint.CreateJointEnabledAttr(False)
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(self.arms[index].root_path + '/link6')])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(path)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*relative[0]))
        q = Rotation.from_matrix(relative[1]).as_quat()
        joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0)))
        joint.CreateJointEnabledAttr(True)
        if name == 'drawer':
            self.drawer_joint = joint
        self.event(name + '_attached', native_joint=str(joint.GetPath()), contact_gated=True)
        return (joint, relative)

    def release(self, index, joint):
        logical_index = index
        index = self.policy.index(index)
        arm = self.arms[index]
        q = self.motion.joints(index)
        joint.GetJointEnabledAttr().Set(False)
        if logical_index == 0:
            self.drawer_joint = None
        opening = 0.032 if logical_index == 1 else 0.044
        for grip in np.linspace(arm.gripper_target, opening, round(0.08 / self.dt)):
            arm.command(q, float(grip))
            self.tick(self.dt)
        arm.gripper_target = opening

    def move(self, index, p, r, phase):
        self.event(phase)
        carried = 'eraser' if self.held is not None and index == 1 else None
        (p, r) = self.policy.to_world_pose(np.asarray(p), np.asarray(r))
        self.motion.move_pose(self.policy.index(index), p, r, phase, carried=carried)
        self.result['robot_motion_executed'] = True

    def move_tool(self, target, phase, orientation=None):
        er = getattr(self, 'flat_orientation', self.held_orientation) if orientation is None else orientation
        self.move(1, np.asarray(target) - er @ self.policy.local_held_offset(), er, phase)

    def run(self):
        layout = self.policy.layout
        arms = self.policy.arms
        motion = self.policy.motion
        ink = self.policy.ink
        self.tick(0.6)
        self.set_drawer_setup_hold(False)
        self.tick(0.2)
        initial = self.policy.pose()[0].copy()
        self.result['setup_settled_state'] = dict(drawer_open_m=self.drawer(), eraser_position_m=initial.tolist())
        floor = layout['middle_drawer_floor_z_m']
        scale_ratio = np.asarray(layout['cabinet_scale_relative_to_reference'])
        backoff_m = 0.014 * float(scale_ratio[0])
        handle_lift_m = 0.06 * float(scale_ratio[2])
        floor_height_delta = floor - 0.8628948
        self.result['cabinet_motion_adaptation'] = dict(action_order_unchanged=True, scale_relative_to_reference=scale_ratio.tolist(), handle_backoff_m=backoff_m, handle_lift_m=handle_lift_m, floor_height_delta_m=float(floor_height_delta), cabinet_top_z_m=layout['cabinet_top_z_m'])
        settle_error = float(np.linalg.norm(initial[:2] - np.array(layout['eraser_initial_position_m'][:2])))
        upright_tool = abs(float(np.dot(np.asarray(layout['eraser_initial_working_normal_world']), [0.0, 0.0, 1.0]))) < 0.95
        settle_tolerance = 0.025 if upright_tool else 0.02 if scale_ratio[0] < 1.0 else 0.01
        self.result['cabinet_motion_adaptation'].update(eraser_settle_xy_error_m=settle_error, eraser_settle_xy_tolerance_m=settle_tolerance)
        valid_height = floor + 0.015 < initial[2] < floor + 0.04 if upright_tool else floor - 0.004 < initial[2] < floor + 0.014
        if settle_error > settle_tolerance or not valid_height:
            raise RuntimeError(f'Eraser did not settle on middle drawer floor: {initial}')
        if abs(self.drawer()) > 0.002:
            raise RuntimeError(f'Initial drawer is not closed: {self.drawer()} m')
        self.initial_steps = self.steps
        self.steps = 0
        self.previous = {}
        self.result['initial_eraser_position_m'] = initial.tolist()
        (_, initial_rotation) = self.policy.eraser_transform()
        normal = initial_rotation @ np.array(layout['eraser_working_normal_local'])
        expected_normal = np.asarray(layout['eraser_initial_working_normal_world'])
        self.result['eraser_cabinet_orientation'] = dict(passed=bool(np.dot(normal, expected_normal) > 0.97), working_normal_world=normal.tolist(), expected_working_normal_world=expected_normal.tolist(), placement='black working face down; long edge parallel to cabinet side' if abs(float(expected_normal[2])) > 0.95 else 'standing on narrow edge inside middle drawer')
        if not self.result['eraser_cabinet_orientation']['passed']:
            raise RuntimeError('Eraser did not settle in its upright middle-drawer orientation')
        self.result['initial_ink_segments'] = ink.remaining
        from core.common.lerobot_storage import DepthParquetWriter
        self.depth_writer = DepthParquetWriter(self.args.output_dir / 'depth.parquet')
        for name in ('trajectory', 'video_frames'):
            self.streams[name] = (self.args.output_dir / (name + '.jsonl')).open('w')
        self.recorder._episode_writer = self
        self.collecting = True
        self.record_state()
        self.recorder.warmup(render_frames=24, advance_physics=lambda **kw: None)
        self.next_frame_time = 1 / 30
        if self.args.hard:
            self.set_style('hard')
        self.event('initial_ready', eraser_in_middle_drawer=True)
        path = self.args.output_dir / 'initial_scene.usda'
        if not self.stage.GetRootLayer().Export(str(path)):
            raise OSError(f'Cannot export initial scene: {path}')
        self.scene_assets.make_portable(path.name)
        self.snapshot('initial_expert')
        from pxr import Usd, UsdGeom
        cam = UsdGeom.Camera(self.stage.GetPrimAtPath(self.result['camera_contract']['cam_head']['path']))
        camera_world = np.asarray(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        ink_world = np.asarray(UsdGeom.Xformable(ink.mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        vertices = np.asarray(ink.mesh.GetPointsAttr().Get())
        eye = np.c_[vertices, np.ones(len(vertices))] @ ink_world.T @ np.linalg.inv(camera_world).T
        if np.any(eye[:, 2] >= 0.0):
            raise RuntimeError('Initial text is behind the main camera')
        focal = cam.GetFocalLengthAttr().Get()
        pixels = np.column_stack((320.0 + 640.0 * focal / cam.GetHorizontalApertureAttr().Get() * eye[:, 0] / -eye[:, 2], 240.0 - 480.0 * focal / cam.GetVerticalApertureAttr().Get() * eye[:, 1] / -eye[:, 2]))
        low = np.floor(pixels.min(0)).astype(int) - 8
        high = np.ceil(pixels.max(0)).astype(int) + 8
        if np.any(low < 0) or np.any(high > [640, 480]):
            raise RuntimeError('Complete bold text does not fit the main camera')
        self.board_visual_roi = [int(low[0]), int(low[1]), int(high[0] - low[0]), int(high[1] - low[1])]
        self.result['initial_text_projection'] = dict(main_camera_roi_xywh=self.board_visual_roi, projected_text_bbox_xyxy=[*pixels.min(0).tolist(), *pixels.max(0).tolist()], scope='all initial ink mesh vertices plus 8 pixel border; actual USD camera')
        if self.args.until == 'initial':
            return
        rh = np.column_stack(([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]))
        if scale_ratio[2] > 1.0:
            rh = Rotation.from_euler('z', -30.0, degrees=True).as_matrix() @ rh
            self.result['cabinet_motion_adaptation']['handle_approach_yaw_deg'] = -30.0
        handle = np.array(layout['drawer_handle_closed_m'])
        tcp = np.array([0.151, 0.0, -0.000244])
        target = handle - rh @ tcp
        preflight_y = -0.45 + (layout['expert_cabinet_xy_m'][1] - 0.06)
        self.move(0, [-0.24, preflight_y, 1.08 + floor_height_delta], rh, 'drawer_handle_preflight')
        preflight = np.array([-0.24, preflight_y, 1.08 + floor_height_delta])
        approach = target - [0.0, 0.055, 0.0]
        for (fraction, phase) in ((0.4, 'drawer_handle_front_stage'), (0.75, 'drawer_handle_near_stage')):
            waypoint = preflight + (approach - preflight) * fraction
            self.move(0, waypoint, rh, phase)
        self.move(0, approach, rh, 'drawer_handle_approach')
        self.move(0, target, rh, 'drawer_handle_grasp')
        self.pinch(0, 'drawer')
        (self.drawer_joint, _) = self.attach(0, layout['cabinet_path'] + '/link_2', 'drawer')
        begin = self.drawer()
        (p0, r) = arms[0].pose()
        for (i, distance) in enumerate(np.linspace(0.0, layout['drawer_open_target_m'], 4)[1:], 1):
            self.move(0, p0 + [0.0, -distance, 0.0], r, f'drawer_pull_{i:02d}')
        self.tick(0.08)
        opened = self.drawer()
        minimum_open = 0.85 * layout['drawer_open_target_m']
        if opened - begin < minimum_open:
            raise RuntimeError(f'Drawer did not physically open: {opened}')
        self.result['drawer_open'] = dict(passed=True, initial_m=begin, opened_m=opened, robot_actuated=True)
        self.release(0, self.drawer_joint)
        self.drawer_joint = None
        (p, r) = arms[0].pose()
        self.move(0, p - [0.0, backoff_m, 0.0], r, 'drawer_release_backoff')
        (p, r) = arms[0].pose()
        self.move(0, p + [0.0, 0.0, handle_lift_m], r, 'drawer_release_retreat')
        (p, r) = arms[0].pose()
        self.left_drawer_clearance = (p.copy(), r.copy())
        self.left_drawer_clearance_joints = motion.joints(0).copy()
        parked = motion.origin[0].copy()
        park_offset = 0.25 + 0.95 * (float(scale_ratio[0]) - 1.0)
        parked[0] += -park_offset if self.policy.mirrored else park_offset
        self.result['cabinet_motion_adaptation']['left_wait_joint1_offset_rad'] = float(parked[0] - motion.origin[0][0])
        motion.move_joints(0, parked, 'park_left_after_open')
        self.result['drawer_stays_open'] = dict(passed=self.drawer() > minimum_open, open_m=self.drawer(), passive_joint=True)
        if not self.result['drawer_stays_open']['passed']:
            raise RuntimeError('Middle drawer closed after releasing the handle')
        if self.args.until == 'drawer':
            return
        arm = arms[1]
        q = motion.joints(1)
        self.event('eraser_gripper_preclose', target_m=0.032)
        for grip in np.linspace(arm.gripper_target, 0.032, round(0.08 / self.dt)):
            arm.command(q, float(grip))
            self.tick(self.dt)
        arm.gripper_target = 0.032
        (hp, hr) = self.policy.eraser_transform()
        self.saved_tool_pose = (hp.copy(), hr.copy())
        candidates = []
        self.result['right_grasp_candidates'] = candidates
        selected = None
        long_axis = hr[:, 0].copy()
        long_axis[2] = 0.0
        long_axis /= np.linalg.norm(long_axis)
        toward_tool = hp - arms[1].kine.base[:3, 3]
        horizontal = long_axis * (1.0 if np.dot(toward_tool, long_axis) >= 0.0 else -1.0)
        side_entry = abs(horizontal[0]) > 0.8
        stage_angle = 20.0 if side_entry else 40.0
        stage_approach = horizontal * np.sin(np.deg2rad(stage_angle)) + [0.0, 0.0, -np.cos(np.deg2rad(stage_angle))]
        stage_closing = np.cross([0.0, 0.0, 1.0], long_axis) * (-1.0 if side_entry else 1.0)
        stage_rotation = np.column_stack((stage_approach, stage_closing, np.cross(stage_approach, stage_closing)))
        entry_height = max(1.2, floor + (0.3 if scale_ratio[2] > 1.0 else 0.24))
        self.result['cabinet_motion_adaptation']['right_entry_link6_z_m'] = float(entry_height)
        self.result['cabinet_motion_adaptation']['right_entry_height_increase_m'] = float(entry_height - max(1.14, floor + 0.2))
        if side_entry:
            rise_long = np.array([0.0, 1.0, 0.0])
            rise_angle = np.deg2rad(40.0)
            rise_approach = rise_long * np.sin(rise_angle) + [0.0, 0.0, -np.cos(rise_angle)]
            rise_closing = np.cross([0.0, 0.0, 1.0], rise_long)
            rise_rotation = np.column_stack((rise_approach, rise_closing, np.cross(rise_approach, rise_closing)))
            self.move(1, [0.2, -0.2, 1.14], rise_rotation, 'eraser_grasp_rise_stage')
            self.move(1, [0.2, -0.2, 1.14], stage_rotation, 'eraser_grasp_orient_stage')
        self.move(1, [0.2 if side_entry else 0.11, -0.2, entry_height], stage_rotation, 'eraser_grasp_stage')
        self.right_stage_joints = motion.joints(1).copy()
        grasp_angles = (40.0, 50.0, 30.0, 60.0, 75.0, 20.0) if scale_ratio[2] > 1.0 else (40.0, 50.0, 30.0, 60.0, 75.0)
        approaches = [(h, a, o, -1.0) for (h, o, a) in ((0.02, -0.02, 40.0), (0.018, -0.02, 40.0), (0.022, -0.02, 40.0), (0.02, -0.02, 30.0), (0.018, 0.0, 40.0), (0.012, 0.0, 40.0), (0.018, 0.0, 30.0))] if side_entry else []
        approaches += [(h, a, o, s) for h in (0.027, 0.031, 0.035, 0.038) for o in (0.0, -0.025, 0.025, -0.04) for a in grasp_angles for s in (1.0, -1.0)]
        for (height, angle, offset, sign) in approaches:
            a = np.deg2rad(angle)
            approach = horizontal * np.sin(a) + np.array([0.0, 0.0, -np.cos(a)])
            closing = np.cross([0.0, 0.0, 1.0], long_axis) * sign
            er = np.column_stack((approach, closing, np.cross(approach, closing)))
            grasp = hp + offset * long_axis + [0.0, 0.0, height] - er @ tcp
            pregrasp = grasp - approach * 0.02
            phase = f'eraser_grasp_candidate_{len(candidates):02d}'
            row = dict(grasp_height_m=height, angle_deg=angle, tool_long_axis_offset_m=offset, finger_sign=sign, passed=False)
            candidates.append(row)
            try:
                vertical_half_extent = float((np.abs(hr) @ self.size / 2.0)[2])
                body_center_offset = float((hr @ np.array([0.0, 0.0, self.size[2] / 2.0]))[2])
                body_low = body_center_offset - vertical_half_extent
                body_high = body_center_offset + vertical_half_extent
                row['vertical_contact_check'] = dict(grasp_offset_m=height, body_low_m=body_low, body_high_m=body_high, edge_margin_m=min(height - body_low, body_high - height))
                if height < body_low + 0.006 or height > body_high - 0.006:
                    raise RuntimeError('Grasp center falls outside the eraser body with 6 mm edge margin')
                row['opening_check'] = self.gripper_geometry.check_opening(self.size, hr, er)
                opening = self.gripper_geometry.opening(arm.gripper_target)
                row['opening_check']['opening_m'] = opening
                if row['opening_check']['required_width_m'] + 0.004 > opening:
                    raise RuntimeError('Scaled tool exceeds the preclosed gripper opening')
                path = motion.plan_pose(1, pregrasp, er, phase)
                contact = motion._plan(motion.backend.plan_pose, 1, path[-1], grasp, er, phase + '_contact', None)
                motion.check_route(1, contact, phase + '_contact')
            except RuntimeError as exc:
                if 'CUDA' in str(exc) or 'cuda' in str(exc):
                    raise
                row['error'] = str(exc)
                print('[ICL038 GRASP]', json.dumps(row), flush=True)
                save_json(self.args.output_dir / 'result.json', self.result)
                continue
            row['passed'] = True
            selected = (grasp, pregrasp, er, path)
            break
        if selected is None:
            raise RuntimeError('No collision-checked right-arm eraser approach candidate')
        (grasp, pregrasp, er, path) = selected
        self.return_pregrasp = (pregrasp.copy(), er.copy())
        self.event('eraser_grasp_approach', selected_candidate=candidates[-1])
        motion.execute_pose(1, pregrasp, er, 'eraser_grasp_approach', path)
        self.move(1, grasp, er, 'eraser_grasp_contact')
        self.pinch(1, 'eraser')
        (self.eraser_joint, self.held) = self.attach(1, layout['eraser_path'], 'eraser')
        self.held_orientation = arms[1].pose()[1].copy()
        flat_tool = bool(np.dot(np.asarray(layout['eraser_initial_working_normal_world']), [0.0, 0.0, 1.0]) < -0.95)
        motion.backend.set_payload(self.held)
        self.extraction_orientation = self.held_orientation if flat_tool else self.held_orientation @ Rotation.from_euler('y', -candidates[-1]['finger_sign'] * float(np.dot(horizontal, long_axis)) * 45.0, degrees=True).as_matrix()
        extraction_backoff = 0.018 * float(scale_ratio[0])
        from pxr import Usd, UsdGeom
        drawer_bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        drawer_top_z = float(drawer_bounds.ComputeWorldBound(self.stage.GetPrimAtPath(layout['cabinet_path'] + '/link_2')).ComputeAlignedRange().GetMax()[2])
        if side_entry and flat_tool:
            self.preclear_lift = 0.025
            extraction_lift = max(0.2, drawer_top_z + 0.055 - hp[2])
            self.extraction_steps = ()
        elif side_entry:
            measured_panels = [v for v in self.result['native_collision_proxies']['1'].values() if v.get('object') in ('cabinet/link_2/panel_2', 'cabinet/link_2/panel_3')]
            side_top_z = max((v['world_high_m'][2] for v in measured_panels))
            self.preclear_lift = max(0.12, side_top_z + 0.015 - self.size[2] / 2 - hp[2])
            extraction_lift = max(self.preclear_lift + 0.05, side_top_z + 0.065 - self.size[2] / 2 - hp[2])
            self.result['cabinet_motion_adaptation']['measured_drawer_side_top_z_m'] = side_top_z
            self.extraction_steps = ((0.0, extraction_lift),) if flat_tool else ((5.0, self.preclear_lift + 0.01), (15.0, self.preclear_lift + 0.025), (45.0, extraction_lift))
        else:
            extraction_lift = max(0.18, drawer_top_z + 0.05 - hp[2])
            self.extraction_steps = ((5.0, 0.035 * float(scale_ratio[2])), (15.0, 0.06 * float(scale_ratio[2])), (45.0, extraction_lift))
            self.preclear_lift = 0.025
        self.extraction_backoff_vector = -horizontal * extraction_backoff
        self.extraction_offset = self.extraction_backoff_vector + [0.0, 0.0, extraction_lift]
        self.result['cabinet_motion_adaptation'].update(extraction_backoff_m=extraction_backoff, extraction_lift_m=float(extraction_lift), opened_drawer_top_z_m=drawer_top_z, extraction_target_root_z_m=float(hp[2] + extraction_lift))
        self.extraction_sign = -candidates[-1]['finger_sign'] * float(np.dot(horizontal, long_axis))
        if side_entry and flat_tool:
            self.extraction_backoff_vector = np.array([0.0, -0.018 * float(scale_ratio[0]), 0.0])
            self.extraction_offset = self.extraction_backoff_vector + [0.0, 0.0, extraction_lift]
            self.move_tool(hp + [0.0, 0.0, self.preclear_lift], 'eraser_lift_preclear', self.held_orientation)
            self.move_tool(hp + self.extraction_backoff_vector + [0.0, 0.0, self.preclear_lift], 'eraser_extract_backoff', self.held_orientation)
            for (i, (tilt, dz)) in enumerate(((5.0, 0.035), (15.0, 0.06), (45.0, extraction_lift))):
                rotation = self.held_orientation @ Rotation.from_euler('y', self.extraction_sign * tilt, degrees=True).as_matrix()
                phase = 'eraser_lift_clear_drawer' if i == 2 else f'eraser_extract_tilt_{int(tilt):02d}'
                self.move_tool(hp + self.extraction_backoff_vector + [0.0, 0.0, dz], phase, rotation)
            self.extraction_orientation = rotation.copy()
            side_exit_offset = np.zeros(3)
        elif side_entry:
            withdraw_delta = pregrasp - grasp
            if flat_tool:
                withdraw_delta = withdraw_delta * 2.5
            withdrawn = hp + withdraw_delta
            self.move_tool(withdrawn, 'eraser_lift_preclear')
            side_exit_offset = np.zeros(3)
            lift_count = max(2, int(np.ceil(self.preclear_lift / 0.02)) + 1)
            lift_marks = np.linspace(0.0, self.preclear_lift, lift_count)[1:]
            for (i, dz) in enumerate(lift_marks, 1):
                rotation = None
                if dz >= 0.08:
                    rotation = self.held_orientation @ Rotation.from_euler('y', self.extraction_sign * 5.0, degrees=True).as_matrix()
                if not flat_tool and dz >= self.preclear_lift - 0.0001:
                    side_exit_offset = np.array([0.14, 0.0, 0.0])
                self.move_tool(withdrawn + side_exit_offset + [0.0, 0.0, float(dz)], f'eraser_lift_side_clear_{i:02d}', rotation)
            if flat_tool:
                side_exit_offset = np.array([0.14, 0.0, 0.0])
                self.move_tool(withdrawn + [0.0, 0.0, self.preclear_lift], 'eraser_lift_clear_side_panel')
                self.move_tool(withdrawn + side_exit_offset + [0.0, 0.0, self.preclear_lift], 'eraser_exit_drawer_side')
        else:
            self.move_tool(hp + [0.0, 0.0, self.preclear_lift], 'eraser_lift_preclear')
        if not side_entry:
            self.move_tool(hp + self.extraction_backoff_vector + [0.0, 0.0, self.preclear_lift], 'eraser_extract_backoff')
        for (i, (tilt, dz)) in enumerate(self.extraction_steps):
            rotation = self.held_orientation @ Rotation.from_euler('y', self.extraction_sign * tilt, degrees=True).as_matrix()
            phase = 'eraser_lift_clear_drawer' if i == len(self.extraction_steps) - 1 else f'eraser_extract_tilt_{int(tilt):02d}'
            extraction_base = hp + side_exit_offset if side_entry else hp + self.extraction_backoff_vector
            self.move_tool(extraction_base + [0.0, 0.0, dz], phase, rotation)
        if side_entry and (not flat_tool):
            self.move_tool(hp + side_exit_offset + self.extraction_offset, 'eraser_extract_backoff', self.extraction_orientation)
        self.tick(0.08)
        (actual, actual_rotation) = self.policy.eraser_transform()
        if actual[2] - hp[2] < 0.12:
            raise RuntimeError('Tool did not lift under the robot grasp')
        working_normal = actual_rotation @ np.array(layout['eraser_working_normal_local'])
        if working_normal[2] > -0.65:
            raise RuntimeError('Extraction turned the working face away from down')
        self.result['eraser_load_gate'] = dict(passed=True, lift_m=float(actual[2] - hp[2]), held_drift_m=self.maximum_drift, hold_s=0.16, working_normal_world=working_normal.tolist())
        self.snapshot('right_eraser_lift')
        if self.args.until == 'pickup':
            return
        label = ink.segments.reshape(-1, 2)
        wipe_y = float((label[:, 1].min() + label[:, 1].max()) / 2)
        wipe_yaw = Rotation.from_euler('z', -90.0 if side_entry else 0.0, degrees=True).as_matrix()
        face_down = np.eye(3) if flat_tool else Rotation.from_euler('x', -75.0, degrees=True).as_matrix()
        wipe_transform = wipe_yaw @ face_down
        wipe_tool_rotation = wipe_transform @ self.saved_tool_pose[1]
        wipe_wrist_rotation = wipe_transform @ self.held_orientation
        half_x = float(np.abs(wipe_tool_rotation[0, :2]) @ (self.size[:2] / 2)) - 0.002
        wipe_left = float(label[:, 0].min() + half_x - 0.025)
        wipe_right = float(label[:, 0].max() - half_x + 0.025)
        self.result['wipe_coverage'] = dict(left_m=wipe_left, right_m=wipe_right, center_y_m=wipe_y, effective_half_width_x_m=half_x, edge_overlap_m=0.025, eraser_scale=layout['eraser_uniform_scale'], sweep_count=1, long_edge='across text height; perpendicular to sweep direction')
        self.move_tool([0.11, actual[1], actual[2]], 'transfer_clear_cabinet_side', self.extraction_orientation)
        self.move_tool([0.11, wipe_y, actual[2]], 'transfer_to_board', self.extraction_orientation)
        self.move_tool([0.11, wipe_y, 0.9], 'board_preflatten_clearance', self.extraction_orientation)
        self.move_tool([0.11, wipe_y, 0.9], 'board_flatten_after_transfer', wipe_wrist_rotation)
        self.flat_orientation = wipe_wrist_rotation
        self.move_tool([wipe_left, wipe_y, 0.9], 'board_align_start')
        (ap, ar) = self.policy.eraser_transform()
        cross = (label - ap[:2]) @ ar[:2, 0]
        half_cross = self.size[0] / 2 - 0.002
        margin = float(half_cross - np.max(np.abs(cross)) - ink.stroke_width_m / 2)
        normal = ar @ np.array(layout['eraser_working_normal_local'])
        self.result['wipe_alignment'] = dict(passed=bool(margin >= 0.003 and normal[2] < -0.97 and (abs(ap[1] - wipe_y) < 0.005)), text_height_m=float(np.ptp(label[:, 1])), effective_cross_span_m=float(2 * half_cross), minimum_cross_margin_m=margin, center_y_error_m=float(abs(ap[1] - wipe_y)), working_normal_world=normal.tolist(), working_face='black source +Y; runtime -Z', before_first_contact=True)
        if not self.result['wipe_alignment']['passed']:
            raise RuntimeError('Black working face is not aligned to cover the complete text height')
        self.snapshot('black_face_aligned_before_contact')
        top = layout['board_top_z']
        self.move_tool([wipe_left, wipe_y, top + 0.004], 'board_contact_approach')
        touch_z = top - 0.0035
        self.move_tool([wipe_left, wipe_y, touch_z], 'board_contact_touch')
        contact_samples = []
        for _ in range(10):
            if self.force() > 0.08:
                break
            self.tick(self.dt)
            contact_samples.append(self.force())
        self.result['board_contact_settle_samples_n'] = contact_samples
        if self.force() <= 0.08:
            raise RuntimeError('No board contact within the permitted height envelope')
        self.result['wipe_contact_acquisition'] = dict(passed=True, target_root_z_m=float(touch_z), measured_root_z_m=float(self.policy.pose()[0][2]), force_n=self.force())
        right = arms[1]
        commanded = right.kine.fk(right.commanded[right.arm])
        touch_z = float((commanded[:3, 3] + commanded[:3, :3] @ self.policy.local_held_offset())[2])
        self.result['wipe_contact_acquisition']['held_command_root_z_m'] = touch_z
        touch_z -= 0.00015
        self.result['wipe_contact_acquisition']['sweep_preload_m'] = 0.00015
        self.erase_enabled = True
        self.tick(0.04)
        for (i, x) in enumerate(np.linspace(wipe_left, wipe_right, 5)[1:], 1):
            self.move_tool([float(x), wipe_y, float(touch_z)], f'wipe_single_{i:02d}')
        self.erase_enabled = False
        self.result['robot_wipe'] = dict(passed=ink.remaining == 0, initial=self.result['initial_ink_segments'], remaining=ink.remaining, maximum_board_force_n=self.peak_wipe_force, robot_actuated=True, sweep_count=1, working_face='black', reverse_or_cleanup_passes=0, ink_visibility=ink.mesh.GetVisibilityAttr().Get())
        if not self.result['robot_wipe']['passed']:
            raise RuntimeError('Single black-face sweep left active ink')
        self.snapshot('robot_wiped_board')
        self.move_tool([wipe_right, wipe_y, 0.85], 'board_lift_after_wipe')
        if self.args.until == 'wipe':
            return
        hp = self.saved_tool_pose[0]
        self.move_tool([0.11, wipe_y, 0.9], 'return_tilt_clearance')
        self.move_tool([0.11, wipe_y, 0.99], 'return_tilt_tool', self.extraction_orientation)
        self.flat_orientation = self.held_orientation
        if side_entry and flat_tool:
            self.move_tool([0.11, hp[1] + self.extraction_offset[1], hp[2] + self.extraction_offset[2]], 'return_align_cabinet_side', self.extraction_orientation)
            self.move_tool(hp + self.extraction_offset, 'return_above_drawer', self.extraction_orientation)
            for (tilt, dz) in ((15.0, 0.06), (5.0, 0.035)):
                rotation = self.held_orientation @ Rotation.from_euler('y', self.extraction_sign * tilt, degrees=True).as_matrix()
                self.move_tool(hp + self.extraction_backoff_vector + [0.0, 0.0, dz], f'eraser_return_tilt_{int(tilt):02d}', rotation)
            self.move_tool(hp + self.extraction_backoff_vector + [0.0, 0.0, self.preclear_lift], 'eraser_place_flatten')
            self.move_tool(hp + [0.0, 0.0, self.preclear_lift], 'eraser_place_align')
        else:
            self.move_tool([0.11, hp[1] + self.extraction_offset[1], 0.99], 'return_align_cabinet_side', self.extraction_orientation)
            self.move_tool([0.11, hp[1] + self.extraction_offset[1], 0.99], 'return_flatten_at_cabinet_side', self.held_orientation)
            self.move_tool([hp[0], hp[1] + self.extraction_offset[1], 0.99], 'return_above_drawer', self.held_orientation)
        self.move_tool(hp + [0.0, 0.0, 0.003], 'eraser_place_in_drawer')
        self.tick(0.08)
        self.held = None
        motion.backend.set_payload(None)
        self.release(1, self.eraser_joint)
        self.tool_released = True
        (p, r) = arms[1].pose()
        self.event('eraser_release_retreat')
        release_candidates = []
        candidates = [('original_pregrasp', self.return_pregrasp[0], self.return_pregrasp[1])]
        candidates += [(f'axis_{distance:g}', p - r[:, 0] * distance, r) for distance in (0.01, 0.008, 0.006, 0.012)]
        for (name, target, retreat_rotation) in candidates:
            try:
                retreat = motion.plan_pose(1, target, retreat_rotation, 'eraser_release_retreat')
                via_stage = motion._plan(motion.backend.plan_joints, 1, retreat[-1], self.right_stage_joints, 'park_right_after_return')
                motion.check_route(1, via_stage, 'park_right_after_return_stage')
                parked = motion._plan(motion.backend.plan_joints, 1, via_stage[-1], motion.origin[1], 'park_right_after_return')
                motion.check_route(1, parked, 'park_right_after_return')
            except RuntimeError as exc:
                if 'cuda' in str(exc).lower():
                    raise
                release_candidates.append(dict(name=name, passed=False, error=str(exc)))
                continue
            release_candidates.append(dict(name=name, passed=True))
            break
        else:
            self.result['release_retreat_candidates'] = release_candidates
            raise RuntimeError('No collision-checked release retreat and park route')
        self.result['release_retreat_candidates'] = release_candidates
        motion.execute_pose(1, target, retreat_rotation, 'eraser_release_retreat', retreat)
        self.released_tool_is_obstacle = True
        motion.follow(1, via_stage, 'park_right_after_return_stage')
        motion.follow(1, parked, 'park_right_after_return')
        (actual, _) = self.policy.eraser_transform()
        if np.linalg.norm(actual - hp) > 0.015:
            raise RuntimeError('Eraser was not returned to its drawer pose')
        self.result['tool_return'] = dict(passed=True, error_m=float(np.linalg.norm(actual - hp)))
        q = self.drawer()
        target = handle - [0.0, q, 0.0] - rh @ tcp
        self.event('drawer_close_clearance')
        motion.move_joints(0, self.left_drawer_clearance_joints, 'drawer_close_clearance')
        self.move(0, target - [0.0, backoff_m, 0.0], rh, 'drawer_close_approach')
        self.move(0, target, rh, 'drawer_close_grasp')
        self.pinch(0, 'drawer')
        (joint, _) = self.attach(0, layout['cabinet_path'] + '/link_2', 'drawer')
        (p, r) = arms[0].pose()
        push_count = max(1, int(np.ceil(abs(q) / 0.04)))
        for (i, travel) in enumerate(np.linspace(0.0, q, push_count + 1)[1:], 1):
            self.move(0, p + [0.0, float(travel), 0.0], r, f'drawer_push_{i:02d}')
        self.release(0, joint)
        motion.move_joints(0, motion.origin[0], 'park_left_final')
        final = self.drawer()
        tool = self.policy.pose()[0]
        self.result['drawer_close'] = dict(passed=abs(final) < 0.004, closed_m=final)
        self.result['tool_final_in_drawer'] = dict(passed=bool(np.linalg.norm(tool[:2] - initial[:2]) < 0.025 and floor - 0.006 < tool[2] < floor + 0.03), position_m=tool.tolist())
        self.result['full_robot_sequence_tested'] = True
        self.result['task_success'] = all((self.result[k]['passed'] for k in ('drawer_open', 'eraser_load_gate', 'robot_wipe', 'tool_return', 'drawer_close', 'tool_final_in_drawer')))
        self.snapshot('final_complete', record_video=False)
        from PIL import Image
        frame = np.asarray(Image.open(self.args.output_dir / 'final_complete_head.png').convert('RGB'))
        if frame.shape[:2] != (480, 640):
            raise RuntimeError(f'Unexpected main-camera final frame shape: {frame.shape}')
        (roi_x, roi_y, roi_w, roi_h) = self.board_visual_roi
        board = frame[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w].mean(axis=2)
        (dark_y, dark_x) = np.where(board < 125.0)
        self.result['board_visual_validation'] = dict(passed=len(dark_x) == 0, main_camera_roi_xywh=self.board_visual_roi, dark_pixel_threshold_rgb=125, dark_pixel_count=int(len(dark_x)), dark_pixel_bbox_xy=None if not len(dark_x) else [int(dark_x.min() + roi_x), int(dark_y.min() + roi_y), int(dark_x.max() + roi_x), int(dark_y.max() + roi_y)], after_both_arms_parked=True)
        self.event('complete', success=self.result['success'])
        self.result['task_timing'] = dict(duration_s=self.steps * self.dt, maximum_duration_s=PROFILE['maximum_episode_s'], passed=self.steps * self.dt <= PROFILE['maximum_episode_s'], scope='first recorded ready state through closed drawer and both arms parked', playback_speed=1.0, planning_wall_time_included=False)
        self.result['success'] = bool(self.result['task_success'] and self.result['board_visual_validation']['passed'] and self.result['task_timing']['passed'])
        self.result['events'][-1]['success'] = self.result['success']
        save_json(self.args.output_dir / 'result.json', self.result)

    def close(self):
        self.collecting = False
        for stream in self.streams.values():
            stream.close()
        if hasattr(self, 'contact_stream'):
            self.contact_stream.close()
        if hasattr(self, 'depth_writer'):
            self.depth_writer.close()
        super().close()
        if self.streams:
            from core.common.five_camera_dataset import export_trajectories, validate_dataset
            self.result['trajectory_rows'] = export_trajectories(self.args.output_dir)
            files = self.result.setdefault('dataset_files', [])
            files.extend(name for name in ('trajectory.jsonl', *self.result['trajectory_rows'], 'depth.parquet') if name not in files)
            self.result['dataset_validation'] = validate_dataset(self.args.output_dir, self.result, self.recorder.frame_count, self.steps)
            from tasks.ICL038_retrieve_use_return_tool.collection_tools.collection_checks import audit_motion
            if self.args.until == 'initial':
                self.result['trajectory_quality'] = dict(passed=False, skipped=True, reason='Initial-state diagnostic contains no executed motor trajectory')
            else:
                self.result['trajectory_quality'] = audit_motion(self.args.output_dir, self.dt)

def main():
    started = time.monotonic()

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Expert interrupted by signal {signum}; preserve partial recording')
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, default=4)
    parser.add_argument('--seed', type=int, default=38000)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--until', choices=('initial', 'drawer', 'pickup', 'wipe', 'complete'), default='complete')
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--layout-variant', choices=('nominal', 'cabinet_left', 'cabinet_right'), default='nominal')
    parser.add_argument('--layout-jitter', action='store_true')
    args = parser.parse_args()
    from tasks.ICL038_retrieve_use_return_tool.collection_tools.layout_variation import configure
    configure(args.seed, args.layout_variant, args.layout_jitter)
    args.expert = True
    args.planning_check = False
    args.motion_only = False
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sources = {}
    for source in sorted((ROOT / 'collection_tools').glob('*.py')):
        dest = args.output_dir / 'source_snapshot' / source.name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(source.read_bytes())
        sources[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    result = dict(task='ICL038', success=False, passed=False, expert_data_eligible=False, full_robot_sequence_tested=False, seed=args.seed, until=args.until, test_type='robot_expert' if args.until == 'complete' else 'robot_expert_partial_diagnostic', source_sha256=sources, dataset_schema_version='shared_five_camera_three_trajectory_depth_parquet_v1')
    app = episode = None
    try:
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import launch_official_app
        selection = resolve_gpu_selection(args.render_gpu, graphics_order='kit_pci')
        result['gpu_selection'] = selection
        app = launch_official_app(REPO, args.render_gpu, gpu_selection=selection, isolate_cuda=True, extra_kit_args='--/validate/p2p/enabled=false')
        args.cuda_gpu = selection['cuda_gpu']
        with robot_contact_reports():
            episode = Episode(args, app, result)
        episode.run()
    except BaseException:
        result['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if episode is not None:
            try:
                episode.close()
            except BaseException:
                result['cleanup_error'] = traceback.format_exc()
                traceback.print_exc()
        result['wall_time_before_finalization_s'] = time.monotonic() - started
        calls = args.output_dir / 'curobo_planner_calls.jsonl'
        if calls.is_file():
            result['curobo_planning_wall_time_s'] = sum((_public_loads(line).get('elapsed_s', 0.0) for line in calls.read_text().splitlines()))
        from tasks.ICL038_retrieve_use_return_tool.collection_tools.collection_checks import require_admissible
        try:
            require_admissible(result, args.output_dir)
            result['expert_data_eligible'] = True
        except (ValueError, OSError) as exc:
            result['expert_data_eligible'] = False
            result['admission_failure'] = str(exc)
        result['passed'] = result['expert_data_eligible']
        save_json(args.output_dir / 'result.json', result)
        print('[ICL038 EXPERT RESULT]', json.dumps(dict(passed=result['passed'], output_dir=str(args.output_dir), last_phase=result.get('last_phase'), error=result.get('traceback'), cleanup_error=result.get('cleanup_error'))), flush=True)
        if app is not None:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0 if result['passed'] else 1)
    return 0 if result['passed'] else 1
if __name__ == '__main__':
    raise SystemExit(main())
