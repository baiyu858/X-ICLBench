"""Collect one human-linked native RoboDojo wipe episode."""
from xiclbench.paths import expand_path
import argparse
import copy
import faulthandler
import hashlib
import json
import os
import shutil
from pathlib import Path
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from collection_config import CLOTH_CATEGORY, CLOTH_USD, EDITION, LAYOUTS, PROFILE, REFERENCE_EDITION, motion_reference, restore_cloth_layout
ROOT = Path(__file__).resolve().parents[2]
REPO = Path(expand_path('${ROBODOJO_SOURCE_ROOT}'))
ASSETS = ROOT / 'assets/objects'
TABLE_Z = 0.765
ANCHOR = np.array([0.0, -0.13])

def dump(path, data):
    staged = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    staged.write_text(json.dumps(data, indent=2) + '\n')
    staged.replace(path)

def args_for_run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--session', type=int, required=True, choices=range(75))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--asset-only', action='store_true')
    parser.add_argument('--arm', type=int, choices=(0, 1))
    parser.add_argument('--flip', action='store_true')
    parser.add_argument('--grasp-style', choices=('auto', 'oblique'), default='auto')
    parser.add_argument('--offset', type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument('--preload', type=float, default=0.00032)
    parser.add_argument('--cloth-offset', type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument('--cloth-yaw-offset-deg', type=float, default=0.0)
    parser.add_argument('--layout-scale', type=float, default=1.0)
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    if np.linalg.norm(args.offset) > 0.06:
        parser.error('Layout translation exceeds 6 cm')
    if np.linalg.norm(args.cloth_offset) > 0.08:
        parser.error('Cloth-only adjustment exceeds 8 cm')
    if abs(args.cloth_yaw_offset_deg) > 35.0:
        parser.error('Cloth-only rotation exceeds 35 degrees')
    if not 0.77 <= args.layout_scale <= 1.0:
        parser.error('Layout scale must be within [0.77, 1]')
    return args

def layout_for(args, human):
    if args.replay:
        return restore_cloth_layout(json.loads((args.replay / 'source_layout.json').read_text()))
    offset = ANCHOR + args.offset
    xy = (np.asarray(human['cloth_center_m']) * args.layout_scale + offset + args.cloth_offset).tolist()
    dimensions = human['cloth_dimensions_m']
    heading = float(human['cloth_yaw_rad']) + np.deg2rad(args.cloth_yaw_offset_deg)
    orientation = np.roll(Rotation.from_euler('z', heading).as_quat(), 1).tolist()
    scale = [dimensions[0] / 0.21, dimensions[1] / 0.17, 1.0]
    instance = dict(category=CLOTH_CATEGORY, category_idx=0, label='cloth', default_pos=[*xy, TABLE_Z + 0.001], default_ori=orientation, qpos=orientation, relative_plane='Table', rotate_rand=False, xlim=[xy[0]] * 2, ylim=[xy[1]] * 2, scale=scale, margin=0.0, physics={'mass': 0.046, 'static_friction': 0.62, 'dynamic_friction': 0.48, 'size': [*dimensions, 0.034], 'type': 'rigid'}, visual={})
    polygons = [(np.array(polygon) * args.layout_scale + offset).tolist() for polygon in human['mark_polygons_m']]
    original_points = np.concatenate(human['mark_polygons_m'])
    points = np.concatenate(polygons)
    max_displacement = float(max(np.linalg.norm(points - (original_points + ANCHOR), axis=1).max(), np.linalg.norm(np.asarray(xy) - (np.asarray(human['cloth_center_m']) + ANCHOR))))
    if max_displacement > 0.1551:
        raise ValueError('Layout landmark adjustment exceeds 15.5 cm')
    return {'Rigid': {CLOTH_CATEGORY: [instance]}, '_icl024': {'profile': PROFILE, 'seed': human['seed'], 'source_id': human['source_id'], 'source_stream': human['source_stream'], 'source_layout': human, 'layout_translation_m': list(args.offset), 'table_anchor_xy_m': ANCHOR.tolist(), 'layout_scale': args.layout_scale, 'cloth_translation_m': list(args.cloth_offset), 'cloth_yaw_offset_deg': args.cloth_yaw_offset_deg, 'max_landmark_displacement_m': max_displacement, 'edition': EDITION, 'preload_m': args.preload, 'mark_polygons_world_m': polygons}}

def run(args, app, gpu, human, layout, result):
    import carb
    from env.environment.task_env import TaskEnv
    from env.robot_manager.control_manager import MetaControl
    from omegaconf import OmegaConf
    from pxr import Gf, PhysxSchema, Sdf, UsdPhysics
    from shared_runtime.fast30 import retime_path
    from shared_runtime.curobo_planning import quaternion
    from shared_runtime.lerobot_storage import DepthParquetWriter
    from shared_runtime.native_curobo import NativeCuroboBackend
    from shared_runtime.native_recording import NativeRecording
    from shared_runtime.native_x5 import NativeJointView, NativeX5Arm, numpy_value
    from shared_runtime.official_environment import load_official_config
    from shared_runtime.official_scene import create_official_scene
    from shared_runtime.x5_grasp_geometry import load_x5_gripper
    from shared_runtime.asset_paths import asset_root
    from task_packages.ICL038_retrieve_use_return_tool.tools.expert_support import robot_contact_reports
    from marks import MarkCoverage
    from contact import ClothContacts

    class WipeTask(TaskEnv):

        def run_reward(self):
            return None

        def gen_instruction(self, env_idx):
            return ['Use the cloth to wipe completely over the marked dirty region.']

    class WipePlanError(RuntimeError):
        pass

    class ApproachNotReachable(WipePlanError):
        pass

    class WipeBackend(NativeCuroboBackend):

        def exclude_obstacle(self, name, carried, phase):
            return name == carried or (name == 'cloth' and phase in {'grasp_approach_close', 'grasp_descend', 'place_retreat'})

        def plan_pose(self, index, current, position, orientation, phase, carried=None):
            try:
                path = super().plan_pose(index, current, position, orientation, phase, carried)
                if carried and np.max(np.ptp(path, axis=0)) > np.pi:
                    raise WipePlanError(f'{phase}: cuRobo path winds a joint while holding the cloth')
                return path
            except RuntimeError as pose_error:
                if not isinstance(pose_error, WipePlanError) and 'pose planning failed' not in str(pose_error):
                    raise
                arm = self.env.arms[index]
                try:
                    goal = arm.kine.solve(position, orientation, current)
                except RuntimeError as ik_error:
                    raise pose_error from ik_error
                self.refresh(index, carried, phase)
                solution = self.planner.plan_joint(current, goal)
                row = dict(arm=index, phase=phase, plan_type='urdf_ik_then_native_curobo_joint', start_joints_rad=current.tolist(), goal_joints_rad=goal.tolist(), goal_pose_wxyz=np.asarray(position).tolist() + quaternion(orientation), status=solution.get('status'), carried_object=carried, diagnostics=solution.get('diagnostics'))
                with (self.env.args.output_dir / 'curobo_planner_calls.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                if solution.get('status') != 'Success':
                    raise pose_error
                path = np.asarray(solution['position'], dtype=float)
                if path.ndim != 2 or path.shape[1] != 6 or len(path) == 0 or (not np.isfinite(path).all()) or (np.max(np.abs(path[0] - current)) > 0.03):
                    raise RuntimeError(f'{phase}: invalid native cuRobo joint trajectory for IK goal')
                if carried and np.max(np.ptp(path, axis=0)) > np.pi:
                    raise pose_error
                with (self.env.args.output_dir / 'curobo_nominal_paths.jsonl').open('a') as stream:
                    stream.write(json.dumps({'arm': index, 'phase': phase, 'positions_rad': path.tolist()}) + '\n')
                return path

    class Episode(NativeRecording):

        def __init__(self, env, config, visuals):
            self.args = argparse.Namespace(output_dir=args.output)
            self.result, self.repo, self.native_env = (result, REPO, env)
            self.stage = env.scene_manager.stage
            self.manager = env.robot_manager
            self.configs = OmegaConf.to_container(config.robot.robots, resolve=True)
            self.robots = [NativeJointView(key) for key in self.manager.robot_key]
            self.pending_controls = {}
            self.step_count = self.frame_count = 0
            self.stream = self.recorder = self.depth_writer = self.video_index = None
            self.physics_dt = float(config.sim.dt)
            objects = env.scene_manager.get_objects(env_ids=[0], object_type='rigid')
            cloth, = objects.values()
            self.native_objects = {'cloth': cloth}
            self.path = cloth.prim_path
            self.arms = [NativeX5Arm(self, i) for i in range(2)]
            self.table_path = visuals['table_path']
            self.mark = MarkCoverage(self.stage, layout['_icl024']['mark_polygons_world_m'], TABLE_Z)
            scale = np.asarray(layout['Rigid'][CLOTH_CATEGORY][0]['scale'])
            self.grasp_arm = None
            self.grasp_count = 0
            self.wipe_arms = set()
            cloth_material = PhysxSchema.PhysxMaterialAPI(self.stage.GetPrimAtPath(cloth.physics_material_path))
            if float(cloth_material.GetCompliantContactStiffnessAttr().Get()) != 2400.0:
                raise RuntimeError('Compliant cloth material did not initialize')
            self.half_size = np.asarray([0.199, 0.159]) * scale[:2] / 2
            self.gripper = load_x5_gripper(asset_root(REPO) / 'Robots/x5/X5A.urdf')
            self.wipe = self.held = False
            self.force = self.peak_force = 0.0
            self.samples_in_contact = 0
            self.high_force_steps = 0
            self.previous_wipe_xy = None
            self.commands = None
            self.contacts = ClothContacts(self.stage, self.path, self.table_path, self.arms, self.physics_dt, args.output)
            self.backend = None
            result.update(physics_dt_s=self.physics_dt, scene=visuals, force_guard={'peak_limit_n': 35.0, 'sustained_limit_n': 20.0, 'sustained_steps': 3}, initial_mark_cells=self.mark.remaining(), cloth_model='original static folded cloth mesh with the validated compliant contact proxy', cloth_mesh_updates=0, edition=EDITION, cloth_contact_stiffness_n_per_m=2400.0, cloth_contact_damping_n_s_per_m=8.0)

        def cloth_pose(self):
            p, q = self.native_objects['cloth'].get_world_pose()
            return (numpy_value(p).reshape(3), Rotation.from_quat(np.roll(numpy_value(q).reshape(4), -1)).as_matrix())

        def state(self, label):
            p, r = self.cloth_pose()
            return {'position_m': p.tolist(), 'quaternion_wxyz': quaternion(r)}

        def open_recording(self):
            super().open_recording()
            self.depth_writer.close()
            self.depth_writer = DepthParquetWriter(args.output / 'depth.parquet', buffer_frames_per_camera=8, compression_level=5)
            self.commands = (args.output / 'commands.jsonl').open('w')
            if not args.no_video:
                from shared_runtime import tiled_video_capture
                recorder_type = tiled_video_capture.RGBVideoRecorder

                class BoundedVideoRecorder(recorder_type):

                    def __init__(self, *a, **kw):
                        super().__init__(*a, **kw)
                        from video_spool import DirectVideoWriter, VideoSpool
                        writer = DirectVideoWriter if PROFILE == 'hard' else VideoSpool
                        self._imageio = SimpleNamespace(get_writer=writer)
                initial_step = self.native_env.sim_step
                self.native_env.sim_step = lambda *a, **k: None
                try:
                    with patch.object(tiled_video_capture, 'RGBVideoRecorder', BoundedVideoRecorder):
                        self.setup_video()
                finally:
                    self.native_env.sim_step = initial_step

        def close_recording(self):
            if args.no_video or self.recorder is None:
                return super().close_recording()
            from shared_runtime.five_camera_dataset import export_trajectories
            errors = []
            for name in ('stream', 'video_index', 'depth_writer', 'recorder'):
                item = getattr(self, name, None)
                if item is None:
                    continue
                try:
                    item.close()
                except Exception as exc:
                    errors.append(f'{name}: {exc}')
            if self.stream is not None:
                self.result['trajectory_export'] = export_trajectories(args.output)
            if errors:
                raise RuntimeError('; '.join(errors))
            self.result['capture_pending_encoding'] = True

        def step(self):
            control = copy.deepcopy(self.pending_controls)
            self.contacts.begin_step(self.step_count + 1)
            self.native_env.step([MetaControl(control)])
            self.native_env.sim_step(render=False)
            self.step_count += 1
            if self.wipe:
                self.force = self.contacts.table_force()
                self.peak_force = max(self.peak_force, self.force)
                self.high_force_steps = self.high_force_steps + 1 if self.force > 20.0 else 0
                if self.force > 35.0 or self.high_force_steps >= 3:
                    raise RuntimeError(f'Excessive cloth/table force: {self.force:.2f} N for {self.high_force_steps} consecutive samples above 20 N')
                p, r = self.cloth_pose()
                moving = self.previous_wipe_xy is not None and np.linalg.norm(p[:2] - self.previous_wipe_xy) >= 2e-05
                if moving and self.force >= 0.06:
                    self.mark.update(p, r, self.half_size, self.force)
                    self.samples_in_contact += 1
                    self.wipe_arms.add(self.grasp_arm)
                self.previous_wipe_xy = p[:2].copy()
            else:
                self.previous_wipe_xy = None
                self.high_force_steps = 0
            self.commands.write(json.dumps({'control': control, 'wipe': self.wipe, 'phase': [arm.phase for arm in self.arms]}) + '\n')
            if self.held and self.contacts.inactive_force(self.grasp_arm) > 0.1:
                raise RuntimeError('Cloth collided with the parked arm')
            self.capture_after_step()

        def wait(self, duration):
            for _ in range(round(duration / self.physics_dt)):
                self.step()

        def plan(self, arm, p, r, phase, carried=None, current=None):
            q = arm.robot.get_joint_positions()[arm.arm] if current is None else current
            try:
                path = self.backend.plan_pose(arm.index, q, p, r, phase, carried)
                if self.held and phase in {'wipe_hover', 'wipe_transition', 'place_hover'}:
                    indices = np.linspace(0, len(path) - 1, min(len(path), 45), dtype=int)
                    local_p, local_r = self.held_transform
                    obstacles = [item for item in result['native_collision_proxies'][str(arm.index)].values() if item['object'].startswith('other_arm/')]
                    lower = np.stack([item['world_low_m'] for item in obstacles])
                    upper = np.stack([item['world_high_m'] for item in obstacles])
                    obstacle_centers = (lower + upper) / 2
                    obstacle_half = (upper - lower) / 2
                    pad_half = np.r_[self.half_size, 0.0035]
                    for index in indices:
                        transform = arm.kine.fk(path[index])
                        body = transform[:3, :3] @ local_r
                        center = transform[:3, 3] + transform[:3, :3] @ local_p + body[:, 2] * pad_half[2]
                        half_world = np.abs(body) @ pad_half
                        if center[2] - half_world[2] < TABLE_Z + 0.001:
                            raise WipePlanError(f'{phase}: carried cloth path intersects the table')
                        delta = obstacle_centers - center
                        possible = np.all(np.abs(delta) < obstacle_half + half_world, axis=1)
                        if np.any(possible) and np.any(np.all(np.abs(delta[possible] @ body) < obstacle_half[possible] @ np.abs(body) + pad_half, axis=1)):
                            raise WipePlanError(f'{phase}: carried cloth path intersects the parked arm')
                return path
            except RuntimeError as error:
                raise WipePlanError(str(error)) from error

        def move(self, arm, p, r, phase, seconds=0.36, carried=None, *, stop_force=None, path=None):
            arm.phase = phase
            print(f'{phase}: arm={arm.index}, goal={np.round(p, 4)}', flush=True)
            if path is None:
                path = self.plan(arm, p, r, phase, carried)
            grip = self.grip
            indices = np.linspace(0, len(path) - 1, min(len(path), 31), dtype=int)
            try:
                for joints in path[indices]:
                    transform = arm.kine.fk(joints)
                    self.gripper.check_pose(transform[:3, 3], transform[:3, :3], grip, [], table_z=TABLE_Z, clearance_m=0.0002)
            except RuntimeError as error:
                raise WipePlanError(f'{phase}: {error}') from error
            timed = retime_path(path, seconds, self.physics_dt, carrying=bool(carried), contact=self.wipe, velocity_limit=3.4 if self.wipe else 4.8, acceleration_limit=100.0 if self.wipe else 140.0)
            start = self.step_count
            for target in timed:
                arm.command(target, grip)
                self.step()
                if stop_force is not None and self.force >= stop_force:
                    return True
            for _ in range(18):
                if np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - timed[-1])) <= 0.027:
                    break
                self.step()
                if stop_force is not None and self.force >= stop_force:
                    return True
            duration = (self.step_count - start) * self.physics_dt
            actual, orientation = arm.pose()
            position_error = float(np.linalg.norm(actual - p))
            angle_error = float(Rotation.from_matrix(r @ orientation.T).magnitude())
            result.setdefault('moves', []).append({'phase': phase, 'error_m': position_error, 'error_rad': angle_error, 'duration_s': duration})
            position_limit, angle_limit = (0.015, 0.14) if phase == 'wipe_hover' else (0.012, 0.1)
            if position_error > position_limit or angle_error > angle_limit:
                raise RuntimeError(f'{phase} motor tracking error: {position_error:.4f} m, {angle_error:.3f} rad')

        def attach(self, arm, local_p, local_r, *, replaying=False):
            if self.grasp_count:
                raise RuntimeError('Single-gripper edition permits one grasp per episode')
            self.grasp_count += 1
            self.grasp_arm = arm.index
            self.held_transform = (local_p.copy(), local_r.copy())
            joint = UsdPhysics.FixedJoint.Define(self.stage, '/World/ICL024/ClothGrasp')
            joint.CreateJointEnabledAttr(False)
            joint.CreateExcludeFromArticulationAttr(True)
            joint.CreateBody0Rel().SetTargets([Sdf.Path(arm.root_path + '/link6')])
            joint.CreateBody1Rel().SetTargets([Sdf.Path(self.path)])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*local_p))
            w, x, y, z = quaternion(local_r)
            joint.CreateLocalRot0Attr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
            joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0)))
            joint.GetJointEnabledAttr().Set(True)
            self.held = True
            arm.target = 'cloth'
            if not replaying:
                self.commands.write(json.dumps({'attach': arm.index, 'relative_p': local_p.tolist(), 'relative_r': local_r.tolist()}) + '\n')

        def pinch(self, arm):
            arm.phase = 'pinch'
            q = arm.robot.get_joint_positions()[arm.arm]
            consecutive = 0
            for grip in np.r_[np.linspace(self.grip, 0.0, round(0.33 / self.physics_dt)), np.zeros(round(0.11 / self.physics_dt))]:
                arm.command(q, float(grip))
                self.step()
                forces = self.contacts.finger_forces(arm.index)
                consecutive = consecutive + 1 if min(forces) >= 0.025 else 0
                if consecutive >= 6:
                    self.grip = float(grip)
                    result['grasp'] = {'arm': arm.index, 'force_n': forces, 'stable_steps': consecutive, 'grip_m': self.grip}
                    return True
            q = arm.robot.get_joint_positions()[arm.arm]
            arm.command(q, 0.044)
            self.wait(0.085)
            result.setdefault('pinch_misses', []).append(forces)
            return False

        def gripper_orientation(self, cloth_rotation, flip=False):
            y = cloth_rotation[:2, 1].copy()
            y /= np.linalg.norm(y)
            closing_axis = np.r_[y, 0.0] * (-1.0 if flip else 1.0)
            approach_axis = np.array([0.0, 0.0, -1.0])
            return np.column_stack((approach_axis, closing_axis, np.cross(approach_axis, closing_axis)))

        def grasp(self, arm, flip=False):
            self.grip = 0.044
            p, r = self.cloth_pose()
            pinch_point = np.r_[p[:2], TABLE_Z + 0.025]
            ridge = r[:2, 0]
            inward = arm.kine.base[:2, 3] - p[:2]
            cloth_distance = np.linalg.norm(inward)
            if cloth_distance > 0.545:
                waypoint = np.array([arm.kine.base[0, 3] * 0.62, -0.205, TABLE_Z + 0.236])
                for invert in (flip, not flip):
                    try:
                        self.move(arm, waypoint, self.gripper_orientation(r, invert), 'grasp_staging', 0.35)
                        break
                    except WipePlanError:
                        continue
            ridge_limit = min(0.084, 0.157 / 0.199 * self.half_size[0] - 0.007)
            grip_shift = ridge * np.clip(np.dot(ridge, inward), -ridge_limit, ridge_limit)
            targets = [self.mark.points[s].mean(axis=0) for s in self.mark.slices]
            longest_reach = max((np.linalg.norm(xy - arm.kine.base[:2, 3]) for xy in targets))
            offsets = (np.zeros(2), grip_shift * 0.6, grip_shift)
            if cloth_distance < 0.225:
                near_end = ridge * 0.06 * (1.0 if np.dot(ridge, inward) >= 0.0 else -1.0)
                offsets = (-near_end, -near_end * 0.6, np.zeros(2), grip_shift * 0.6)
            elif longest_reach - max(self.half_size) * 0.65 > 0.44:
                if np.linalg.norm(grip_shift) < 0.033:
                    sign = 1.0 if np.dot(ridge, inward) >= 0.0 else -1.0
                    grip_shift = ridge * 0.057 * sign
                offsets = (grip_shift, grip_shift * 0.6, np.zeros(2))
            options = [(offset, height, invert, 0.0, None) for offset in offsets for height in (0.055, 0.036, 0.023) for invert in (flip, not flip)]
            tilts = (-15.0, 15.0, -22.0, 22.0)
            if cloth_distance > 0.49:
                options.extend(((grip_shift, 0.036, invert, tilt, yaw) for tilt, yaw in ((25.0, 0.0), (35.0, 0.0), (43.0, 0.0), (35.0, -30.0), (35.0, 30.0), (42.0, -24.0), (42.0, 24.0)) for invert in (flip, not flip)))
                tilts += (-30.0, 30.0, -40.0, 40.0)
            elif 0.001 < cloth_distance < 0.225:
                options.extend(((offsets[0], 0.036, invert, tilt, 0.0) for tilt in (-18.0, -28.0) for invert in (flip, not flip)))
            options.extend(((grip_shift, 0.036, invert, tilt, None) for tilt in tilts for invert in (flip, not flip)))
            if args.grasp_style == 'oblique' and cloth_distance > 0.001:
                options = [(offset, 0.036, invert, tilt, yaw) for offset in offsets[:2] for tilt, yaw in ((23.0, 0.0), (30.0, 0.0), (27.0, -25.0), (27.0, 25.0)) for invert in (flip, not flip)] + options
            candidates = [(*option, rise) for option in options for rise in ((0.007, 0.012, 0.0) if option[4] is not None else (0.0,))]
            for index, (offset, height, invert, tilt, radial_yaw, rise) in enumerate(candidates):
                vertical = self.gripper_orientation(r, invert)
                if radial_yaw is None:
                    axis = vertical[:, 1]
                else:
                    approach_xy = Rotation.from_euler('z', radial_yaw, degrees=True).apply(np.r_[-inward / cloth_distance, 0.0])
                    axis = np.cross(vertical[:, 0], approach_xy)
                orientation_offset = Rotation.from_rotvec(axis * np.deg2rad(tilt)).as_matrix()
                rot = orientation_offset @ vertical
                tool_axis = rot[:, 0]
                grasp_point = pinch_point + np.r_[offset, rise] - 0.149 * tool_axis
                try:
                    approach = grasp_point - height * tool_axis
                    phase = 'grasp_approach_close' if radial_yaw is not None else 'grasp_approach'
                    route = self.plan(arm, approach, rot, phase)
                    descend = self.plan(arm, grasp_point, rot, 'grasp_descend', current=route[-1])
                    self.move(arm, approach, rot, phase, path=route)
                    current = arm.robot.get_joint_positions()[arm.arm]
                    self.move(arm, grasp_point, rot, 'grasp_descend', 0.32, path=descend if np.max(np.abs(current - descend[0])) <= 0.003 else None)
                    settled_p, settled_r = self.cloth_pose()
                    if np.linalg.norm(settled_p[:2] - p[:2]) > 0.018 or Rotation.from_matrix(settled_r @ r.T).magnitude() > 0.24:
                        raise RuntimeError('Grasp approach displaced the cloth before closing')
                    if not self.pinch(arm):
                        raise WipePlanError('No bilateral measured cloth grasp at the candidate position')
                    result.setdefault('grasp_choices', []).append({'arm': arm.index, 'tilt_deg': tilt, 'radial_yaw_deg': radial_yaw, 'fingertip_offset_m': offset.tolist(), 'pinch_rise_m': rise})
                    break
                except WipePlanError as error:
                    result.setdefault('grasp_attempt_errors', []).append(str(error).split(';')[0])
                    if index == len(candidates) - 1:
                        raise ApproachNotReachable(str(error)) from error
            hand_p, hand_r = arm.pose()
            cloth_p, cloth_r = self.cloth_pose()
            local_p = hand_r.T @ (cloth_p - hand_p)
            local_r = hand_r.T @ cloth_r
            self.attach(arm, local_p, local_r)
            toward = arm.kine.base[:2, 3] - hand_p[:2]
            toward *= 0.03 / max(0.03, np.linalg.norm(toward))
            lift_options = (np.array([0.0, 0.0, 0.065]), np.array([0.0, 0.0, 0.046]), np.r_[toward, 0.051])
            for index, delta in enumerate(lift_options):
                try:
                    self.move(arm, hand_p + delta, rot, 'cloth_lift', 0.34, 'cloth')
                    break
                except WipePlanError:
                    if index == len(lift_options) - 1:
                        raise
            if self.cloth_pose()[0][2] < TABLE_Z + 0.035:
                raise RuntimeError('Cloth did not physically lift')
            return (rot, local_p, local_r)

        def put_down(self, arm, point, rot, local_p):
            options = ((0.045, 0.0), (0.033, 25.0), (0.033, -25.0), (0.028, 55.0))
            for index, (height, yaw) in enumerate(options):
                placement = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ rot
                correction = placement @ local_p
                above = np.r_[point, TABLE_Z + height] - correction
                support = np.r_[point, TABLE_Z + 0.001] - correction
                try:
                    route = self.plan(arm, above, placement, 'place_hover', 'cloth')
                    self.plan(arm, support, placement, 'place_descend', 'cloth', current=route[-1])
                    self.move(arm, above, placement, 'place_hover', 0.38, 'cloth', path=route)
                    break
                except WipePlanError:
                    if index == len(options) - 1:
                        raise
            self.move(arm, support, placement, 'place_descend', 0.34, 'cloth')
            p, _ = self.cloth_pose()
            if abs(p[2] - TABLE_Z) > 0.009:
                raise RuntimeError('Refusing to release an unsupported cloth')
            self.detach(arm)
            arm.phase = 'release'
            q = arm.robot.get_joint_positions()[arm.arm]
            for grip in np.linspace(self.grip, 0.044, round(0.105 / self.physics_dt)):
                arm.command(q, float(grip))
                self.step()
            self.grip = 0.044
            self.move(arm, above, placement, 'place_retreat', 0.29)
            path = self.plan_return(arm, above, placement)
            timed = retime_path(path, 0.44, self.physics_dt, velocity_limit=4.9, acceleration_limit=150.0)
            for target in timed:
                arm.command(target, 0.044)
                self.step()
            self.wait(0.1)
            error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - self.start_joints[arm.index])))
            if error > 0.075:
                raise RuntimeError(f'Parking joint error {error:.3f} rad')

        def plan_return(self, arm, above, orientation):
            arm.phase = 'return'
            goal = self.start_joints[arm.index]
            current = arm.robot.get_joint_positions()[arm.arm]
            try:
                return self.backend.plan_joints(arm.index, current, goal, 'return')
            except RuntimeError as initial_error:
                toward_base = arm.kine.base[:2, 3] - above[:2]
                toward_base *= 0.072 / max(0.072, np.linalg.norm(toward_base))
                alternatives = (np.array([0.0, 0.0, 0.065]), np.r_[toward_base, 0.042])
                for delta in alternatives:
                    try:
                        self.move(arm, above + delta, orientation, 'return_clearance', 0.3)
                    except WipePlanError:
                        continue
                    arm.phase = 'return'
                    current = arm.robot.get_joint_positions()[arm.arm]
                    try:
                        return self.backend.plan_joints(arm.index, current, goal, 'return')
                    except RuntimeError:
                        continue
                raise initial_error

        def detach(self, arm, replaying=False):
            joint = UsdPhysics.FixedJoint.Get(self.stage, '/World/ICL024/ClothGrasp')
            joint.GetJointEnabledAttr().Set(False)
            self.held = False
            arm.target = None
            if not replaying:
                self.commands.write(json.dumps({'detach': arm.index}) + '\n')

        def approach_mark(self, arm, center, rotation, local_p, local_rotation, pad_height, staged=False):
            baseward = arm.kine.base[:2, 3] - center
            distance = np.linalg.norm(baseward)
            baseward /= max(distance, 1e-06)
            near = np.clip(distance - 0.385, 0.0, 0.14)
            heading = np.rad2deg(np.arctan2(baseward[1], baseward[0]))
            held = rotation @ local_rotation
            original = np.rad2deg(np.arctan2(held[1, 0], held[0, 0]))
            align = (heading - original + 90.0) % 180.0 - 90.0

            def tool_reach(yaw):
                rotated = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ rotation
                return float(baseward @ (rotated @ local_p)[:2])
            if tool_reach(align + 180.0) < tool_reach(align):
                align += 180.0
            options = [(align, 0.028, near), (0.0, 0.032, near), (align, 0.03, max(0.0, near - 0.018)), (align, 0.023, near + 0.012), (-35.0, 0.03, near), (35.0, 0.03, near), (align, 0.021, near + 0.035), (align + 180.0, 0.024, near + 0.024), (align, 0.035, 0.0), (0.0, 0.035, 0.0)]
            if near > 0.025:
                options.extend(((align + yaw, 0.018, near + 0.035) for yaw in (-20.0, 20.0, -42.0, 42.0)))
            if distance < 0.33:
                options.extend(((align + yaw, 0.029, shift) for shift in (-0.038, -0.061) for yaw in (180.0, 90.0, -90.0, 0.0)))
            for index, (yaw, height, shift) in enumerate(options):
                rot = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ rotation
                body = (rot @ local_rotation)[:2, :2]
                radial_in_pad = np.abs(baseward @ body)
                margin = np.min((self.half_size - 0.022) / np.maximum(radial_in_pad, 1e-06))
                margin = max(0.0, margin)
                center_xy = center + np.clip(shift, -margin, margin) * baseward
                correction = rot @ local_p
                tangent = np.array([-baseward[1], baseward[0]])
                direction = np.r_[tangent * 0.021, 0.0]
                above = np.r_[center_xy, TABLE_Z + height] - correction
                touch = np.r_[center_xy, pad_height] - correction
                try:
                    route = self.plan(arm, above - direction, rot, 'wipe_hover', 'cloth')
                    self.plan(arm, touch - direction, rot, 'wipe_touch', 'cloth', current=route[-1])
                    self.move(arm, above - direction, rot, 'wipe_hover', 0.38, 'cloth', path=route)
                    return (rot, direction, above, touch)
                except WipePlanError:
                    if index == len(options) - 1:
                        if staged:
                            raise
                        waypoint = np.array([arm.kine.base[0, 3] * 0.64, -0.2, TABLE_Z + 0.245])
                        self.move(arm, waypoint, rotation, 'wipe_transition', 0.35, 'cloth')
                        return self.approach_mark(arm, center, rotation, local_p, local_rotation, pad_height, staged=True)

        def cover_marks(self, arm, grip_transform, indices):
            nominal, local_p, local_rotation = grip_transform
            held_rotation = nominal @ local_rotation
            held_yaw = np.arctan2(held_rotation[1, 0], held_rotation[0, 0])
            rotation = Rotation.from_euler('z', held_yaw).as_matrix() @ local_rotation.T
            for sweep in range(3 if PROFILE == 'hard' else 2):
                order = [(idx, self.mark.points[s][self.mark.active[s]].mean(axis=0)) for idx, s in enumerate(self.mark.slices) if idx in indices and self.mark.active[s].any()]
                current = self.cloth_pose()[0][:2]
                while order:
                    pos = int(np.argmin([np.linalg.norm(c - current) for idx, c in order]))
                    index, target = order.pop(pos)
                    if not self.mark.active[self.mark.slices[index]].any():
                        continue
                    center = target
                    pad_height = TABLE_Z - args.preload - min(sweep, 1) * 0.0003
                    rot, direction, above, touch = self.approach_mark(arm, center, rotation, local_p, local_rotation, pad_height)
                    self.wipe = True
                    touched = self.move(arm, touch - direction, rot, 'wipe_touch', 0.4, 'cloth', stop_force=3.5)
                    if touched:
                        cloth_z = float(self.cloth_pose()[0][2])
                        touch = touch.copy()
                        touch[2] += np.clip(cloth_z - pad_height - 0.0001, -0.0003, 0.0015)
                    for index, fraction in enumerate((1.0, 0.45, 0.0)):
                        try:
                            self.move(arm, touch + direction * fraction, rot, 'wipe_sweep', 0.33, 'cloth')
                            break
                        except WipePlanError:
                            if index == 2:
                                raise
                    self.wipe = False
                    self.retreat_from_wipe(arm, above + direction * fraction, rot)
                    current = center
                if all((not self.mark.active[self.mark.slices[i]].any() for i in indices)):
                    break

        def retreat_from_wipe(self, arm, position, orientation):
            baseward = arm.kine.base[:2, 3] - position[:2]
            baseward *= 0.036 / max(0.036, np.linalg.norm(baseward))
            options = (position, position + np.r_[baseward, -0.005], position + np.r_[baseward * 0.5, -0.016])
            for index, goal in enumerate(options):
                try:
                    self.move(arm, goal, orientation, 'wipe_lift', 0.32, 'cloth')
                    return
                except WipePlanError:
                    if index == len(options) - 1:
                        raise

        def execute(self):
            self.grip = 0.044
            self.wait(0.12)
            cloth_xy = self.cloth_pose()[0][:2]
            self.start_joints = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in self.arms]
            bases = np.stack([arm.kine.base[:2, 3] for arm in self.arms])
            marks = np.stack([self.mark.points[s].mean(axis=0) for s in self.mark.slices])
            mark_distances = np.linalg.norm(marks[:, None, :] - bases[None, :, :], axis=-1)
            cloth_distances = np.linalg.norm(bases - cloth_xy, axis=-1)
            score = np.maximum(cloth_distances - 0.037, mark_distances.max(axis=0) - max(self.half_size) * 0.76)
            order = [args.arm] if args.arm is not None else np.argsort(score).tolist()
            self.backend = WipeBackend(self)
            for index, side in enumerate(order):
                arm = self.arms[side]
                start = self.step_count
                try:
                    grip_transform = self.grasp(arm, args.flip)
                    break
                except ApproachNotReachable:
                    if index == len(order) - 1 or self.step_count != start:
                        raise
            result['mark_arm_assignment'] = {'arm': arm.index, 'marks': list(range(len(marks)))}
            self.cover_marks(arm, grip_transform, range(len(marks)))
            if any(self.mark.remaining()):
                raise RuntimeError(f'Selected arm left uncovered marks: {self.mark.remaining()}')
            point = np.array([-0.095 if arm.index == 0 else 0.095, -0.19])
            self.put_down(arm, point, *grip_transform[:2])

        def replay(self):
            for line in (args.replay / 'commands.jsonl').open():
                command = json.loads(line)
                if 'attach' in command:
                    self.attach(self.arms[command['attach']], np.array(command['relative_p']), np.array(command['relative_r']), replaying=True)
                    continue
                if 'detach' in command:
                    self.detach(self.arms[command['detach']], replaying=True)
                    continue
                self.wipe = command['wipe']
                for arm, phase in zip(self.arms, command['phase']):
                    arm.phase = phase
                    robot = arm.native_robot
                    arm_data = command['control'][self.manager.process_name(robot.arm_name)]
                    grip_data = command['control'][self.manager.process_name(robot.gripper_name)]
                    arm.command(arm_data['position'], grip_data['position'][0])
                self.step()
    cfg = load_official_config(REPO, 'sweep_blocks', gpu, human['seed'], capture_depth=not args.no_video)
    cfg.task_env = OmegaConf.create({})
    if args.replay:
        for robot in cfg.robot.robots:
            robot.need_planner = False
    settings = carb.settings.get_settings()
    settings.set_bool('/physics/updateToUsd', True)
    settings.set_bool('/physics/disableContactProcessing', False)
    import env.scene_manager.layout_manager as loader
    from env.scene_manager.objects.rigid import RigidObject
    initialize_rigid = RigidObject._setup_physics

    def initialize_compliant_cloth(obj):
        initialize_rigid(obj)
        if obj.instance_config.get('label') == 'cloth':
            material = obj.stage.GetPrimAtPath(obj.physics_material_path)
            physics = PhysxSchema.PhysxMaterialAPI.Apply(material)
            physics.CreateCompliantContactStiffnessAttr(2400.0)
            physics.CreateCompliantContactDampingAttr(8.0)
    original = loader.OBJECTS_PATH
    loader.OBJECTS_PATH = str(ASSETS)
    env = episode = None
    try:
        with robot_contact_reports(), patch.object(RigidObject, '_setup_physics', initialize_compliant_cloth):
            env, cfg, visuals = create_official_scene(REPO, 'sweep_blocks', gpu, human['seed'], app, {k: v for k, v in layout.items() if k != '_icl024'}, native_config=cfg, task_factory=WipeTask, capture_depth=not args.no_video)
        from isaacsim.core.api import SimulationContext
        SimulationContext.instance().get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        settings.set_bool('/physics/disableContactProcessing', False)
        if settings.get('/physics/disableContactProcessing'):
            raise RuntimeError('PhysX contact reporting is disabled')
        print('Native wipe scene initialized', flush=True)
        if PROFILE == 'hard' and (not args.no_video):
            from hard_wipe_scene import apply_human_hard
            result['hard_scene'] = apply_human_hard(env, args, layout, TABLE_Z)
        episode = Episode(env, cfg, visuals)
        episode.open_recording()
        if args.replay:
            episode.replay()
        else:
            episode.execute()
        result.update(remaining_mark_cells=episode.mark.remaining(), peak_force_n=episode.peak_force, contact_steps=episode.samples_in_contact, frames=episode.frame_count, physics_steps=episode.step_count)
        result.update(grasp_count=episode.grasp_count, grasp_arm=episode.grasp_arm, wipe_arms=sorted(episode.wipe_arms), duration_s=episode.step_count * episode.physics_dt)
        if episode.grasp_count != 1 or episode.wipe_arms != {episode.grasp_arm} or episode.held:
            raise RuntimeError('Expected one gripper for all wipes and a final release')
        if any(episode.mark.remaining()) or episode.samples_in_contact == 0:
            raise RuntimeError(f'Marks remain after wipe: {episode.mark.remaining()}')
        result['physics_pass'] = True
    finally:
        loader.OBJECTS_PATH = original
        try:
            if episode is not None:
                result.update(remaining_mark_cells=episode.mark.remaining(), peak_force_n=episode.peak_force, contact_steps=episode.samples_in_contact)
                if episode.commands is not None:
                    episode.commands.close()
                active_failure = sys.exc_info()[0] is not None
                try:
                    episode.close_recording()
                except Exception as recording_error:
                    if not active_failure:
                        raise
                    result['recording_cleanup_error'] = str(recording_error)
                finally:
                    episode.contacts.close()
                if result.get('physics_pass') and (not active_failure):
                    if args.replay:
                        for filename in ('commands.jsonl', 'curobo_planner_calls.jsonl', 'curobo_nominal_paths.jsonl', 'curobo_scene_snapshots.jsonl'):
                            source_file = args.replay / filename
                            if source_file.is_file():
                                shutil.copyfile(source_file, args.output / filename)
                        result['replayed_from'] = str(args.replay)
                    result['passed'] = True
                    dump(args.output / 'result.json', result)
        finally:
            if env is not None:
                env.close()

def run_one(args, app, selection):
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'passed': False, 'session': args.session, 'gpu': selection, 'requested_layout': dict(arm=args.arm, scale=args.layout_scale, offset=list(args.offset), cloth_offset=list(args.cloth_offset), cloth_yaw_offset_deg=args.cloth_yaw_offset_deg, grasp_style=args.grasp_style)}
    try:
        asset = CLOTH_USD
        if args.asset_only:
            result['passed'] = asset.is_file()
            return result['passed']
        source = LAYOUTS / f'session_{args.session:03d}.json'
        human = json.loads(source.read_text())
        layout = layout_for(args, human)
        saved = args.output / 'source_layout.json'
        dump(saved, layout)
        dump(args.output / 'seed.json', {'seed': human['seed'], 'profile': PROFILE, 'source_id': human['source_id']})
        result.update(source_id=human['source_id'], layout_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(), asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(), task_source_sha256={name: hashlib.sha256((ROOT / 'tools' / name).read_bytes()).hexdigest() for name in ('run_episode.py', 'contact.py', 'marks.py', 'video_spool.py')})
        if args.replay:
            prior = json.loads((args.replay / 'result.json').read_text())
            if not prior['passed'] or prior['source_id'] != result['source_id']:
                raise ValueError('Replay requires a passed plan from the same source')
            if PROFILE == 'clean' and prior['edition'] == REFERENCE_EDITION:
                if args.replay.resolve() != motion_reference(args.session).resolve():
                    raise ValueError('Prior edition must be the validated motion reference for this source')
                if hashlib.sha256((args.replay / 'source_layout.json').read_bytes()).hexdigest() != prior['layout_sha256']:
                    raise ValueError('Reference layout digest changed')
            elif prior['edition'] != EDITION or any((prior[key] != result[key] for key in ('layout_sha256', 'asset_sha256'))):
                raise ValueError('Replay layout or asset provenance mismatch')
            result['replay_attempt_from'] = str(args.replay)
        run(args, app, selection['cuda_gpu'], human, layout, result)
    except Exception as exc:
        if result.get('passed'):
            result['shutdown_error'] = str(exc)
        else:
            result.update(error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        dump(args.output / 'result.json', result)
    return result['passed']

def main():
    argv = sys.argv[1:]
    batch = len(argv) == 2 and argv[0] == '--batch'
    if batch:
        path = Path(argv[1]).resolve()
        path.relative_to(ROOT)
        jobs = [args_for_run(job) for job in json.loads(path.read_text())]
        if not jobs or len({arg.gpu for arg in jobs}) != 1 or any((arg.asset_only for arg in jobs)):
            raise ValueError('Batch jobs must share one physical GPU and collect or replay episodes')
    else:
        jobs = [args_for_run(argv)]
    gpu = jobs[0].gpu
    from gpu_selection import selection_for
    from shared_runtime import official_launch
    selection = selection_for(gpu)
    kit_args = os.environ.get('ICL024_KIT_ARGS', '')
    faulthandler.enable()
    app = official_launch.launch_official_app(REPO, gpu, gpu_selection=selection, isolate_cuda=True, isaaclab_root=REPO / 'third_party/IsaacLab', extra_kit_args=kit_args)
    print('Kit launch returned', flush=True)
    try:
        for job in jobs:
            if batch and PROFILE == 'hard' and job.replay:
                planned = job.replay / 'result.json'
                if not planned.is_file() or not json.loads(planned.read_text()).get('passed'):
                    print(f'Skipping {job.output.name}: physical plan did not pass', flush=True)
                    continue
            print(f'Starting {job.output.name}', flush=True)
            try:
                run_one(job, app, selection)
            except Exception as exc:
                if not batch or 'CUDA' in str(exc) or 'camera' in str(exc).lower() or ('schema' in str(exc).lower()) or ('Physics Simulation View' in str(exc)):
                    raise
    finally:
        app.close(wait_for_replicator=False)
if __name__ == '__main__':
    main()
