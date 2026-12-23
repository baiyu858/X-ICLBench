"""Shared lifecycle for frozen-plan, dual-arm Franka expert collection."""

from abc import ABC, abstractmethod
import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import traceback

from .frozen_case import load_case, runtime_paths


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    def encode(item):
        return item.tolist() if hasattr(item, 'tolist') else str(item)

    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=encode) + '\n')
    temporary.replace(path)


class FrankaCollector(ABC):
    """Own one episode and delegate scene, expert and acceptance to a task.

    Simulator imports happen after application startup. Task strategies receive
    this instance as their context, including the shared motion/capture methods.
    """

    supported_splits = ('clean',)
    use_fabric = True
    per_arm_home = False
    settle_frames = 60
    tracking_frames = 30
    velocity_feedforward = 0.0
    always_return_home = False
    reset_options = {'table_color': None}
    arm_sides = ('left', 'right')

    def __init__(self, args, native_root, resident_state=None):
        self.args = args
        self.native_root = Path(native_root).resolve()
        self.root = self.native_root.parent
        self.task_root = self.root.parents[1]
        self.resident_state = resident_state if resident_state is not None else {}
        self.resident_app = self.resident_state.get('RESIDENT_APP')
        self.app = self.resident_app
        self.env = None
        self.modalities = None
        self.recorders = {}
        self.callbacks = []
        self.frames = 0
        self.recording_step = 0
        self.passed = False
        self.report = {}

    @classmethod
    def cli(cls, native_root, argv=None, resident_state=None):
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument('--gpu', type=int, required=True)
        parser.add_argument('--case', type=int, required=True)
        parser.add_argument('--out', type=Path, required=True)
        parser.add_argument('--preflight', action='store_true')
        parser.add_argument('--plan', type=Path)
        parser.add_argument('--franka-config', type=Path)
        return cls(parser.parse_args(argv), native_root, resident_state).run()

    def prepare(self):
        from franka_config import DEFAULT_PATH, load_task_bundle, save_task_bundle

        default_plan = (
            'plan.json'
            if self.resident_app is not None
            else 'configs/clean_sample.json'
        )
        self.plan_path = (self.args.plan or self.root / default_plan).resolve()
        self.plan, self.row = load_case(self.plan_path, self.args.case, self.task_root)
        if self.row['split'] not in self.supported_splits:
            raise ValueError('Unsupported split for this collector: ' + self.row['split'])
        self.prepare_source()
        default_hardware = (
            self.root / 'configs/franka.yml'
            if self.resident_app is not None
            else DEFAULT_PATH.with_name('nas_collection.yml')
        )
        self.bundle = load_task_bundle(
            config_path=self.args.franka_config or default_hardware
        )
        self.common = self.bundle['common']
        if self.common['_sha256'] != self.plan['franka_config_sha256']:
            raise ValueError('Franka hardware YAML differs from the frozen plan')
        self.r = self.common['robot']
        self.fps = self.common['cameras']['fps']
        self.out = self.args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.layout = self.create_layout()
        self.validate_layout()
        save_task_bundle(self.out, self.bundle)
        atomic_json(self.out / 'layout.json', self.layout)
        atomic_json(self.out / 'source_correspondence.json', self.row)
        self.repo = runtime_paths()
        from shared_runtime.asset_paths import asset_root
        import yaml

        self.prepare_assets(asset_root(self.repo))
        self.assets = asset_root(self.repo)
        robot_assets = self.assets / 'Robots/franka'
        source = robot_assets / 'curobo_tmp.yml'
        planner = yaml.safe_load(
            source.read_text().replace(
                '${ASSETS_PATH}/Assets/Robots/franka', str(robot_assets)
            )
        )
        planner['robot_cfg']['kinematics']['asset_root_path'] = str(robot_assets)
        self.planner_path = self.out / 'franka_curobo.yml'
        self.planner_path.write_text(yaml.safe_dump(planner))
        self.report = {
            'task': self.plan['task'],
            'status': 'preflight',
            'source_episode': self.row['source_episode'],
            'episode_id': self.args.case,
            'robot_task_success': False,
            'independent_task_success': False,
            'frames': 0,
            'duration_limit_s': self.row['duration_limit_s'],
            'head_video': 'video.mp4',
        }
        self.prepare_output()
        self.save()

    def prepare_source(self):
        """Validate and resolve task-specific frozen inputs."""

    def create_layout(self):
        from franka_config import apply_native_table

        return apply_native_table(self.row['layout'], self.common)

    def validate_layout(self):
        for section in ('Rigid', 'Geometry', 'Articulation'):
            originals = {
                obj.get('label'): obj
                for group in self.row['layout'].get(section, {}).values()
                for obj in group
            }
            for group in self.layout.get(section, {}).values():
                for obj in group:
                    if obj.get('label') == 'camera_stand':
                        continue
                    original = originals[obj.get('label')]
                    if (
                        obj['default_pos'][:2] != original['default_pos'][:2]
                        or obj['default_ori'] != original['default_ori']
                        or obj.get('scale') != original.get('scale')
                    ):
                        raise ValueError('Task layout differs from its frozen source')

    def prepare_assets(self, asset_root):
        """Create a task-specific asset view when required."""

    def prepare_output(self):
        for key in ('source_duration_s', 'source_head_video'):
            if key in self.row:
                self.report[key] = self.row[key]

    def save(self):
        atomic_json(self.out / 'result.json', self.report)

    def run(self):
        self.prepare()
        if self.args.preflight:
            return 0
        os.environ.setdefault('ROBODOJO_KIT_PORTABLE_ROOT', str(self.out / 'kit'))
        self.started = time.monotonic()
        try:
            self.report['gpu_selection'] = {'index': int(self.args.gpu)}
            self.save()
            if self.app is None:
                from icl061_launch import launch_app

                self.app = launch_app(self.repo, self.args.gpu, self.out / 'kit.log')
            self.create_environment()
            self.setup_scene()
            self.start_recording()
            self.resident_state['ACTIVE_CONTEXT'] = self
            checks = self.run_expert()
            self.after_expert()
            self.return_home()
            for _ in range(self.settle_frames):
                self.tick('final_settle')
            self.finish_evidence()
            home_error = self.home_error()
            self.passed = bool(self.check_success(checks, home_error))
            self.report.update(
                status='completed' if self.passed else 'failed',
                robot_task_success=bool(checks['passed']),
                independent_task_success=self.passed,
                independent_checks=checks,
                home_joint_max_error=home_error,
                video_duration_s=self.frames / self.fps,
            )
            atomic_json(
                self.out / 'independent_validation.json',
                dict(checks, home_error=home_error, duration_s=self.frames / self.fps),
            )
        except BaseException as error:
            traceback.print_exc()
            self.passed = False
            self.report.update(
                status='failed', error=repr(error), traceback=traceback.format_exc()
            )
        finally:
            self.close()
        return 0 if self.passed else 1

    def native_task(self):
        return self.plan['native_task']

    def environment_type(self):
        native_task = self.native_task()
        original = getattr(
            importlib.import_module('task.RoboDojo.tasks.' + native_task), native_task
        )

        class ExpertEnvironment(original):
            def run_reward(self):
                return None

        return ExpertEnvironment

    def configure_task(self, config):
        """Apply task-specific configuration before scene creation."""

    def collision_scene(self, base):
        from icl061_scene import planner_table

        return planner_table(self.layout, base)

    def reset_seed(self):
        return 0

    def create_environment(self):
        from franka_config import (
            apply_native_home,
            install_native_robot_factory,
            native_camera_profile,
            physics_dt,
        )
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import (
            load_official_config,
            reset_official_environment,
            register_camera_type,
            CameraProfile,
        )
        from shared_runtime.render_sync import configure_render_sync
        from icl061_control import install_gripper_name_fix
        from asset_override import local_assets
        import carb
        from pxr import UsdGeom

        head = native_camera_profile(self.common, 'head')
        wrist_profile = native_camera_profile(self.common, 'wrist')
        config = configure_render_sync(
            load_official_config(
                self.repo,
                self.native_task(),
                0,
                0,
                camera_profile=head,
                capture_depth=True,
            )
        )
        self.cfg = config
        self.configure_task(config)
        environment = self.environment_type()
        config.sim.use_fabric = self.use_fabric
        config.sim.enable_scene_query_support = True
        config.sim.dt = physics_dt(self.common)
        config.sim.render_interval = round(1 / (physics_dt(self.common) * self.fps))
        OmegaConf.update(
            config,
            'sim.frequency_settings',
            {'/app/runLoops/main/rateLimitFrequency': self.fps},
            force_add=True,
        )
        config.robot.robots = OmegaConf.create(
            [
                {
                    'robot_type': 'arm',
                    'robot_name': 'franka',
                    'coupled': False,
                    'default_root_pos': self.r['arms'][side]['base_pos'],
                    'default_root_rot': self.r['arms'][side]['base_quat_wxyz'],
                    'need_planner': True,
                    'grasp_perfect_direction': 'top_down',
                }
                for side in self.arm_sides
            ]
        )
        config.robot.planner_override_path = str(self.planner_path)
        table = self.layout['Table']
        config.robot.support_surface_z_m = float(
            table['default_pos'][2] + table['scale'][2] / 2
        )
        from icl061_scene import planner_table

        left = self.r['arms']['left']
        config.robot.planner_scene_model = OmegaConf.create(
            planner_table(self.layout, left['base_pos'] + left['base_quat_wxyz'])
        )
        for key in ('cam_left_wrist', 'cam_right_wrist'):
            config.camera.annotator.pop(key, None)
        register_camera_type(head)
        register_camera_type(wrist_profile)
        wrist = self.common['cameras']['wrist']
        annotators = {
            'enabled': True,
            'rgb_capture': {'type': 'rgb', 'device': 'cpu'},
            'distance_to_image_plane_capture': {
                'type': 'distance_to_image_plane',
                'device': 'cpu',
            },
        }
        for index, side in enumerate(self.arm_sides):
            name = 'cam_' + side + '_wrist'
            config.camera[name] = OmegaConf.create(
                {
                    'camera': {
                        'type': wrist_profile.camera_type,
                        'mesh': 'pinhole',
                        'mount_link': f'robot{index}/' + wrist['mount_link'],
                        'pos': wrist['pos'],
                        'ori': wrist['quat_wxyz'],
                    }
                }
            )
            config.camera.annotator[name] = OmegaConf.create(annotators)
        for name, front in self.common['cameras']['front'].items():
            profile = CameraProfile(
                position=tuple(front['pos']),
                quaternion_wxyz=tuple(front['quat_wxyz']),
                resolution=tuple(front['resolution']),
                focal_length_mm=front['focal_length_mm'],
                horizontal_aperture_mm=front['horizontal_aperture_mm'],
                vertical_aperture_mm=front['vertical_aperture_mm'],
                clipping_range_m=tuple(front['clipping_range_m']),
                fps=self.fps,
                camera_name=name,
            )
            register_camera_type(profile)
            config.camera[name] = OmegaConf.create(
                {
                    'camera': {
                        'type': profile.camera_type,
                        'mesh': 'pinhole',
                        'pos': front['pos'],
                        'ori': front['quat_wxyz'],
                    }
                }
            )
            config.camera.annotator[name] = OmegaConf.create(annotators)
        config.scene.Table.scale = list(table['scale'])
        config.scene.Table.default_pos = list(table['default_pos'])
        (self.out / 'native_config_used.yml').write_text(OmegaConf.to_yaml(config))
        print(f'[{self.task_root.name}] initializing Franka expert scene', flush=True)
        carb.settings.get_settings().set_bool(
            '/physics/disableContactProcessing', False
        )
        install_native_robot_factory(self.common)
        with self.robot_manager_configuration(), local_assets(
            self.row['assets'], self.row
        ):
            self.env = environment(config, self.app)
            install_gripper_name_fix(self.env.robot_manager)
            stage = self.env.scene_manager.stage
            if not stage.GetPrimAtPath('/OmniverseKit_Persp'):
                UsdGeom.Camera.Define(stage, '/OmniverseKit_Persp')
            reset_official_environment(
                self.env,
                {
                    key: value
                    for key, value in self.layout.items()
                    if key != 'ReferenceClutter'
                },
                self.reset_seed(),
                **self.reset_options,
            )
        self.env.sim.sim.get_physics_context().set_physx_update_transformations_settings(
            update_to_usd=True
        )
        carb.settings.get_settings().set_bool(
            '/physics/disableContactProcessing', False
        )
        self.validate_environment()
        from franka_config.level_table_stand import ensure_level_head_camera_stand

        self.report['camera_stand'] = ensure_level_head_camera_stand(stage, self.common)
        self.report['camera_stand']['implementation_sha256'] = sha256(
            inspect.getfile(ensure_level_head_camera_stand)
        )
        atomic_json(self.out / 'camera_stand_used.json', self.report['camera_stand'])
        self.validate_spawn()
        apply_native_home(self.env, self.common, list(self.arm_sides))
        self.save()

    @contextmanager
    def robot_manager_configuration(self):
        from env.robot_manager.robot_manager import RobotManager
        from omegaconf import OmegaConf

        original_setup = RobotManager._setup_planner
        original_attach = RobotManager._attach_scene_cfg

        def setup(manager, arm):
            arm.robot_name = 'franka_' + str(len(manager.robot_list) - 1)
            manager.planner_scene_model = OmegaConf.create(
                self.collision_scene(arm.entity_origin_pose)
            )
            return original_setup(manager, arm)

        def attach(manager, robot_name, robots, idx, cfg):
            result = original_attach(manager, robot_name, robots, idx, cfg)
            side = self.arm_sides[idx]
            joints = dict(
                zip(
                    self.r['arm_joint_names'], self.r['arms'][side]['initial_joint_pos']
                )
            )
            joints.update(
                {
                    name: self.r['gripper_open_m']
                    for name in self.r['finger_joint_names']
                }
            )
            for member in robots if isinstance(robots, tuple) else (robots,):
                member.SceneCfg.init_state.joint_pos = dict(joints)
            return result

        RobotManager._setup_planner = setup
        if self.per_arm_home:
            RobotManager._attach_scene_cfg = attach
        try:
            yield
        finally:
            RobotManager._setup_planner = original_setup
            RobotManager._attach_scene_cfg = original_attach

    def validate_environment(self):
        """Validate task objects after reset."""

    def validate_spawn(self):
        """Validate task-specific initial joint state."""

    def setup_scene(self):
        from source_scene import replay_hard, apply_clean_lighting, setup

        if self.row['split'] == 'hard':
            self.report['hard_scene'] = replay_hard(self.env, self.row, self.out)
        else:
            self.report['lighting'] = apply_clean_lighting(self.env, self.row, self.out)
        self.contact_subscription = setup(self.env, self.row, self.out, self.report)

    def start_recording(self):
        import numpy as np
        from icl061_modalities import ICL061Modalities, VIDEO_FILES
        from shared_runtime.tiled_video_capture import RGBVideoRecorder

        self.rm = self.env.robot_manager
        self.robots = dict(zip(self.arm_sides, self.rm.robot_list))
        self.home = {
            side: self.rm.get_joint(robot)[0].copy()
            for side, robot in self.robots.items()
        }
        self.targets = copy.deepcopy(self.home)
        self.grips = {side: self.r['gripper_open_m'] for side in self.arm_sides}
        self.velocities = {side: np.zeros(7) for side in self.arm_sides}
        self.before_recording()
        self.modalities = ICL061Modalities(
            self.out, self.env, self.robots, self.rm, self.common,
            fps=self.fps, video_warmup_frames=0,
        )
        # Warmup records one frame per camera in the legacy runtime. Warm into
        # disposable files so frame zero in each final MP4 aligns with Parquet.
        with TemporaryDirectory(prefix='.camera-warmup-', dir=self.out) as warmup:
            for index, (camera, filename) in enumerate(VIDEO_FILES.items()):
                recorder = RGBVideoRecorder(
                    self.env,
                    Path(warmup) / filename,
                    camera_name=camera,
                    fps=self.fps,
                    every_steps=1,
                )
                try:
                    recorder.warmup(render_frames=10 if index == 0 else 1)
                finally:
                    recorder.close()
        for camera, filename in VIDEO_FILES.items():
            recorder = RGBVideoRecorder(
                self.env,
                self.out / filename,
                camera_name=camera,
                fps=self.fps,
                every_steps=1,
                episode_writer=self.modalities,
            )
            self.recorders[camera] = recorder
        self.validate_recording()
        self.modalities.arm_after_warmup()
        self.origin = int(self.env.sim.sim.current_time_step_index)
        self.report['timeline_origin_sim_step'] = self.origin
        self.rigid = {
            str(obj.instance_config['label']): obj
            for obj in self.env.scene_manager.get_objects(
                env_ids=[0], object_type='rigid'
            ).values()
        }
        self.geometry = {
            str(obj.instance_config['label']): obj
            for obj in self.env.scene_manager.get_objects(
                env_ids=[0], object_type='geometry'
            ).values()
        }
        self.setup_callbacks()

    def before_recording(self):
        """Advance or validate task state before camera warmup."""

    def validate_recording(self):
        """Validate warmed-up camera transforms before frame zero."""

    def setup_callbacks(self):
        """Attach task-specific physics evidence callbacks."""

    def pose(self, label):
        import numpy as np
        from scipy.spatial.transform import Rotation

        manager = self.env.scene_manager.layout_manager
        instance = manager.get_instance_name(label=label, env_idx=0)
        position, quaternion = manager.get_instance_pose(inst_name=instance, env_idx=0)
        return (
            np.asarray(position),
            Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_matrix(),
        )

    def hand(self, side):
        import numpy as np
        from scipy.spatial.transform import Rotation

        pose = np.asarray(
            self.rm.get_real_endpose(self.robots[side], is_relative=False)[0]
        )
        return pose[:3], Rotation.from_quat([*pose[4:7], pose[3]]).as_matrix()

    def bounds(self, obj):
        import numpy as np
        from pxr import Usd, UsdGeom

        bound = (
            UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
            .ComputeUntransformedBound(
                self.env.scene_manager.stage.GetPrimAtPath(obj.prim_path)
            )
            .ComputeAlignedRange()
        )
        low, high = np.asarray(bound.GetMin()), np.asarray(bound.GetMax())
        scale = np.asarray(obj.instance_config.get('scale', [1.0, 1.0, 1.0]))
        position, rotation = self.pose(str(obj.instance_config['label']))
        corners = np.array(
            [
                [x, y, z]
                for x in (low[0], high[0])
                for y in (low[1], high[1])
                for z in (low[2], high[2])
            ]
        )
        world = (corners * scale) @ rotation.T + position
        return world.min(axis=0), world.max(axis=0)

    def duration_exceeded(self):
        return (self.frames + 1) / self.fps > self.row['duration_limit_s'] + 1e-8

    def tick(self, phase):
        from icl061_control import ICL061MetaControl
        from .capture import capture_step

        if self.duration_exceeded():
            raise RuntimeError('Per-source duration limit exceeded')
        if time.monotonic() - self.started > 1800:
            raise RuntimeError('Worker wall deadline')
        info = {}
        for side, robot in self.robots.items():
            info[self.rm.process_name(robot.arm_name)] = {
                'position': self.targets[side].tolist(),
                'velocity': self.velocities[side].tolist(),
            }
            info[self.rm.process_name(robot.gripper_name)] = {
                'position': [self.grips[side]] * 2,
                'velocity': [0.0, 0.0],
            }
        self.env.step([ICL061MetaControl(info)])
        target = capture_step(self.frames, self.env.dt, self.fps)
        while self.recording_step < target:
            self.env.sim_step(render=self.recording_step + 1 == target)
            self.recording_step += 1
            for callback in self.callbacks:
                callback()
        self.env.sim.sim.forward()
        absolute = int(self.env.sim.sim.current_time_step_index)
        if absolute - self.origin != self.recording_step:
            raise RuntimeError('Capture clock differs from the physics timeline')
        self.modalities.set_context(
            frame=self.frames,
            phase=phase,
            step=self.recording_step,
            timestamp=self.recording_step * self.env.dt,
            absolute_step=absolute,
            targets={side: self.targets[side].tolist() for side in self.arm_sides},
            gripper_targets={side: [self.grips[side]] * 2 for side in self.arm_sides},
        )
        render = self.env.render
        try:
            for index, recorder in enumerate(self.recorders.values()):
                if index:
                    self.env.render = lambda: None
                recorder.capture(force=True)
        finally:
            self.env.render = render
        self.after_capture(phase)
        self.frames += 1
        self.after_frame()

    def object_trace(self, phase):
        trace = {
            'frame_idx': self.frames,
            'step': self.recording_step,
            'timestamp': self.recording_step * self.env.dt,
            'phase': phase,
            'objects': {label: self.pose(label)[0].tolist() for label in self.rigid},
            'orientations': {
                label: self.pose(label)[1].tolist() for label in self.rigid
            },
        }
        with (self.out / 'object_trace.jsonl').open('a') as stream:
            stream.write(json.dumps(trace) + '\n')
        return trace

    def after_capture(self, phase):
        """Record task-specific state at the common capture timestamp."""

    def after_frame(self):
        if self.frames % self.fps == 0:
            self.report.update(
                frames=self.frames, video_duration_s=self.frames / self.fps
            )
            self.save()

    def motion_factor(self, phase):
        return 1.0

    def run_path(self, side, path, phase):
        import numpy as np

        if path['status'] != 'Success':
            raise RuntimeError(f'Planning failed {phase}: {path.get("diagnostics")}')
        start = self.rm.get_joint(self.robots[side])[0]
        positions = np.vstack([start, np.asarray(path['position'])])
        times = np.r_[
            0,
            np.cumsum(
                np.max(np.abs(np.diff(positions, axis=0)), axis=1)
                / (1.9 * self.motion_factor(phase))
            ),
        ]
        count = max(2, int(np.ceil(times[-1] * self.fps)) + 1)
        previous = start.copy()
        for index, timestamp in enumerate(np.linspace(0, max(times[-1], 1e-6), count)):
            self.targets[side] = np.array(
                [np.interp(timestamp, times, positions[:, joint]) for joint in range(7)]
            )
            self.velocities[side] = (
                np.zeros(7)
                if index == 0
                else self.velocity_feedforward
                * (self.targets[side] - previous)
                * self.fps
            )
            previous = self.targets[side].copy()
            self.tick(phase)
        self.velocities[side] = np.zeros(7)
        for _ in range(self.tracking_frames):
            self.tick(phase + '_track')
            if (
                np.max(np.abs(self.rm.get_joint(self.robots[side])[0] - positions[-1]))
                < 0.012
            ):
                break

    def move(self, side, position, rotation, phase, tcp=False, preplanned=None):
        import numpy as np
        from scipy.spatial.transform import Rotation

        rotation = np.asarray(rotation)
        position = np.asarray(position, dtype=float)
        if tcp:
            position = position - rotation @ np.array([0, 0, self.r['tcp_offset_m']])
        quaternion = Rotation.from_matrix(rotation).as_quat()
        goal = position.tolist() + [quaternion[3], *quaternion[:3]]
        robot = self.robots[side]
        planner = self.rm.planner[robot.robot_name]
        path = (
            preplanned
            if preplanned is not None
            else planner.plan_path(
                self.rm.get_joint(robot)[0], goal, robot.entity_origin_pose
            )
        )
        self.report['current_phase'] = phase
        self.report.setdefault('motion_plans', []).append(
            {'phase': phase, 'arm': side, 'goal': goal, 'status': path['status']}
        )
        self.save()
        self.run_path(side, path, phase)
        measured, _ = self.hand(side)
        error = float(np.linalg.norm(measured - position))
        self.report['motion_plans'][-1].update(
            measured=measured.tolist(),
            tracking_error_m=error,
            joint_target=self.targets[side].tolist(),
            joint_measured=self.rm.get_joint(robot)[0].tolist(),
            gripper_measured=self.rm.get_end_effector_real_val(robot)[0].tolist(),
            frame=self.frames,
        )
        self.save()
        if error > 0.018:
            raise RuntimeError('Tracking error ' + phase)

    def run_expert(self):
        importlib.invalidate_caches()
        import task_strategy

        importlib.reload(task_strategy)
        self.resident_state['CONTACT_SUBSCRIPTION'] = self.contact_subscription
        atomic_json(
            self.out / 'active_scene.json',
            dict(
                active=True,
                out=str(self.out),
                source_episode=self.row['source_episode'],
            ),
        )
        from audit_active_scene import audit

        audit(self)
        return task_strategy.run_task(self)

    def after_expert(self):
        """Update collision geometry before the common return-home phase."""

    def skip_home(self, side):
        import numpy as np

        return (
            not self.always_return_home
            and np.max(
                np.abs(self.rm.get_joint(self.robots[side])[0] - self.home[side])
            )
            < 0.01
        )

    def return_home(self):
        from icl061_motion import plan_joint_with_graph

        for side in self.arm_sides:
            self.grips[side] = self.r['gripper_open_m']
            if self.skip_home(side):
                continue
            robot = self.robots[side]
            path = plan_joint_with_graph(
                self.rm.planner[robot.robot_name],
                self.rm.get_joint(robot)[0],
                self.home[side],
            )
            self.run_path(side, path, side + '_home')

    def home_error(self):
        import numpy as np

        return max(
            float(
                np.max(
                    np.abs(self.rm.get_joint(self.robots[side])[0] - self.home[side])
                )
            )
            for side in self.arm_sides
        )

    def finish_evidence(self):
        """Finalize task evidence before evaluating success."""

    @abstractmethod
    def check_success(self, checks, home_error):
        return (
            checks['passed']
            and home_error < 0.06
            and self.frames / self.fps <= self.row['duration_limit_s'] + 1e-8
        )

    def close_task(self):
        """Close task-owned evidence writers."""

    def close_environment(self):
        """Release task-specific simulator resources."""

    def close(self):
        errors = []
        for camera, recorder in self.recorders.items():
            try:
                recorder.close()
            except Exception as error:
                errors.append([camera, repr(error)])
        if self.modalities is not None:
            try:
                self.report['modalities'] = self.modalities.close(
                    expected_frames=self.frames
                )
            except Exception as error:
                errors.append(['modalities', repr(error)])
        try:
            self.close_task()
        except Exception as error:
            errors.append(['task_evidence', repr(error)])
        try:
            if self.resident_app is not None:
                self.resident_state['LAST_ENV'] = self.env
                self.resident_state['LAST_REPORT'] = self.report
            else:
                self.close_environment()
        except Exception as error:
            errors.append(['environment', repr(error)])
        if errors:
            self.passed = False
            self.report.update(
                status='failed',
                cleanup_errors=errors,
                robot_task_success=False,
                independent_task_success=False,
            )
        self.report.update(
            frames=self.frames,
            video_duration_s=self.frames / self.fps,
            exit_code=0 if self.passed else 1,
            writers_closed=not errors,
        )
        self.save()
        atomic_json(
            self.out / 'writers_closed.json',
            {
                'all_managed_writers_closed': not errors,
                'errors': errors,
                'frames': self.frames,
            },
        )
        sys.stdout.flush()
        sys.stderr.flush()
        if self.resident_app is None and self.app is not None:
            self.app.close(wait_for_replicator=False, skip_cleanup=True)
