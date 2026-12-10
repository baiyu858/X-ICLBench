"""Run the measured-state T11 expert in the native official TaskEnv."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
import random
import numpy as np
from scipy.spatial.transform import Rotation
from dataclasses import replace
from core.common.official_scene import create_official_scene, DEFAULT_SCENE_PROFILE
from core.common.native_curobo import NativeCuroboBackend, geometry_collision_paths
from core.common.native_x5 import numpy_value, robot_root as robot_prim_root, NativeJointView as JointView
from core.common.tiled_video_capture import RGBVideoRecorder
from core.common.lerobot_storage import DepthParquetWriter
from tasks.ICL011_plug_in_charger.collection_tools.expert.motion_planning import CuroboArm, CuroboBackend
from tasks.ICL011_plug_in_charger.collection_tools.expert.controller import ChargerEpisode
from tasks.ICL011_plug_in_charger.collection_tools.expert.dataset import MOTOR_NAMES, sha256
from tasks.ICL011_plug_in_charger.collection_tools.expert.planning import ROOT, T11Kinematics, catalog, quaternion
from tasks.ICL011_plug_in_charger.collection_tools.expert.success import VERSION, evaluate, insertion_metrics
from tasks.ICL011_plug_in_charger.collection_tools.expert.timing import validate_speed, dwell, is_fast
from tasks.ICL011_plug_in_charger.collection_tools.expert.capture_contract import CAMERA_NAMES
from tasks.ICL011_plug_in_charger.collection_tools.expert.replay_timing import replay_timing, phase_replay_timing

def select_layout(seed, layout_seed=None, layout_index=None):
    if (layout_seed is None) != (layout_index is None):
        raise ValueError('Specify layout-seed and layout-index together')
    from core.common.asset_paths import asset_root
    source = asset_root(_public_path('${ROBODOJO_ROOT}')) / 'Eval_Layout/RoboDojo/arx_x5'
    group = 0 if layout_seed is None else layout_seed
    index = 0 if layout_index is None else layout_index
    path = source / str(group) / f'plug_in_charger_{index}.json'
    if not path.is_file():
        raise FileNotFoundError(path)
    return path

def export_replay_reference(directory, result):
    """Export this newly recorded episode together with its known initial layout."""
    actions = []
    timestamps = []
    initial = None
    with (directory / 'trajectory.jsonl').open() as stream:
        for line in stream:
            row = _public_loads(line)
            action = []
            for robot in row['robots']:
                indices = [robot['joint_names'].index(f'joint{i}') for i in range(1, 8)]
                action.extend([robot['joint_position_command'][i] for i in indices])
            if initial is None:
                initial = [[r['positions'][r['joint_names'].index(f'joint{i}')] for i in range(1, 7)] for r in row['robots']]
            actions.append(action)
            timestamps.append(row['time_s'])
    if len(actions) < 2:
        raise ValueError('Cannot export an empty trajectory')
    trajectory = directory / 'replay_actions.json'
    trajectory.write_text(json.dumps({'action': actions, 'timestamp': timestamps}) + '\n')
    spec = {'task': 'plug_in_charger', 'task_index': 22, 'episode_index': 0, 'source_kind': 'new_native_expert_episode_not_downloaded_official_demonstration', 'trajectory': trajectory.name, 'trajectory_sha256': sha256(trajectory), 'layout': 'source_layout.json', 'layout_sha256': sha256(directory / 'source_layout.json'), 'layout_provenance': 'This episode initialized native TaskEnv from the attached source_layout.json; cameras and table visual color were overridden, charger/socket rigid-body hierarchies were normalized to one wrapper body, and PhysX solver and collision parameters were tuned at runtime', 'joint_units': 'radians', 'gripper_units': 'metres', 'action_names': MOTOR_NAMES, 'initial_joints_rad': initial, 'seed': result['seed'], 'physics_dt_s': result['physics_dt_s'], 'table_color': result['visual_overrides']['color_rgb']}
    manifest = directory / 'replay_reference.json'
    manifest.write_text(json.dumps(spec, indent=2) + '\n')
    return manifest.name

class T11EpisodeWriter:
    """Write depth metadata and world-frame EE pose deltas alongside joints."""

    def __init__(self, episode):
        self.episode = episode
        self.depth_frame_counts = {}
        self.depth_writer = DepthParquetWriter(episode.args.output_dir / 'depth.parquet')
        self.previous = {}
        self.index = (episode.args.output_dir / 'video_frames.jsonl').open('w')

    def record_depth(self, camera_name, depth):
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2 or not np.isfinite(depth).any():
            raise RuntimeError(f'{camera_name}: invalid depth image {depth.shape}')
        if camera_name not in CAMERA_NAMES:
            raise ValueError(f'Unexpected T11 depth camera: {camera_name}')
        metadata = self.depth_writer.record(camera_name, depth, timestamp=self.episode.step_count * self.episode.physics_dt, step=self.episode.step_count, native_physics_step=int(self.episode.native_env.sim._sim_step_counter))
        self.depth_frame_counts[camera_name] = self.depth_writer.counts[camera_name]
        return metadata

    def record_frame(self, frame, depth_metadata):
        native_step = int(self.episode.native_env.sim._sim_step_counter)
        timestamp = self.episode.step_count * self.episode.physics_dt
        if set(depth_metadata) != set(CAMERA_NAMES):
            raise RuntimeError('T11 frame requires all five depth cameras')
        if any((metadata['frame'] != frame or metadata['step'] != self.episode.step_count or metadata['native_physics_step'] != native_step or (abs(metadata['timestamp'] - timestamp) > 1e-12) for metadata in depth_metadata.values())):
            raise RuntimeError('T11 cameras/depth did not capture the same physics step')
        self.index.write(json.dumps({'frame': frame, 'step': self.episode.step_count, 'time_s': timestamp, 'native_physics_step': native_step, 'depth': depth_metadata}) + '\n')
        self.index.flush()

    def close(self):
        self.index.close()
        self.depth_writer.close()

class NativeArm(CuroboArm):

    def __init__(self, episode, index):
        from core.common.asset_paths import asset_root
        self.env = episode
        self.index = index
        self.robot = episode.robots[index]
        self.native_robot = episode.manager.robot_list[index]
        self.names = self.robot.dof_names
        self.arm = [self.names.index(f'joint{i}') for i in range(1, 7)]
        self.grip = [self.names.index('joint7'), self.names.index('joint8')]
        cfg = episode.configs[index]
        self.kine = T11Kinematics(asset_root(episode.repo) / 'Robots/x5/X5A.urdf', cfg['default_root_pos'], cfg['default_root_rot'])
        self.tcp = np.asarray(episode.geometry['tcp_link6_m'])
        self.phase = 'outside_frame'
        self.target = None
        self.commanded = self.robot.get_joint_positions()
        self.command(self.commanded[self.arm], float(self.commanded[self.grip[0]]))

    def pose(self):
        pose = self.env.manager.get_link_pose(self.native_robot, 'link6', env_idx_list=[0], is_relative=False)[0]
        return (np.asarray(pose[:3]), Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix())

    def command(self, q, grip=0.044):
        if getattr(self.env.args, 'replay_wake_alignment', False) and self.phase in ('align_socket', 'approach_holes', 'insert'):
            from pxr import PhysicsSchemaTools, Sdf, UsdUtils
            import omni.physx
            if not hasattr(self, '_sleep_query'):
                path = str(self.robot.key.root_physx_view.prim_paths[0])
                self._sleep_query = (omni.physx.get_physx_simulation_interface(), UsdUtils.StageCache.Get().GetId(self.env.world.stage).ToLongInt(), PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path)))
                self.env.result.setdefault('replay_articulation_sleep', {})[str(self.index)] = {'path': path, 'checks': 0, 'wakeups': 0}
            (interface, stage_id, body) = self._sleep_query
            report = self.env.result['replay_articulation_sleep'][str(self.index)]
            report['checks'] += 1
            if interface.is_sleeping(stage_id, body):
                interface.wake_up(stage_id, body)
                report['wakeups'] += 1
        self.commanded = self.robot.get_joint_positions()
        self.commanded[self.arm] = q
        self.commanded[self.grip] = grip
        manager = self.env.manager
        self.env.pending_controls[manager.process_name(self.native_robot.arm_name)] = {'position': np.asarray(q).tolist(), 'velocity': [0.0] * 6}
        self.env.pending_controls[manager.process_name(self.native_robot.gripper_name)] = {'position': [float(grip)]}

class NativeBackend(NativeCuroboBackend, CuroboBackend):

    def __init__(self, episode):
        super().__init__(episode)
        episode.result['collision_scope'] = 'native planner self/table proxies plus measured task/other-arm boxes; target socket box omitted during final approach/insertion planning and checked by measured insertion guards; sampled held-object/tool checks; no full mesh collision proof'
    planning_bounds = CuroboBackend.planning_bounds

    def scene(self, index, carried, phase=None):
        model = super().scene(index, carried, phase)
        plan = self.env.result.get('hard_scene')
        if plan:
            from core.common.hard_scene_usd import world_bounds, exact_visible_bounds
            base = self.env.arms[index].kine.base
            for (number, item) in enumerate(plan['distractors']):
                bounds_fn = exact_visible_bounds if item['asset'].get('exact_support_geometry') else world_bounds
                (low, high) = bounds_fn(self.stage, item['prim_path'])
                center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
                model.setdefault('cuboid', {})[f'obstacle_clutter_{number}'] = {'dims': (high - low + 0.006).tolist(), 'pose': center.tolist() + quaternion(base[:3, :3].T)}
        return model

    def exclude_obstacle(self, name, carried, phase):
        return name == carried or (name == 'socket' and phase in ('orient_pins_down', 'transfer_above_socket', 'align_socket', 'approach_holes', 'insert'))

class NativeChargerEpisode(ChargerEpisode):

    def __init__(self, args, app, result):
        self.native_env = None
        try:
            self.initialize(args, app, result)
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    def initialize(self, args, app, result):
        import sys
        from types import SimpleNamespace
        from omegaconf import OmegaConf
        from pxr import PhysxSchema, Usd, UsdPhysics
        (self.args, self.repo, self.result) = (args, args.robodojo_root, result)
        path = args.source_layout_path if getattr(args, 'source_episode', None) is not None else getattr(args, 'initial_layout', None) or select_layout(args.seed, args.layout_seed, args.layout_index)
        layout = _public_loads(path.read_text())
        if getattr(args, 'source_episode', None) is None and (getattr(args, 'initial_layout', None) is None):
            from tasks.ICL011_plug_in_charger.collection_tools.expert.layout_randomization import randomize_layout
            (layout, randomization) = randomize_layout(layout, args.seed)
            result['task_layout_randomization'] = randomization
        for group in layout['Rigid'].values():
            if any((item['category_idx'] != 0 for item in group)):
                raise ValueError('T11 geometry catalog requires official model 00000')
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / 'source_layout.json').write_text(json.dumps(layout, indent=2) + '\n')
        sys.path.insert(0, str(self.repo))
        from tasks.ICL011_plug_in_charger.collection_tools.expert.physics import task_object_physics
        with task_object_physics(result):
            (self.native_env, cfg, visuals) = create_official_scene(self.repo, 'plug_in_charger', args.render_gpu, args.seed, app, layout, profile=replace(DEFAULT_SCENE_PROFILE, table_color_mode='fixed', fixed_table_color=args.table_color), capture_depth=True)
        from isaacsim.core.api import SimulationContext
        simulation = SimulationContext.instance()
        if simulation is None:
            raise RuntimeError('Native Isaac Sim SimulationContext is unavailable')
        simulation.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        result['render_transform_sync'] = 'physx_update_to_usd_enabled'
        self.manager = self.native_env.robot_manager
        self.manager.set_origin_endpose()
        self.manager.set_robot_init_state()
        self.native_env.reward_manager.init_state()
        self.world = SimpleNamespace(stage=self.native_env.scene_manager.stage)
        if getattr(args, 'hard', False):
            from tasks.ICL011_plug_in_charger.collection_tools.expert.hard import apply_scene
            visuals = apply_scene(self.native_env, layout, args, visuals)
            result.update(dataset_split='hard', hard_scene=visuals['hard_scene'], hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed)
        result['visual_overrides'] = visuals
        result['native_config'] = OmegaConf.to_container(cfg, resolve=True)
        self.physics_dt = float(cfg.sim.dt)
        self.geometry = catalog()
        self.motion_speed = validate_speed(args.motion_speed)
        self.execution_profile = getattr(args, 'execution_profile', 'standard')
        self.tracking_position_tolerance_m = 0.006
        self.tracking_angle_tolerance_deg = 3.0
        self.names = ['charger', 'socket']
        self.native_objects = {}
        for obj in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values():
            label = obj.instance_config.get('label')
            if label in self.names:
                self.native_objects[label] = obj
        if set(self.native_objects) != set(self.names):
            raise RuntimeError('Official charger/socket states unavailable')
        result['collision_offsets'] = {}
        for (name, obj) in self.native_objects.items():
            root = self.world.stage.GetPrimAtPath(obj.prim_path)
            if not root.IsValid():
                raise RuntimeError(f'Missing native collision root: {obj.prim_path}')
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
            body.CreateSolverPositionIterationCountAttr(64)
            body.CreateSolverVelocityIterationCountAttr(16)
            for child in Usd.PrimRange(root):
                if not child.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                collision = PhysxSchema.PhysxCollisionAPI.Apply(child)
                collision.CreateRestOffsetAttr(0.0)
                collision.CreateContactOffsetAttr(5e-05)
                approximation = UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Get()
                if approximation == 'sdf':
                    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(child).CreateSdfResolutionAttr(512)
                result['collision_offsets'][str(child.GetPath())] = {'rest_offset_m': 0.0, 'contact_offset_m': 5e-05, 'sdf_resolution': child.GetAttribute('physxSDFMeshCollision:sdfResolution').Get()}
        self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
        self.robots = [JointView(key) for key in self.manager.robot_key]
        self.pending_controls = {}
        self.arms = [NativeArm(self, i) for i in range(2)]
        self.parking = [arm.robot.get_joint_positions()[arm.arm].tolist() for arm in self.arms]
        self.native_boxes = {name: _public_loads((ROOT / f'assets/objects/{name}/00000/metadata.json').read_text())['geometry']['aligned_bbox']['vertices'] for name in self.names}
        self.hard_clearance = None
        if getattr(args, 'hard', False):
            from tasks.ICL011_plug_in_charger.collection_tools.expert.hard import MotionClearance
            self.hard_clearance = MotionClearance(self, result['hard_scene'])
            result['hard_motion_clearance'] = self.hard_clearance.report
            self.hard_clearance.check()
            from core.common.task_hard import RuntimeGuard
            self.hard_guard = RuntimeGuard(self, self.native_objects, result['hard_scene'], self.native_env._official_scene_profile.camera)
            result['hard_runtime_validation'] = self.hard_guard.report
            self.hard_guard.check(check_view=True)
        self.metadata = {'task': 'ICL011_plug_in_charger', 'source_layout': str(path.relative_to(args.source_episode)) if getattr(args, 'source_episode', None) is not None else str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), 'seed': args.seed, 'robot_configs': self.configs, 'layout_adaptation': False, 'objects': self.states(), 'source_layout_copy': 'source_layout.json'}
        if 'task_layout_randomization' in result:
            self.metadata['task_layout_randomization'] = result['task_layout_randomization']
        if getattr(args, 'source_episode', None) is not None:
            self.metadata['replay_source_episode'] = str(args.source_episode)
        if getattr(args, 'initial_layout', None) is not None:
            self.metadata['layout_provenance'] = 'explicit authored initial layout; native planning; no source actions'
        (args.output_dir / 'scene_metadata.json').write_text(json.dumps(self.metadata, indent=2) + '\n')
        result.update(scene=self.metadata, physics_dt_s=self.physics_dt, state_hz=1 / self.physics_dt, environment='official', planner_backend='curobo', motion_speed=self.motion_speed, success_contract_version=VERSION, reference_manifest_required=False, object_pose_source='native simulated rigid-body state after official saved-layout reset', layout_resampled=False, environment_overrides=['camera', 'table_visual_color', 'charger_socket_physx_collision_and_solver', 'charger_socket_single_compound_rigid_body'])
        if getattr(args, 'hard', False):
            result['environment_overrides'] += ['shared_hard_table_appearance', 'shared_hard_rgb_lighting', 't11_visual_distractors']
        self.step_count = self.frame_count = 0
        self.recorder = None
        self.video_index = None
        self._previous_ee_pose = {}
        self.episode_writer = T11EpisodeWriter(self)
        self.stream = (args.output_dir / 'trajectory.jsonl').open('w')
        self.joint_stream = (args.output_dir / 'joint_trajectory.jsonl').open('w')
        self.ee_pose_stream = (args.output_dir / 'ee_pose_world.jsonl').open('w')
        self.ee_delta_stream = (args.output_dir / 'ee_delta_world.jsonl').open('w')
        self.next_capture = 1 / 30
        self.grasp_reference = self.grasp_rotation_reference = None
        self.closed = self.geometry['grip_closed_command_m']
        self.measured_lift = 0.0
        self.held_name = 'charger'
        self.grasp_local = np.asarray(self.geometry['grasp_local_m'])
        self.curobo_backend = None if getattr(args, 'source_episode', None) is not None else NativeBackend(self)
        self.sample()

    def states(self):
        key = getattr(self, 'step_count', None)
        cached = getattr(self, '_state_cache', None)
        if self.execution_profile == 'fast30' and key is not None and cached and (cached[0] == key):
            return cached[1]
        states = {}
        for (name, obj) in self.native_objects.items():
            (p, q) = obj.get_world_pose()
            v = numpy_value(obj.get_linear_velocity()).reshape(3)
            w = numpy_value(obj.get_angular_velocity()).reshape(3)
            states[name] = {'position_m': numpy_value(p).tolist(), 'quaternion_wxyz': numpy_value(q).tolist(), 'linear_velocity_m_s': v.tolist(), 'angular_velocity_rad_s': w.tolist(), 'speed': float(np.linalg.norm(v)), 'angular_speed': float(np.linalg.norm(w))}
        if key is not None:
            self._state_cache = (key, states)
        return states

    def setup_video(self):
        self.recorder = RGBVideoRecorder(self.native_env, self.args.output_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True, episode_writer=self.episode_writer)
        self.result['camera_videos'] = self.recorder.camera_videos
        self.result['camera_frame_index'] = 'video_frames.jsonl'
        self.recorder.warmup(render_frames=10, advance_physics=self.advance_physics)
        self.result['video_start_step'] = self.step_count
        self.next_capture = self.step_count * self.physics_dt + 1 / 30
        self.result['action_observation_alignment'] = {'version': 't11_counted_warmup_v1', 'observation': 'post_physics_step', 'action': 'command at step s produces state at step s from state at step s-1', 'video_join': 'video_frames.jsonl step -> trajectory.jsonl step; depth joins by camera and frame', 'native_physics_step': 'backend counter recorded in both trajectory and video index'}
        self.frame_count = self.recorder.frame_count
        self.check_initial_framing()

    def check_initial_framing(self):
        """Reject any robot render geometry intersecting the initial head frustum.

        Bounding-box intersection is conservative: an occluded or irregular mesh
        may be rejected too. It must not silently accept a visible initial arm.
        """
        from pxr import Usd, UsdGeom
        import imageio.v2 as imageio
        names = list(self.native_env.camera_manager.camera_names[0])
        camera_id = names.index('cam_head')
        camera = self.native_env.camera_manager.cameras[0][camera_id]
        stage = self.world.stage
        usd_camera = UsdGeom.Camera(stage.GetPrimAtPath(camera.prim_path))
        optics = usd_camera.GetCamera(Usd.TimeCode.Default())
        optics.transform = usd_camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        frustum = optics.frustum
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
        intersections = []
        checked = 0
        for key in self.manager.robot_key:
            root = stage.GetPrimAtPath(robot_prim_root(key, stage))
            for prim in Usd.PrimRange(root):
                if not prim.IsA(UsdGeom.Gprim):
                    continue
                imageable = UsdGeom.Imageable(prim)
                if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                if imageable.ComputePurpose() not in ('default', 'render'):
                    continue
                bounds = cache.ComputeWorldBound(prim)
                if bounds.GetRange().IsEmpty():
                    continue
                checked += 1
                if frustum.Intersects(bounds):
                    intersections.append(str(prim.GetPath()))
        if checked == 0:
            raise RuntimeError('Initial framing check found no robot geometry')
        try:
            frame = self.native_env.capture_manager.step(env_ids=[0], cam_ids=[camera_id])[0]['rgb'][0]['data']
            frame = numpy_value(frame)[..., :3]
            if frame.dtype != np.uint8:
                frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
            imageio.imwrite(self.args.output_dir / 'initial_head.png', frame)
            framing_image = 'initial_head.png'
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            framing_image = None
            self.result.setdefault('diagnostics', []).append(f'Initial framing RGB snapshot unavailable: {type(exc).__name__}: {exc}')
        allowed_initial_robot_primitives = 14
        report = {'passed': len(intersections) <= allowed_initial_robot_primitives, 'checked_primitives': checked, 'intersecting_primitives': intersections, 'image': framing_image, 'allowed_intersecting_primitives': allowed_initial_robot_primitives, 'method': 'conservative rendered-geometry bounds versus head-camera frustum'}
        self.result['initial_framing'] = report
        (self.args.output_dir / 'initial_framing.json').write_text(json.dumps(report, indent=2) + '\n')
        if len(intersections) > allowed_initial_robot_primitives:
            raise RuntimeError('Too much initial robot geometry intersects the head-camera frame; see initial_framing.json and initial_head.png')

    def step(self):
        if self.recorder is not None and is_fast(self):
            from tasks.ICL011_plug_in_charger.collection_tools.expert.timing import MOTION_BUDGET_S
            elapsed = (self.step_count - self.result['video_start_step']) * self.physics_dt
            if elapsed + self.physics_dt > MOTION_BUDGET_S + 1e-09 or self.frame_count >= int(MOTION_BUDGET_S * self.result['video_fps']):
                raise RuntimeError('T11 fast30 execution reached its unchanged 30 second recording budget')
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        capture = self.recorder is not None and (self.step_count + 1) * self.physics_dt + 1e-09 >= self.next_capture
        self.advance_physics(render=capture)
        if capture:
            if getattr(self, 'hard_guard', None) is not None:
                self.hard_guard.check(check_view=True)
            self.recorder.capture(force=True)
            self.frame_count += 1
            self.next_capture += 1 / 30

    def advance_physics(self, *, render):
        """Count and sample every native step, including recorder warmup."""
        self.native_env.sim_step(render=render)
        self.step_count += 1
        self._state_cache = None
        self.sample()
        if getattr(self, 'hard_clearance', None) is not None:
            self.hard_clearance.check()
        if getattr(self, 'hard_guard', None) is not None:
            self.hard_guard.check()

    def run(self):
        if getattr(self.args, 'hard_smoke_seconds', 0):
            self.setup_video()
            for _ in range(round(self.args.hard_smoke_seconds / self.physics_dt)):
                self.step()
            self.result.update(hard_smoke_passed=True, expert_collection_skipped=True, success=False)
            return
        if getattr(self.args, 'source_episode', None) is None:
            super().run()
        else:
            self.run_saved_replay()
        if not self.args.audit_only:
            self.native_env.run_reward()
            self.native_env.reward_manager.step()
            reward = self.native_env.reward_manager.get_reward()
            self.result['official_reward'] = reward
            if not bool(reward[0]):
                self.result['success'] = False
                self.result['failure_reasons'].append('Native official task reward did not pass')

    def run_saved_replay(self):
        """Restore the source episode's recorded layout and replay its joint commands."""
        source = self.args.source_episode
        reference = self.args.source_replay_reference
        actions = _public_loads(self.args.replay_actions_path.read_text())['action']
        source_action_count = len(actions)
        time_scale = getattr(self.args, 'replay_time_scale', 1.0)
        source_indices = np.arange(len(actions), dtype=float)
        timing = None
        phase_aware = getattr(self.args, 'replay_timing', 'uniform') == 'phase-aware'
        if phase_aware:
            (source_indices, timing) = phase_replay_timing(self.args.source_phases, self.physics_dt, budget_s=getattr(self.args, 'replay_base_budget_s', 29.0) if getattr(self.args, 'replay_pose_feedback', False) else 30.0, recovery_profile=getattr(self.args, 'replay_contact_slow', False))
            time_scale = timing['effective_time_scale']
            self.result['replay_timing_plan'] = timing
        elif is_fast(self):
            timing = replay_timing(len(actions), self.physics_dt, time_scale)
            time_scale = timing['effective_time_scale']
            self.result['replay_timing_plan'] = timing
        if time_scale != 1.0:
            if not phase_aware:
                source_indices = np.linspace(0, len(actions) - 1, timing['executed_action_count'] if timing else int(np.ceil((len(actions) - 1) * time_scale)) + 1)
            original = np.asarray(actions, dtype=float)
            actions = np.column_stack([np.interp(source_indices, np.arange(len(original)), original[:, j]) for j in range(14)])
        source_pair_name = self.args.source_success_contract['socket_pair']
        pair = next((p for p in self.geometry['socket_pairs'] if p['name'] == source_pair_name), None)
        if pair is None:
            raise ValueError(f'Unknown socket pair in source success contract: {source_pair_name}')
        for _ in range(self.duration_steps(dwell(self, 'initial_settle', 2.0))):
            self.step()
        self.initial = self.states()
        required = self.duration_steps(0.5)
        lift_steps = self.args.source_lift_steps
        if time_scale != 1.0:
            original_lift = set(lift_steps)
            lift_steps = [i for (i, source_index) in enumerate(source_indices) if int(source_index) in original_lift]
            if len(lift_steps) < required:
                raise RuntimeError('Compressed replay has less than 0.5 s of measured lift')
        lift_measure_steps = set(lift_steps[-required:])
        lift_heights = []
        window = []
        self.result.update(replay_source_episode=str(source), replay_source_seed=reference['seed'], replay_source_action_count=source_action_count, replay_executed_action_count=len(actions), replay_time_scale=time_scale, replay_retiming='linear interpolation of source joint commands; physical simulation at unchanged dt', replay_source_layout='source_layout.json', replay_camera_profile='current shared official camera profile', replay_success_contract_version=VERSION, replay_success_contract_socket_pair=source_pair_name)
        self.setup_video()
        feedback = None
        if getattr(self.args, 'replay_pose_feedback', False):
            from tasks.ICL011_plug_in_charger.collection_tools.expert.replay_feedback import ReplayPoseFeedback
            feedback = ReplayPoseFeedback(self, self.args.source_objects)
        for (action_index, row) in enumerate(actions):
            values = np.asarray(row, dtype=np.float64)
            if values.shape != (14,) or not np.all(np.isfinite(values)):
                raise ValueError('Replay action contains invalid joint commands')
            for (index, arm) in enumerate(self.arms):
                command = values[index * 7:(index + 1) * 7]
                phase = self.args.source_phases[int(source_indices[action_index])][index] if time_scale != 1.0 or phase_aware else 'replay_recorded_actions'
                if feedback is not None and phase == 'insert' and (arm.phase != 'insert'):
                    feedback.wait_for_insertion(arm, command, source_indices[action_index], action_index)
                if arm.phase != phase:
                    arm.mark(phase)
                if feedback is not None:
                    command = feedback.command(arm, command, source_indices[action_index], action_index)
                arm.command(command[:6], float(command[6]))
            self.step()
            if time_scale != 1.0 and any((arm.phase == 'insert' for arm in self.arms)):
                metric = insertion_metrics(self.states(), self.geometry, pair, self.native_boxes)
                if metric['body_shell_penetration_proxy_m'] > 0.0007:
                    raise RuntimeError('Compressed replay pushed charger body into socket shell')
                if any((b['floor_clearance_m'] < 0.0005 for b in metric['blades'])):
                    raise RuntimeError('Compressed replay blade approaching socket floor')
                if any((b['sections_checked'] and (not b['sections_inside']) for b in metric['blades'])):
                    raise RuntimeError('Compressed replay blade cross-section outside selected socket aperture')
            if action_index in lift_measure_steps:
                lift_heights.append(self.states()['charger']['position_m'][2])
            if action_index >= len(actions) - required:
                window.append(self.states())
        if feedback is not None:
            for _ in range(self.duration_steps(0.5)):
                for arm in self.arms:
                    arm.command(arm.commanded[arm.arm].copy(), float(arm.commanded[arm.grip[0]]))
                self.step()
                window.append(self.states())
            self.result['replay_final_settle_s'] = 0.5
        self.result['replay_actions_completed'] = self.step_count
        if len(window) < required or len(lift_heights) != len(lift_measure_steps):
            raise RuntimeError('Replay ended without enough samples for the original physical success contract')
        self.measured_lift = float(min(lift_heights) - self.initial['charger']['position_m'][2])
        opened = all((min(arm.robot.get_joint_positions()[arm.grip]) > 0.035 for arm in self.arms))
        parked = all((np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - self.parking[arm.index])) < 0.05 for arm in self.arms))
        charger_position = np.asarray(self.states()['charger']['position_m'])
        retreated = all((np.linalg.norm(arm.pose()[0] + arm.pose()[1] @ arm.tcp - charger_position) > 0.1 for arm in self.arms))
        outcome = evaluate(window, self.geometry, pair, self.native_boxes, opened, parked, retreated, self.measured_lift, physics_dt=self.physics_dt)
        self.result.update(success=outcome['success'], score=outcome['score'], success_contract=outcome, measured_sustained_lift_m=self.measured_lift)
        self.result['failure_reasons'].extend(outcome['failure_reasons'])

    def close(self):
        errors = []
        self.result['end_effector_pose_schema'] = {'field': 'trajectory.jsonl:robots[].ee_pose_world_xyz_wxyz', 'frame': 'Isaac Sim world', 'position_unit': 'meter', 'quaternion_order': 'wxyz'}
        self.result['end_effector_delta_schema'] = {'field': 'trajectory.jsonl:robots[].ee_delta_world_xyz_rotvec', 'translation_frame': 'Isaac Sim world; current minus previous sampled position', 'rotation': 'world-frame shortest-arc relative quaternion as rotation vector', 'position_unit': 'meter', 'rotation_unit': 'radian', 'first_sample': 'zero'}
        writer = getattr(self, 'episode_writer', None)
        if writer is not None and writer.depth_frame_counts:
            self.result['camera_depth'] = {name: {'file': 'depth.parquet', 'frames': count, 'dtype': 'uint16_le', 'unit': 'millimetre', 'scale_m': 0.001, 'meaning': 'distance_to_image_plane'} for (name, count) in self.episode_writer.depth_frame_counts.items()}
            self.result['dataset_files'] = list(dict.fromkeys(self.result.get('dataset_files', []) + ['depth.parquet']))
        try:
            for name in ('stream', 'joint_stream', 'ee_pose_stream', 'ee_delta_stream', 'video_index', 'recorder', 'episode_writer'):
                resource = getattr(self, name, None)
                if resource is not None:
                    try:
                        resource.close()
                    except Exception as exc:
                        errors.append(str(exc))
        finally:
            if self.native_env is not None:
                (native_env, self.native_env) = (self.native_env, None)
                if getattr(self.args, 'hard', False):
                    from core.common.hard_scene import detach_hard_scene_layer
                    detach_hard_scene_layer(native_env)
                    self.result['native_environment_teardown'] = 'delegated_to_kit_shutdown'
                else:
                    from tasks.ICL011_plug_in_charger.collection_tools.expert.cleanup import close_native_environment
                    close_native_environment(native_env)
        if errors:
            raise RuntimeError('; '.join(errors))
