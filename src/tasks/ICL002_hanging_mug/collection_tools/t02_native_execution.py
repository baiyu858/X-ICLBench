"""Single-mug expert on the native scene with synchronized native three-camera RGB."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
import hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.native_x5 import NativeJointView, numpy_value
from core.common.official_scene import DEFAULT_SCENE_PROFILE, create_official_scene
from core.common.tiled_video_capture import RGBVideoRecorder
from t02_episode_base import T02EpisodeBase
from t02_planning import catalog, rotation
from t02_official_scene import prepare_official_episode

class NativeHangingEpisode(T02EpisodeBase):

    def __init__(self, args, app, result):
        self.args = args
        self.native_env = None
        self.stream = None
        self.recorder = None
        self.video_index = None
        self.depth_writer = None
        self.depth_frame_counts = {}
        self.previous_ee_pose = {}
        try:
            self.initialize(args, app, result)
        except BaseException:
            self.close()
            raise

    def initialize(self, args, app, result):
        from omegaconf import OmegaConf
        from isaacsim.core.prims import RigidPrim
        from isaacsim.core.api import SimulationContext
        (self.args, self.repo, self.result) = (args, args.robodojo_root, result)
        self.geometry = catalog()
        if getattr(args, 'hard_layout_file', None):
            from t02_hard_runtime import prepare_hard_episode
            (layout, self.metadata) = prepare_hard_episode(args.output_dir, args.seed, self.repo, args.hard_layout_file)
            self.geometry = self.metadata['geometry_override']
        else:
            (layout, self.metadata) = prepare_official_episode(args.output_dir, args.seed, self.repo, args.layout_seed, args.layout_index)
        from core.common.lerobot_storage import DepthParquetWriter
        self.depth_writer = DepthParquetWriter(args.output_dir / 'depth.parquet')
        selection = self.metadata['selection']
        if getattr(args, 'hard_layout_file', None):
            print('[T02 HARD] creating native physical scene', flush=True)
        profile = DEFAULT_SCENE_PROFILE
        if getattr(args, 'hard_layout_file', None):
            from t02_camera_layout import camera_for_layout
            profile = replace(profile, camera=camera_for_layout(_public_loads(Path(args.hard_layout_file).read_text())))
        from contextlib import nullcontext
        from t02_hard_runtime import hard_cup_asset_override
        with hard_cup_asset_override(layout) if args.hard_layout_file else nullcontext():
            (self.native_env, config, visuals) = create_official_scene(self.repo, 'hang_mugs', args.render_gpu, args.seed, app, layout, profile=profile, capture_depth=True, enable_scene_query_support=bool(args.hard_layout_file))
        self.physics_dt = float(config.sim.dt)
        self.stage = self.native_env.scene_manager.stage
        if getattr(args, 'hard_layout_file', None):
            from t02_hard_runtime import apply_hard_context
            apply_hard_context(self)
        simulation = SimulationContext.instance()
        if simulation is None:
            raise RuntimeError('Native SimulationContext unavailable')
        simulation.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        self.manager = self.native_env.robot_manager
        self.manager.set_origin_endpose()
        self.manager.set_robot_init_state()
        self.native_env.reward_manager.init_state()
        self.native_objects = {}
        for kind in ('rigid', 'geometry'):
            for obj in self.native_env.scene_manager.get_objects(env_ids=[0], object_type=kind).values():
                label = obj.instance_config.get('label')
                if label in ('mug0', 'cup_holder'):
                    self.native_objects[label] = obj
        if set(self.native_objects) != {'mug0', 'cup_holder'}:
            raise RuntimeError('Native mug/rack unavailable')
        if args.hard_layout_file:
            expected = Path(layout['Rigid']['mug'][0]['usd_path']).resolve()
            actual = Path(self.native_objects['mug0'].usd_path).resolve()
            if actual != expected:
                raise RuntimeError(f'Hard cup collision asset was replaced: {actual}; expected {expected}')
            collider = self.stage.GetPrimAtPath(self.native_objects['mug0'].prim_path + '/collision/model')
            effective = {name: collider.GetAttribute('physxConvexDecompositionCollision:' + name).Get() for name in ('hullVertexLimit', 'maxConvexHulls', 'voxelResolution', 'minThickness')}
            if effective['voxelResolution'] != 8000000 or effective['maxConvexHulls'] != 512:
                raise RuntimeError('Hard cup collision cooking parameters were not applied: ' + str(effective))
            result['effective_cup_collision_asset'] = {'asset_path': str(actual), 'parameters': effective, 'verified': True}
        for (name, obj) in self.native_objects.items():
            (position, quaternion) = obj.get_world_pose()
            self.metadata['objects'][name].update(position_m=numpy_value(position).tolist(), quaternion_wxyz=numpy_value(quaternion).tolist())
        if args.hard_layout_file and _public_loads(Path(args.hard_layout_file).read_text()).get('hard_quality_policy', {}).get('runtime_required'):
            import sys
            sys.path.insert(0, _public_path('${XICLBENCH_TASK_PACKAGES}/ICL002_hanging_mug/collection_tools/remaining_v44_20261117'))
            from quality_gate import audit_episode_scene
            audit_episode_scene(self, app)
            self.metadata['hard_quality_v44'] = True
            self.metadata['hard_route_repair_v47'] = _public_loads(Path(args.hard_layout_file).read_text()).get('motion_repair_v47', False)
            v48 = _public_loads(Path(args.hard_layout_file).read_text()).get('motion_repair_v48', {})
            self.metadata['hard_route_repair_v48'] = v48
            self.metadata['motion_repair_v49'] = _public_loads(Path(args.hard_layout_file).read_text()).get('motion_repair_v49', {})
            if v48:
                self.metadata['successful_grasp_hint'] = v48.get('successful_grasp_hint', {})
        self.configs = OmegaConf.to_container(config.robot.robots, resolve=True)
        self.metadata['robot_configs'] = self.configs
        if args.hard_layout_file:
            from t02_camera_layout import world_vertices, camera_for_layout
            data = _public_loads(Path(args.hard_layout_file).read_text())
            obj = next((o for o in data['objects'] if o['instance_id'] == 'mug0'))
            local = dict(obj, position_m=[0.0, 0.0, 0.0], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
            self._carry_camera_geometry = (world_vertices(local, Path(args.hard_layout_file).parent.parent), camera_for_layout(data))
        if getattr(args, "generated_hard", False):
            from t02_seeded_hard import apply
            apply(self)
            result['dataset_split'] = 'hard'
            self.metadata['generated_hard'] = True
        self.names = ['mug0']
        self.pending_controls = {}
        self.step_count = self.frame_count = 0
        self.robots = [NativeJointView(key) for key in self.manager.robot_key]
        from t02_execution_policy import select_execution_policy
        select_execution_policy(self.metadata, getattr(args, 'execution_policy', 'auto'))
        result['execution_policy'] = self.metadata.get('execution_policy', 'auto')
        print('[T02 POLICY] ' + result['execution_policy'], flush=True)
        from t02_curobo_execution import T02CuroboArm, T02CuroboBackend
        self.arms = [T02CuroboArm(self, index) for index in range(2)]
        if getattr(args, 'hard_layout_file', None):
            print('[T02 HARD] initializing cuRobo with clutter proxies', flush=True)
        self.curobo_backend = None if getattr(args, 'scene_only', False) or getattr(args, 'replay_source', None) else T02CuroboBackend(self)
        if getattr(args, 'hard_layout_file', None):
            print('[T02 HARD] native planner ready', flush=True)
        self.parking = [arm.robot.get_joint_positions()[arm.arm].tolist() for arm in self.arms]
        self.metadata['parking_joints_rad'] = self.parking
        self.assigned_hooks = {}
        self.grasp_reference = {}
        self.closed_grip = 0.0
        self.tracking_position_tolerance_m = 0.012
        self.tracking_angle_tolerance_deg = 8.0
        self.contact_views = {}
        result['contact_sensor_initialization'] = []
        mug_path = self.native_objects['mug0'].prim_path
        for arm in [] if getattr(args, 'scene_only', False) else self.arms:
            paths = [arm.root_path + '/' + link for link in ('link7', 'link8')]
            groups = [[mug_path] for _ in paths]
            view = RigidPrim(prim_paths_expr=paths, name=f't02_native_contacts_{arm.index}', track_contact_forces=True, contact_filter_prim_paths_expr=groups, max_contact_count=128, disable_stablization=False, reset_xform_properties=False)
            view.initialize()
            self.contact_views[arm.index] = view
            result['contact_sensor_initialization'].append({'arm': arm.index, 'sensor_paths': paths, 'filter_groups': groups, 'status': 'ready'})
        self.stream = (args.output_dir / 'trajectory.jsonl').open('w')
        self.joint_stream = (args.output_dir / 'joint_states.jsonl').open('w')
        self.ee_pose_stream = (args.output_dir / 'ee_pose.jsonl').open('w')
        self.ee_delta_stream = (args.output_dir / 'ee_delta.jsonl').open('w')
        self.next_capture = 1.0 / 30
        result.update(scene=self.metadata, environment='official', physics_dt_s=self.physics_dt, state_hz=1 / self.physics_dt, visual_overrides=visuals, scene_interface=visuals['scene_interface'], task_scope=selection['task_scope'], official_reward_scope='upstream three-mug reward not used for single-mug contract', environment_overrides=['head_camera', 'table_visual_color'], expert_implementation='t02_native_curobo_verified_pick_online_hook_v2', planning_strategy='full_nominal_carry_screen_then_measured_online_replanning' if bool(self.metadata.get('hard_layout_file')) and getattr(args, 'full_route_preflight', True) else 'pregrasp_only_then_online_curobo_after_verified_lift', planner_backend='curobo' if self.curobo_backend is not None else None)
        (args.output_dir / 'official_scene.json').write_text(json.dumps({'visuals': visuals, 'config': OmegaConf.to_container(config, resolve=True)}, indent=2, default=str) + '\n')
        (args.output_dir / 'scene_metadata.json').write_text(json.dumps(self.metadata, indent=2) + '\n')
        self.sample()

    def object_state(self, index):
        label = self.names[index]
        obj = self.native_objects[label]
        (position, quaternion) = obj.get_world_pose()
        velocity = numpy_value(obj.get_linear_velocity()).reshape(3)
        angular = numpy_value(obj.get_angular_velocity()).reshape(3)
        return {'position_m': numpy_value(position).tolist(), 'quaternion_wxyz': numpy_value(quaternion).tolist(), 'linear_velocity_m_s': velocity.tolist(), 'angular_velocity_rad_s': angular.tolist(), 'speed': float(np.linalg.norm(velocity)), 'angular_speed': float(np.linalg.norm(angular)), 'category_idx': self.metadata['objects'][label]['category_idx']}

    def configure_gripper(self, arm, item):
        settings = item['gripper']
        self.closed_grip = settings['closed_command_m']
        key = arm.robot.key
        key.write_joint_stiffness_to_sim(settings['stiffness_n_m'], joint_ids=arm.grip)
        key.write_joint_damping_to_sim(settings['damping_n_s_m'], joint_ids=arm.grip)
        key.write_joint_effort_limit_to_sim(settings['max_force_n'], joint_ids=arm.grip)
        self.result['gripper_configuration'] = settings

    def contact_forces(self, arm):
        cached = getattr(self, '_contact_force_cache', {})
        key = (self.step_count, arm.index)
        if key in cached:
            return cached[key]
        try:
            from t02_contact_signal import summarize_contacts
            view = self.contact_views[arm.index]
            values = view.get_contact_force_matrix(dt=self.physics_dt)
            if values is None:
                raise RuntimeError('No contact force matrix')
            net = None
            detail = None
            diagnostics = {}
            try:
                net = numpy_value(view.get_net_contact_forces(dt=self.physics_dt))
            except Exception as exc:
                diagnostics['net_force_error'] = str(exc)
            try:
                data = view.get_contact_force_data(dt=self.physics_dt)
                if data is not None:
                    detail = (numpy_value(data[0]), numpy_value(data[4]), numpy_value(data[5]))
            except Exception as exc:
                diagnostics['contact_data_error'] = str(exc)
            result = summarize_contacts(numpy_value(values), net, detail)
            result.update(diagnostics, observed_step=self.step_count)
        except Exception as exc:
            result = {'available': False, 'force_signal_usable': False, 'error': f'{type(exc).__name__}: {exc}'}
        self._contact_force_cache = {k: v for (k, v) in cached.items() if k[0] == self.step_count}
        self._contact_force_cache[key] = result
        return result

    def sample(self):
        robots = []
        for arm in self.arms:
            (p, r) = arm.pose()
            q = Rotation.from_matrix(r).as_quat()
            pose = np.r_[p, [q[3], q[0], q[1], q[2]]]
            previous = self.previous_ee_pose.get(arm.index)
            if previous is None:
                delta_xyz = np.zeros(3)
                delta_rotvec = np.zeros(3)
            else:
                delta_xyz = pose[:3] - previous[:3]
                q0 = Rotation.from_quat(np.roll(previous[3:], -1))
                q1 = Rotation.from_quat(np.roll(pose[3:], -1))
                delta_rotvec = (q1 * q0.inv()).as_rotvec()
            self.previous_ee_pose[arm.index] = pose.copy()
            robots.append({'joint_names': arm.names, 'positions': arm.robot.get_joint_positions().tolist(), 'velocities': arm.robot.get_joint_velocities().tolist(), 'joint_position_command': arm.commanded.tolist(), 'ee_pose_world_xyz_wxyz': pose.tolist(), 'ee_delta_world_xyz_rotvec': {'translation_m': delta_xyz.tolist(), 'rotation_rad': delta_rotvec.tolist(), 'reference': 'previous trajectory sample; first sample is zero'}, 'phase': arm.phase})
        timestamp = {'step': self.step_count, 'time_s': self.step_count * self.physics_dt}
        self.joint_stream.write(json.dumps({**timestamp, 'robots': [{'joint_names': r['joint_names'], 'positions': r['positions'], 'velocities': r['velocities'], 'joint_position_command': r['joint_position_command']} for r in robots]}) + '\n')
        self.ee_pose_stream.write(json.dumps({**timestamp, 'robots': [{'pose_world_xyz_wxyz': r['ee_pose_world_xyz_wxyz']} for r in robots]}) + '\n')
        self.ee_delta_stream.write(json.dumps({**timestamp, 'robots': [{'delta_world_xyz_rotvec': r['ee_delta_world_xyz_rotvec']} for r in robots]}) + '\n')
        self.stream.write(json.dumps({'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'robots': robots, 'objects': self.states(), 'gripper_contacts': self.contact_forces(self.arms[self.active_plan['arm']]) if hasattr(self, 'active_plan') else None}) + '\n')

    def record_depth(self, camera_name, depth):
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2 or not np.isfinite(depth).any():
            raise RuntimeError(f'{camera_name}: invalid depth image shape/data {depth.shape}')
        meta = self.depth_writer.record(camera_name, depth)
        self.depth_frame_counts[camera_name] = self.depth_writer.counts[camera_name]
        return meta

    def record_frame(self, index, depth_metadata=None):
        record = {'frame': index, 'step': self.step_count, 'time_s': self.step_count * self.physics_dt}
        if depth_metadata is not None:
            record['depth'] = depth_metadata
        self.video_index.write(json.dumps(record) + '\n')

    def step(self):
        limit = getattr(self.args, 'task_time_limit_s', None)
        if limit is not None and (self.step_count + 1) * self.physics_dt > limit + 1e-09:
            self.result['task_time_budget'] = dict(limit_s=limit, passed=False, elapsed_sim_s=self.step_count * self.physics_dt)
            raise RuntimeError(f'Task exceeds simulated time budget {limit}s')
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        capture = self.recorder is not None and (self.step_count + 1) * self.physics_dt + 1e-09 >= self.next_capture
        self.native_env.sim_step(render=capture)
        self.step_count += 1
        if getattr(self, 'seeded_hard_guard', None) is not None:
            self.seeded_hard_guard.check(check_view=capture)
        self.sample()
        if capture:
            if getattr(self.args, 'hard_layout_file', None):
                self.check_motion_view()
            self.recorder.capture(force=True)
            if self.recorder.__class__.__name__ != 'RGBVideoRecorder':
                self.video_index.write(json.dumps({'frame': self.frame_count, 'step': self.step_count, 'time_s': self.step_count * self.physics_dt}) + '\n')
            self.frame_count += 1
            self.next_capture += 1.0 / 30

    def check_motion_view(self):
        from t02_camera_layout import camera_for_layout, object_view
        data = getattr(self, 'camera_layout_data', None)
        if data is None:
            data = _public_loads(Path(self.args.hard_layout_file).read_text())
            self.camera_layout_data = data
        for obj in data['objects']:
            if obj['instance_id'] not in self.native_objects:
                continue
            (position, quaternion) = self.native_objects[obj['instance_id']].get_world_pose()
            current = dict(obj, position_m=numpy_value(position).tolist(), quaternion_wxyz=numpy_value(quaternion).tolist())
            view = object_view(current, Path(self.args.hard_layout_file).parent.parent, margin=2.0, profile=camera_for_layout(data))
            if obj['instance_id'] == 'mug0':
                from t02_camera_layout import mug_motion_view, world_vertices
                local = dict(obj, position_m=[0.0, 0.0, 0.0], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
                vertices = world_vertices(local, Path(self.args.hard_layout_file).parent.parent)
                view = dict(instance_id='mug0', **mug_motion_view(vertices, current['position_m'], rotation(current['quaternion_wxyz']), self.geometry['mugs'][str(self.metadata['objects']['mug0']['category_idx'])], camera_for_layout(data)))
            audit = self.result.setdefault('main_camera_motion_validation', dict(passed=True, checked_frames=0))
            if obj['instance_id'] == 'mug0':
                audit['edge_allowance_px'] = view['edge_allowance_px']
                audit['maximum_overflow_px'] = max(audit.get('maximum_overflow_px', 0.0), max(view['overflow_px']))
                audit['minimum_projected_bbox_visible_fraction'] = min(audit.get('minimum_projected_bbox_visible_fraction', 1.0), view['projected_bbox_visible_fraction'])
            if not view['passed']:
                audit.update(passed=False, failed_step=self.step_count, object=view)
                raise RuntimeError('Moving object outside main-camera margin: ' + obj['instance_id'])
        self.result['main_camera_motion_validation']['checked_frames'] += 1

    def setup_video(self):
        if getattr(self, 'recorder', None) is not None:
            return
        self.recorder = RGBVideoRecorder(self.native_env, self.args.output_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True, episode_writer=self)
        self.video_index = (self.args.output_dir / 'video_frames.jsonl').open('w')
        self.next_capture = self.step_count * self.physics_dt + 1.0 / 30
        self.result['camera_videos'] = self.recorder.camera_videos
        self.result['camera_frame_index'] = 'video_frames.jsonl'
        self.recorder.warmup(render_frames=10)
        if getattr(self.args, 'hard_layout_file', None):
            from t02_camera_layout import camera_for_layout, validate_live_view
            paths = dict(self.hard_clutter_paths)
            paths.update({name: obj.prim_path for (name, obj) in self.native_objects.items()})
            view = validate_live_view(self.stage, paths, profile=camera_for_layout(_public_loads(Path(self.args.hard_layout_file).read_text())))
            self.result['main_camera_validation'] = view
            if not view['passed']:
                missing = [o['instance_id'] for o in view['objects'] if not o['passed']]
                raise RuntimeError('Incomplete live main-camera view: ' + ', '.join(missing))
            self.check_motion_view()

    def run(self):
        if not self.args.audit_only:
            self.setup_video()
        super().run()

    def preview(self):
        import imageio.v2 as imageio
        for _ in range(round(2 / self.physics_dt)):
            self.step()
        self.setup_video()
        for _ in range(round(2 / self.physics_dt)):
            self.step()
        names = list(self.native_env.camera_manager.camera_names[0])
        required = ['cam_head', 'cam_left_wrist', 'cam_right_wrist']
        indices = [names.index(name) for name in required]
        self.native_env.render()
        captured = self.native_env.capture_manager.step(env_ids=[0], cam_ids=indices)
        self.result['images'] = {}
        for (index, name) in enumerate(required):
            frame = numpy_value(captured[index]['rgb'][0]['data'])[..., :3]
            if frame.dtype != np.uint8:
                frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
            destination = self.args.output_dir / (name + '.png')
            imageio.imwrite(destination, frame)
            self.result['images'][name] = destination.name
        for (name, record) in self.recorder._third_person.items():
            frame = np.asarray(record['rgb'].get_data())[..., :3]
            if frame.dtype != np.uint8:
                frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
            destination = self.args.output_dir / (name + '.png')
            imageio.imwrite(destination, frame)
            self.result['images'][name] = destination.name
        self.result.update(preview_success=True, expert_actions_executed=False)

    def close(self):
        try:
            for name in ('stream', 'joint_stream', 'ee_pose_stream', 'ee_delta_stream', 'video_index', 'recorder'):
                value = getattr(self, name, None)
                if value is not None:
                    value.close()
            if self.depth_writer is not None:
                self.depth_writer.close()
            if self.depth_frame_counts:
                self.result['camera_depth'] = {name: {'file': 'depth.parquet', 'frames': count, 'dtype': 'uint16_le', 'unit': 'millimetre', 'scale_m': 0.001, 'meaning': 'distance_to_image_plane'} for (name, count) in self.depth_frame_counts.items()}
            self.result['end_effector_pose_schema'] = {'field': 'trajectory.jsonl:robots[].ee_pose_world_xyz_wxyz', 'frame': 'Isaac Sim world', 'position_unit': 'meter', 'quaternion_order': 'wxyz'}
            self.result['end_effector_delta_schema'] = {'field': 'trajectory.jsonl:robots[].ee_delta_world_xyz_rotvec', 'translation_frame': 'Isaac Sim world; current minus previous sampled position', 'rotation': 'world-frame shortest-arc relative quaternion as rotation vector', 'position_unit': 'meter', 'rotation_unit': 'radian', 'first_sample': 'zero'}
            try:
                if not (self.args.output_dir / 'trajectory.jsonl').is_file():
                    self.result['state_export_skipped'] = 'Initialization ended before recording'
                    return
                import pyarrow as pa
                import pyarrow.parquet as pq
                rows = [_public_loads(x) for x in (self.args.output_dir / 'trajectory.jsonl').read_text().splitlines()]

                def table(kind):
                    out = {'frame_idx': list(range(len(rows))), 'timestamp': [float(x.get('time_s', 0.0)) for x in rows]}
                    for arm in ('left', 'right'):
                        vals = []
                        for row in rows:
                            robots = row.get('robots', [])
                            robot = next((r for r in robots if r.get('arm') == arm), robots[0 if arm == 'left' else 1] if len(robots) == 2 else {})
                            if kind == 'joint':
                                v = robot.get('positions', [])
                            elif kind == 'pose':
                                v = robot.get('pose_world_xyz_wxyz', robot.get('ee_pose_world_xyz_wxyz', []))
                            else:
                                d = robot.get('ee_delta_world_xyz_rotvec', {})
                                v = list(d.get('translation_m', [])) + list(d.get('rotation_rad', []))
                            vals.append(v)
                        width = max((len(v) for v in vals), default=0)
                        for j in range(width):
                            out[f'{arm}_{j}'] = [float(v[j]) if j < len(v) else 0.0 for v in vals]
                    return pa.table(out)
                pq.write_table(table('joint'), self.args.output_dir / 'joint.parquet', compression='zstd')
                pq.write_table(table('pose'), self.args.output_dir / 'ee_pose.parquet', compression='zstd')
                pq.write_table(table('delta'), self.args.output_dir / 'ee_delta.parquet', compression='zstd')
                self.result.setdefault('dataset_files', [])
                self.result['dataset_files'] += ['joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet']
            except Exception as exc:
                self.result.setdefault('failure_reasons', []).append(f'Parquet export failed: {exc}')
        finally:
            if self.native_env is not None:
                if getattr(self.args, 'generated_hard', False):
                    from core.common.hard_scene import detach_hard_scene_layer
                    detach_hard_scene_layer(self.native_env)
                self.native_env.close()
