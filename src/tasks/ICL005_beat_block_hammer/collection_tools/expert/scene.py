"""Native RoboDojo scene, camera capture, and cuRobo execution for T05."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy, hashlib, json, sys, os
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from ..motion_profile import motion_profile, duration
from ..attempt_diagnostics import checkpoint
ROOT = Path(__file__).resolve().parents[2]
_repo_candidates = [Path(os.environ.get('ROBODOJO_REPO', _public_path('${ROBODOJO_ROOT}'))), Path(_public_path('${ROBODOJO_ROOT}')), Path(_public_path('${ROBODOJO_ROOT}'))]
_repo_candidates += [p / 'RoboDojo' for p in ROOT.parents]
_repo_candidates += [Path(_public_path('${ROBODOJO_ROOT}'))]
REPO = next((p for p in _repo_candidates if (p / 'env_cfg').is_dir() and (p / 'task/RoboDojo/tasks').is_dir()), _repo_candidates[-1])
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
for _finder in list(sys.meta_path):
    if getattr(_finder, '__module__', '').startswith('__editable___nvidia_curobo'):
        sys.meta_path.remove(_finder)
from ..runtime_diagnostics import select_curobo_source
_curobo_root = select_curobo_source(REPO, ROOT.parents[3] / '.runtime_cache/t05_curobo_local')
CUROBO_SOURCE_ROOT = _curobo_root
if _curobo_root is not None and _curobo_root.is_dir():
    sys.path.insert(0, str(_curobo_root))
sys.path.insert(0, str(ROOT.parents[1]))

def _value(value):
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    return np.asarray(value)

def enable_native_contact_processing(settings):
    """Match IsaacLab ContactSensor's activation for our direct RigidPrim views.

    SimulationContext sets this process-local flag to True on initialization.
    Preparing USD contact reporters alone does not enable the data pipeline.
    Call after constructing the native environment so initialization cannot
    overwrite the setting again.
    """
    key = '/physics/disableContactProcessing'
    previous = settings.get(key)
    settings.set_bool(key, False)
    if settings.get(key) is not False:
        raise RuntimeError('T05 failed to enable native contact data processing')
    return dict(previous_disable_contact_processing=previous, disable_contact_processing=False, policy='enable after SimulationContext construction, before sampling native contacts')

def require_native_contact_processing(settings):
    if settings.get('/physics/disableContactProcessing') is not False:
        raise RuntimeError('T05 contact data processing is disabled; cannot validate the grasp')

@contextmanager
def contacts_enabled_before_native_spawn():
    """Enable report generation before PhysX creates the actors, in T05 only."""
    from env.robot_manager.robot_config import x5
    from env.scene_manager.objects.rigid import RigidObject
    from pxr import PhysxSchema
    original_config = x5.get_robot_config
    original_setup = RigidObject._setup_physics

    def reported_config():
        cfg = original_config()
        cfg.spawn.activate_contact_sensors = True
        cfg.spawn.articulation_props.solver_position_iteration_count = 32
        cfg.spawn.articulation_props.solver_velocity_iteration_count = 4
        return cfg

    def reported_rigid_setup(obj):
        original_setup(obj)
        prim = obj.stage.GetPrimAtPath(obj.usd_prim_path)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
    x5.get_robot_config = reported_config
    RigidObject._setup_physics = reported_rigid_setup
    try:
        yield
    finally:
        x5.get_robot_config = original_config
        RigidObject._setup_physics = original_setup

class T05Episode:

    def __init__(self, args, app, result, layout):
        from omegaconf import OmegaConf
        from core.common.official_environment import load_official_config
        from core.common.official_scene import create_official_scene, DEFAULT_SCENE_PROFILE
        from core.common.native_x5 import NativeX5Arm, NativeJointView
        from ..official_curobo import T05CuroboBackend
        cfg = load_official_config(REPO, 'sort_nesting_dolls_by_size', args.gpu, args.seed, camera_profile=DEFAULT_SCENE_PROFILE.camera, capture_depth=True)
        from task.RoboDojo.tasks.sort_nesting_dolls_by_size import SortNestingDollsBySizeCommon
        from env.environment.task_env import TaskEnv
        from ..t05_layout import official_layout

        class T05Task(SortNestingDollsBySizeCommon, TaskEnv):

            def run_reward(self):
                return None

            def gen_instruction(self, env_idx):
                return ['Use the hammer to strike the wooden block.']
        (self.args, self.result, self.layout) = (args, result, layout)
        self.repo = REPO
        self.step_count = self.frame_count = 0
        self.physics_dt = float(cfg.sim.dt)
        self.pending_controls = {}
        self.stream = self.joint_stream = self.ee_pose_stream = self.ee_delta_stream = None
        self.video_index = self.recorder = self.depth_writer = None
        self.depth_frame_counts = {}
        self.depth_signatures = {}
        self.capture_hammer_positions = []
        self.contact_stream = None
        self.contact_samples = []
        self.attachment_retained = True
        self.previous_face_local = None
        self.strike_speeds = []
        self.previous_ee_pose = {}
        self.hard_frame_states = []
        native_layout = official_layout(layout, OmegaConf.to_container(cfg.scene, resolve=True))
        (args.output_dir / 'official_layout.json').write_text(json.dumps(native_layout, indent=2) + '\n')
        from ..official_curobo import single_episode_planner_initialization
        scene_factory = create_official_scene
        scene_options = {}
        with single_episode_planner_initialization(), contacts_enabled_before_native_spawn():
            (self.native_env, cfg, visuals) = scene_factory(REPO, 'sort_nesting_dolls_by_size', args.gpu, args.seed, app, native_layout, profile=DEFAULT_SCENE_PROFILE, native_config=cfg, task_factory=T05Task, capture_depth=True, **scene_options)
        self.result['planner_warmup_policy'] = 'native single pose with eager CUDA; unused batch and alternate modes deferred'
        self.result['contact_reporting_activation'] = 'native robot spawn and rigid-object setup, before first physics step; zero report threshold'
        import carb.settings
        self.result['contact_processing'] = enable_native_contact_processing(carb.settings.get_settings())
        from isaacsim.core.api import SimulationContext
        SimulationContext.instance().get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        self.result['physics_to_usd_sync_enabled'] = True
        self.manager = self.native_env.robot_manager
        self.manager.set_origin_endpose()
        self.manager.set_robot_init_state()
        self.stage = self.native_env.scene_manager.stage
        if 'rack' in layout:
            from pxr import Usd, UsdPhysics, PhysxSchema
            racks = self.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').values()
            racks = [o for o in racks if o.instance_config.get('label') == 'hammer_rack']
            if len(racks) != 1:
                raise RuntimeError('T05 head cradle requires exactly one physical rack')
            rack_root = self.stage.GetPrimAtPath(racks[0].prim_path)
            colliders = [p for p in Usd.PrimRange(rack_root) if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
            expected_parts = len(layout['rack']['parts'])
            if len(colliders) != expected_parts:
                raise RuntimeError(f'T05 rack requires {expected_parts} separate colliders, got {len(colliders)}')
            for prim in colliders:
                api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                api.CreateRestOffsetAttr(-0.001).Set(-0.001)
                api.CreateContactOffsetAttr(0.002).Set(0.002)
            self.result['rack_collision'] = dict(parts=[str(p.GetPath()) for p in colliders], fixed_to_hammer=False, fixed_to_table=True, rigid_body='static_colliders_no_rigidbody', rest_offset_m=-0.001, contact_offset_m=0.002)
        self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
        self.robots = [NativeJointView(k) for k in self.manager.robot_key]
        self.arms = [NativeX5Arm(self, i) for i in range(len(self.robots))]
        self.parking = [a.robot.get_joint_positions()[a.arm].copy() for a in self.arms]
        objs = self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()
        self.native_objects = {str(o.instance_config.get('label')): o for o in objs if o.instance_config.get('label') in ('hammer', 'block')}
        if set(self.native_objects) != {'hammer', 'block'}:
            raise RuntimeError(f'T05 expected hammer and block, found {sorted(self.native_objects)}')
        from ..t05_assets import HAMMER_VARIANT_DIR
        actual_hammer_asset = Path(self.native_objects['hammer'].usd_path).resolve()
        if actual_hammer_asset != (HAMMER_VARIANT_DIR / 'object.usdz').resolve():
            raise RuntimeError(f'T05 loaded an incorrect hammer variant: {actual_hammer_asset}')
        self.result['loaded_hammer_asset'] = str(actual_hammer_asset)
        from ..strike_contract import verify_face_asset
        verify_face_asset()
        from isaacsim.core.prims import RigidPrim
        self.contact_view = RigidPrim(prim_paths_expr=self.native_objects['hammer'].usd_prim_path, name='t05_hammer_block_contacts', track_contact_forces=True, contact_filter_prim_paths_expr=[self.native_objects['block'].usd_prim_path], max_contact_count=256, reset_xform_properties=False, disable_stablization=False)
        self.contact_view.initialize()
        self.grasp_contact_views = {}
        for arm in self.arms:
            views = []
            for link in ('link7', 'link8'):
                view = RigidPrim(prim_paths_expr=arm.root_path + '/' + link, name=f't05_grasp_contacts_{arm.index}_{link}', track_contact_forces=True, contact_filter_prim_paths_expr=[self.native_objects['hammer'].usd_prim_path], max_contact_count=128, reset_xform_properties=False, disable_stablization=False)
                view.initialize()
                views.append(view)
            self.grasp_contact_views[arm.index] = views
        self.result['grasp_sensor_topology'] = {str(index): [dict(shapes=view._contact_view.num_shapes, filters=view._contact_view.num_filters) for view in views] for (index, views) in self.grasp_contact_views.items()}
        self.contact_stream = (args.output_dir / 'contact_samples.jsonl').open('w')
        self.native_env.attach_held_object = self.attach_held_object
        self.result.update(environment='official', task='ICL005_beat_block_hammer', planner_backend='shared_runtime.NativeCuroboBackend', camera_profile=visuals.get('camera_profile'), camera_videos=None, visual_overrides=visuals, motion_profile=dict(motion_profile(args), solver_position_iterations=32, solver_velocity_iterations=4), physics_dt_s=self.physics_dt, success_contract={'native_hammer_attachment': True, 'hammer_face_coverage': '>=0.90', 'normal_alignment_degrees': '<=10', 'impact_force_or_impulse': True, 'place_on_table': 'place_xy' in layout['manipulation'], 'working_face': 'calibrated mesh +X end', 'pair_contact': 'hammer/block only; sampled every strike physics step', 'max_face_gap_m': 0.003, 'version': 'accurate_face_force_v2', 'incoming_speed_policy': 'diagnostic_only', 'min_contact_force_n': 1.0, 'min_contact_impulse_ns': 0.002, 'max_return_joint_error_rad': 0.02, 'moving_observations': True})
        if getattr(args, 'hard', False):
            from ..hard_visuals import apply
            apply(self, native_layout['Table'])
        self.curobo_backend = T05CuroboBackend(self)
        self.stream = (args.output_dir / 'trajectory.jsonl').open('w')
        self.joint_stream = (args.output_dir / 'joint_states.jsonl').open('w')
        self.ee_pose_stream = (args.output_dir / 'ee_pose.jsonl').open('w')
        self.ee_delta_stream = (args.output_dir / 'ee_delta.jsonl').open('w')
        from core.common.lerobot_storage import DepthParquetWriter
        self.depth_writer = DepthParquetWriter(args.output_dir / 'depth.parquet')

    def close_hammer_grasp(self, arm_index, joints):
        """Close gradually and require both fingers to touch the wooden handle."""
        from ..manipulation_geometry import GRASP_LOCAL_M, MAX_HELD_GRIP_M
        import carb.settings
        require_native_contact_processing(carb.settings.get_settings())
        arm = self.arms[arm_index]
        arm.phase = 'close_hammer_grasp'
        consecutive = 0
        last_forces = [0.0, 0.0]
        steps = max(1, int(np.ceil(duration(self, 'grasp_close_s') / self.physics_dt)))
        grip = 0.044

        def finger_forces():
            return self._last_grasp_forces.copy()
        for grip in np.linspace(0.044, 0.0, steps):
            arm.command(joints, float(grip))
            self.step()
            last_forces = finger_forces()
            consecutive = consecutive + 1 if np.all(last_forces >= 0.02) else 0
            if consecutive >= 5:
                break
        if consecutive < 5:
            raise RuntimeError(f'T05 no bilateral wooden-handle contact; refusing attachment; forces={last_forces}')
        if grip > MAX_HELD_GRIP_M:
            raise RuntimeError('T05 handle pinch is wider than the preflight clearance envelope')
        for _ in range(12):
            arm.command(joints, float(grip))
            self.step()
            last_forces = finger_forces()
            if not np.all(last_forces >= 0.02):
                raise RuntimeError('T05 bilateral handle contact lost before attachment')
        self.result['grasp_contact_validation'] = dict(passed=True, finger_force_n=last_forces.tolist(), gripper_position_m=float(grip), pair='each finger / hammer wooden handle', stable_contact_steps=17)
        return float(grip)

    def _sample_grasp_contacts(self, arm_index):
        """Read each finger's shapes immediately after physics, before rendering."""
        from ..manipulation_geometry import GRASP_LOCAL_M
        from ..t05_assets import HAMMER_SCALE
        (hp, hr) = self._pose('hammer')
        result = np.zeros(2)
        details = []
        for (finger, view) in enumerate(self.grasp_contact_views[arm_index]):
            data = view.get_contact_force_data(dt=self.physics_dt)
            if data is None or any((x is None for x in data)):
                raise RuntimeError('T05 finger/hammer contact buffers unavailable')
            (forces, points, _, _, counts, starts) = map(_value, data)
            contacts = []
            for (count, start) in zip(counts.reshape(-1), starts.reshape(-1)):
                for i in range(int(start), int(start) + int(count)):
                    local = hr.T @ (points[i] - hp)
                    force = abs(float(forces.reshape(-1)[i]))
                    wood = bool(abs(local[1] - GRASP_LOCAL_M[1]) <= 0.04 * HAMMER_SCALE / 1.3 and abs(local[0]) <= 0.018 * HAMMER_SCALE / 1.3)
                    if wood:
                        result[finger] += force
                    contacts.append(dict(local_m=local.tolist(), force_n=force, wood=wood))
            details.append(dict(finger=finger, shape_counts=counts.tolist(), contacts=contacts, net_force_n=_value(view.get_net_contact_forces(dt=self.physics_dt)).tolist()))
        self._last_grasp_forces = result
        with (self.args.output_dir / 'grasp_contact_trace.jsonl').open('a') as trace:
            trace.write(json.dumps(dict(step=self.step_count, accepted_force_n=result.tolist(), fingers=details)) + '\n')

    def attach_held_object(self, arm_index, hammer_name):
        """Create a native PhysX fixed joint between link6 and hammer root."""
        from pxr import Gf, Sdf, UsdPhysics
        arm = self.arms[arm_index]
        obj = self.native_objects.get(hammer_name)
        if obj is None:
            return False
        path = Sdf.Path(f'{arm.root_path}/t05_hammer_attachment')
        (ep, er) = arm.pose()
        (hp, hr) = self._pose(hammer_name)
        (relative_position, relative_rotation) = (er.T @ (hp - ep), er.T @ hr)
        q = Rotation.from_matrix(relative_rotation).as_quat()
        joint = UsdPhysics.FixedJoint.Define(self.stage, path)
        joint.CreateJointEnabledAttr().Set(False)
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*relative_position.tolist()))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].tolist())))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0)))
        joint.CreateBody0Rel().SetTargets([Sdf.Path(f'{arm.root_path}/link6')])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(obj.usd_prim_path)])
        joint.CreateJointEnabledAttr().Set(True)
        self.held_hammer_transform = (relative_position, relative_rotation)
        (self._hammer_joint, self._held_arm) = (joint, arm_index)
        self.result['grasp_attachment'] = {'joint_path': path.pathString, 'hammer_prim': obj.usd_prim_path, 'arm_index': arm_index, 'native': True}
        return True

    def _pose(self, name):
        (p, q) = self.native_objects[name].get_world_pose()
        return (_value(p).reshape(3), Rotation.from_quat(np.roll(_value(q).reshape(4), -1)).as_matrix())

    def step(self):
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        self._sample_contact()
        for arm in self.arms:
            if arm.phase == 'close_hammer_grasp':
                self._sample_grasp_contacts(arm.index)
        robots = []
        for arm in self.arms:
            (position, rotation) = arm.pose()
            q = Rotation.from_matrix(rotation).as_quat()
            pose = np.r_[position, [q[3], q[0], q[1], q[2]]]
            previous = self.previous_ee_pose.get(arm.index)
            delta_xyz = np.zeros(3) if previous is None else pose[:3] - previous[:3]
            delta_rot = np.zeros(3) if previous is None else (Rotation.from_quat(np.roll(pose[3:], -1)) * Rotation.from_quat(np.roll(previous[3:], -1)).inv()).as_rotvec()
            self.previous_ee_pose[arm.index] = pose.copy()
            robots.append({'arm': 'left' if arm.index == 0 else 'right', 'joint_names': arm.names, 'positions': arm.robot.get_joint_positions().tolist(), 'velocities': arm.robot.get_joint_velocities().tolist(), 'joint_position_command': arm.commanded.tolist(), 'ee_pose_world_xyz_wxyz': pose.tolist(), 'ee_delta_world_xyz_rotvec': {'translation_m': delta_xyz.tolist(), 'rotation_rad': delta_rot.tolist(), 'reference': 'previous trajectory sample; first sample is zero'}, 'phase': arm.phase, 'held_object': arm.target})
        timestamp = {'step': self.step_count, 'time_s': self.step_count * self.physics_dt}
        row = {**timestamp, 'robots': robots}
        for name in ('hammer', 'block'):
            (p, rotation) = self._pose(name)
            q = Rotation.from_matrix(rotation).as_quat()
            row[name] = {'position': p.tolist(), 'quaternion': np.roll(q, 1).tolist(), 'rotation_matrix': rotation.tolist()}
        self.stream.write(json.dumps(row) + '\n')
        self.joint_stream.write(json.dumps({**timestamp, 'robots': [{k: r[k] for k in ('arm', 'joint_names', 'positions', 'velocities', 'joint_position_command')} for r in robots]}) + '\n')
        self.ee_pose_stream.write(json.dumps({**timestamp, 'robots': [{'arm': r['arm'], 'pose_world_xyz_wxyz': r['ee_pose_world_xyz_wxyz']} for r in robots]}) + '\n')
        self.ee_delta_stream.write(json.dumps({**timestamp, 'robots': [{'arm': r['arm'], 'delta_world_xyz_rotvec': r['ee_delta_world_xyz_rotvec']} for r in robots]}) + '\n')
        if self.recorder and self.step_count * self.physics_dt + 1e-09 >= self.next_capture:
            self.recorder.capture(force=True)
            self.frame_count = self.recorder.frame_count
            self.next_capture += 1 / 30

    def record_depth(self, camera_name, depth):
        depth_array = np.nan_to_num(_value(depth), nan=0.0, posinf=0.0, neginf=0.0)
        quantized = np.clip(depth_array * 1000.0, 0, 65535).astype(np.uint16)
        signatures = self.depth_signatures.setdefault(camera_name, set())
        if len(signatures) < 2:
            signatures.add(hashlib.sha256(quantized.tobytes()).hexdigest())
        meta = self.depth_writer.record(camera_name, depth)
        self.depth_frame_counts[camera_name] = self.depth_writer.counts[camera_name]
        return meta

    def record_frame(self, index, depth_metadata=None):
        self.capture_hammer_positions.append(self._pose('hammer')[0].copy())
        if getattr(self.args, 'hard', False):
            robots = []
            for arm in self.arms:
                (position, rotation) = arm.pose()
                quaternion = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
                robots.append(dict(arm='left' if arm.index == 0 else 'right', positions=arm.robot.get_joint_positions().tolist(), ee_pose_world_xyz_wxyz=np.r_[position, quaternion].tolist()))
            self.hard_frame_states.append(dict(frame=index, step=self.step_count, time_s=self.step_count * self.physics_dt, robots=robots))
        self.video_index.write(json.dumps({'frame': index, 'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'depth': depth_metadata or {}}) + '\n')

    def _run_path(self, arm, path, grip, max_hammer_center_z=None, return_quality=None):
        checkpoint(self, 'executing', phase=arm.phase, arm_index=arm.index, samples=len(path), step=self.step_count)
        first_step = self.step_count
        if return_quality is not None:
            from ..route_quality import centerline_deviation
            previous_center = self._pose('hammer')[0].copy()
            traveled = 0.0
        for joints in path:
            arm.command(joints, grip)
            self.step()
            if return_quality is not None:
                measured_center = self._pose('hammer')[0]
                traveled += float(np.linalg.norm(measured_center - previous_center))
                previous_center = measured_center.copy()
                deviation = float(centerline_deviation([measured_center], return_quality['start_center_m'], return_quality['goal_center_m'])[0])
                if deviation > return_quality['corridor_m'] + 0.005 or traveled > return_quality['path_length_limit_m'] + 0.01:
                    raise RuntimeError(f'{arm.phase}: measured hammer return detour (deviation={deviation:.6f}, length={traveled:.6f})')
            if max_hammer_center_z is not None:
                measured_height = float(self._pose('hammer')[0][2])
                if measured_height > max_hammer_center_z + 0.005:
                    raise RuntimeError(f'{arm.phase}: measured hammer height {measured_height:.6f} exceeded return-route limit {max_hammer_center_z:.6f} plus 5 mm tracking tolerance')
        self.result.setdefault('motion_execution', []).append(dict(phase=arm.phase, arm_index=arm.index, samples=len(path), duration_s=(self.step_count - first_step) * self.physics_dt))
        checkpoint(self, 'segment_completed', phase=arm.phase, arm_index=arm.index, step=self.step_count)

    def setup_video(self):
        from core.common.tiled_video_capture import RGBVideoRecorder
        self.video_index = (self.args.output_dir / 'video_frames.jsonl').open('w')
        self.recorder = RGBVideoRecorder(self.native_env, self.args.output_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True, episode_writer=self)
        self.recorder.warmup(render_frames=10)
        self.result['camera_videos'] = self.recorder.camera_videos
        self.next_capture = 0.0
        self.recorder.capture(force=True)
        self.frame_count = self.recorder.frame_count

    def validate_block_color(self):
        from ..visual_validation import validate_green_block
        import cv2
        frame = self.recorder._previous_frame.copy()
        (position, rotation) = self._pose('block')
        evidence = validate_green_block(frame, position, rotation, self.layout['block']['extents_m'], self.result['camera_profile'])
        if getattr(self.args, 'hard', False):
            from pxr import UsdShade
            from ..t05_layout import BLOCK_COLOR_RGB
            path = self.native_objects['block'].usd_prim_path
            prim = self.stage.GetPrimAtPath(path)
            (material, _) = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            shader = self.stage.GetPrimAtPath(path + '/Looks/ego2sim_color/Shader')
            rgb = shader.GetAttribute('inputs:diffuseColor').Get() if shader else None
            material_valid = bool(material and str(material.GetPath()) == path + '/Looks/ego2sim_color' and (rgb is not None) and np.allclose(rgb, BLOCK_COLOR_RGB, atol=1e-06))
            evidence.update(rendered_green_passed=evidence['passed'], rendered_green_required=False, material_rgb=None if rgb is None else list(rgb), material_validation_passed=material_valid, passed=material_valid and evidence['evaluated_pixels'] >= 30, source='actual bound USD task material plus rendered head-camera block projection', criteria='Hard: bound green task material plus >=30 projected block-top pixels; RGB greenness is diagnostic under colored lighting')
        self.result['block_color_validation'] = evidence
        cv2.imwrite(str(self.args.output_dir / 'block_color_first_frame.png'), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        (self.args.output_dir / 'block_color_validation.json').write_text(json.dumps(evidence, indent=2) + '\n')
        if not evidence['passed']:
            raise RuntimeError('T05 block appearance validation failed: ' + json.dumps(evidence))

    def return_empty_hand_to_origin(self, arm_index):
        from ..official_curobo import plan_empty_return
        from ..manipulation_geometry import tool_vertices, hammer_collision_vertices
        from core.common.asset_paths import asset_root
        arm = self.arms[arm_index]
        self.active_target_name = None
        current = np.asarray(arm.robot.get_joint_positions()[arm.arm], float)
        (position, rotation) = arm.pose()
        tool = tool_vertices(str(asset_root(self.repo)), 0.044)
        tool_bottom = float((tool @ rotation.T + position)[:, 2].min())
        (hp, hr) = self._pose('hammer')
        hammer_top = float((hammer_collision_vertices() @ hr.T + hp)[:, 2].max())
        minimum_raise = max(0.04, hammer_top + 0.02 - tool_bottom)
        (retreat, path, retreat_height, attempts) = plan_empty_return(self, arm_index, current, position, rotation, minimum_raise)
        self.result['empty_return_preflight'] = dict(passed=True, minimum_raise_m=minimum_raise, retreat_height_m=retreat_height, attempts=attempts, both_segments_before_first_command=True)
        arm.phase = retreat['phase']
        self._run_path(arm, retreat['path'], 0.044)
        phase = 'return_to_origin_after_release'
        arm.phase = phase
        self._run_path(arm, path, 0.044)
        for settle_step in range(int(np.ceil(1.25 / self.physics_dt))):
            for (index, robot_arm) in enumerate(self.arms):
                robot_arm.command(self.parking[index], 0.044)
            self.step()
            if (settle_step + 1) * self.physics_dt >= duration(self, 'home_settle_s'):
                errors = [float(np.max(abs(a.robot.get_joint_positions()[a.arm] - self.parking[i]))) for (i, a) in enumerate(self.arms)]
                speeds = [float(np.max(abs(a.robot.get_joint_velocities()[a.arm]))) for a in self.arms]
                if max(errors) <= 0.02 and max(speeds) <= 0.05:
                    break
        errors = [float(np.max(abs(a.robot.get_joint_positions()[a.arm] - self.parking[i]))) for (i, a) in enumerate(self.arms)]
        speeds = [float(np.max(abs(a.robot.get_joint_velocities()[a.arm]))) for a in self.arms]
        passed = max(errors) <= 0.02 and max(speeds) <= 0.05
        self.result['return_to_origin'] = dict(required=True, passed=passed, max_joint_error_rad=max(errors), per_arm_max_joint_error_rad=errors, per_arm_max_joint_speed_rad_s=speeds, tolerance_rad=0.02, speed_tolerance_rad_s=0.05, measured=True, target_joints_rad=[np.asarray(q).tolist() for q in self.parking], after_hammer_release=True, retreat_height_m=retreat_height)
        checkpoint(self, 'home_checked', passed=passed, step=self.step_count)
        self.result.setdefault('route_execution', []).extend([dict(phase=retreat['phase'], samples=retreat['samples']), dict(phase=phase, samples=len(path))])
        if not passed:
            raise RuntimeError('T05 measured empty-hand return-to-origin failed: ' + json.dumps(self.result['return_to_origin']))
        return max(errors)

    def run(self):
        from tasks.ICL005_beat_block_hammer.collection_tools.official_curobo import execute_hammer_grasp, preflight_hammer_strike, preflight_episode, preflight_human_episode
        self.setup_video()
        self.validate_block_color()
        if 'rack' in self.layout or self.layout['manipulation'].get('mode') == 'head_cradle':
            from ..settling import wait_for_stable_pose
            (position, rotation, report) = wait_for_stable_pose(self.step, lambda : self._pose('hammer'), self.physics_dt)
            self.result['initial_settling'] = dict(report, position_m=position.tolist(), rotation_matrix=rotation.tolist(), policy='plan from measured stable pose')
            if self.layout['randomization'].get('support_mode') == 'table_head_edge_and_handle_butt':
                expected = Rotation.from_quat(np.roll(self.layout['hammer']['orientation_wxyz'], -1)).as_matrix()
                drift_deg = float(np.degrees(Rotation.from_matrix(expected.T @ rotation).magnitude()))
                self.result['initial_settling']['orientation_drift_deg'] = drift_deg
                self.result['initial_settling']['pose_preserved'] = drift_deg <= 5.0
            if 'rack' in self.layout:
                self.result['rack_settling'] = self.result['initial_settling']
                self.layout['rack']['settled_rotation_matrix'] = rotation.tolist()
            (self.args.output_dir / 'initial_settling.json').write_text(json.dumps(self.result['initial_settling'], indent=2) + '\n')
            print('[T05] Initial hammer settled: ' + json.dumps(self.result['initial_settling']), flush=True)
            if not self.result['initial_settling'].get('pose_preserved', True):
                raise RuntimeError('Inclined initial hammer pose fell over during settling')
        if getattr(self.args, 'preview_only', False):
            self.result.update(collection_status='preview_completed', video_frames=self.frame_count, preview_only=True, steps_completed=self.step_count)
            return
        (hammer_pos, hammer_rot) = self._pose('hammer')
        (block_pos, block_rot) = self._pose('block')
        if not self.layout.get('reachability', {}).get('passed'):
            raise RuntimeError('T05 layout did not pass official-URDF reachability screening')
        arm_index = self.layout['manipulation']['arm_index']
        preflight = preflight_human_episode if 'human_correspondence' in self.layout else preflight_episode
        complete_plan = preflight(self, arm_index, hammer_pos, hammer_rot, block_pos, block_rot)
        if getattr(self.args, 'planning_only', False):
            self.result.update(collection_status='planning_completed', planning_passed=True, physical_task_executed=False, success=False, steps_completed=self.step_count, video_frames=self.frame_count)
            return
        arm_index = complete_plan['arm_index']
        execute_hammer_grasp(self, arm_index, hammer_pos, hammer_rot, hammer_name='hammer', preflight=complete_plan)
        (block_pos, block_rot) = self._pose('block')
        routes = preflight_hammer_strike(self, arm_index, block_pos, block_rot, hammer_name='hammer')
        arm = self.arms[arm_index]
        for route in routes:
            arm.phase = route['phase']
            self.result.setdefault('route_execution', []).append({'phase': route['phase'], 'samples': route['samples'], 'max_hammer_center_z_m': route.get('max_hammer_center_z_m'), 'return_quality': route.get('return_quality')})
            self._run_path(arm, route['path'], self.held_grip, max_hammer_center_z=route.get('max_hammer_center_z_m'), return_quality=route.get('return_quality'))
            if route['phase'] == 'strike_block':
                for _ in range(int(np.ceil(duration(self, 'strike_contact_hold_s') / self.physics_dt))):
                    arm.command(route['path'][-1], self.held_grip)
                    self.step()
        placed = None
        if 'place_xy' in self.layout['manipulation']:
            arm.phase = 'release_hammer_on_table'
            joints = arm.robot.get_joint_positions()[arm.arm].copy()
            for grip in np.linspace(self.held_grip, 0.044, int(np.ceil(duration(self, 'release_s') / self.physics_dt))):
                arm.command(joints, float(grip))
                self.step()
            for _ in range(int(np.ceil(0.08 / self.physics_dt))):
                arm.command(joints, 0.044)
                self.step()
            self._hammer_joint.GetJointEnabledAttr().Set(False)
            del self._held_arm
            arm.target = None
            from ..settling import wait_for_stable_pose
            (hp, hr, settled) = wait_for_stable_pose(self.step, lambda : self._pose('hammer'), self.physics_dt)
            from ..manipulation_geometry import hammer_collision_vertices, TABLE_Z
            bottom = float(np.min((hammer_collision_vertices() @ hr.T + hp)[:, 2]))
            xy_error = float(np.linalg.norm(hp[:2] - self.layout['manipulation']['place_xy']))
            placed = bool(abs(bottom - TABLE_Z) < 0.012 and xy_error < 0.04 and settled['passed'])
            self.result['table_placement'] = dict(passed=placed, hammer_bottom_m=bottom, position_m=hp.tolist(), xy_error_m=xy_error, released=True, stability=settled, release_policy='open_fingers_at_support_pose_then_detach')
            checkpoint(self, 'placement_checked', passed=placed, step=self.step_count)
            error = self.return_empty_hand_to_origin(arm_index)
        else:
            for _ in range(int(np.ceil(0.25 / self.physics_dt))):
                arm.command(self.parking[arm_index], self.held_grip)
                self.step()
            error = float(np.max(abs(arm.robot.get_joint_positions()[arm.arm] - self.parking[arm_index])))
        impact = next((x for x in self.contact_samples if x['passed']), max(self.contact_samples, key=lambda x: x.get('contact_force_n', 0.0), default={'passed': False, 'reason': 'no hammer/block working-face impact during strike'}))
        positions = np.asarray(self.capture_hammer_positions)
        motion = float(np.max(np.linalg.norm(positions - positions[0], axis=1))) if len(positions) else 0.0
        changed = [name for (name, hashes) in self.depth_signatures.items() if len(hashes) > 1]
        observations_ok = bool(motion > 0.02 and changed and (len(self.depth_signatures) == 5) and (len(set(self.depth_frame_counts.values())) == 1))
        self.result['observation_sync'] = dict(passed=observations_ok, hammer_motion_m=motion, changed_depth_cameras=changed, note='Frozen-depth regression guard; temporal alignment still requires live review')
        if placed is None:
            self.result['return_to_origin'] = dict(required=True, max_joint_error_rad=error, passed=error <= 0.02, measured=True)
        self.result['success_contract'].update(return_to_origin_required=True, rendered_green_block_required=not getattr(self.args, 'hard', False), green_block_material_required=bool(getattr(self.args, 'hard', False)))
        self.result['attachment_retained'] = self.attachment_retained
        success = bool(impact['passed'] and observations_ok and (error <= 0.02) and self.attachment_retained and (placed is None or placed) and self.result['block_color_validation']['passed'] and self.result['return_to_origin']['passed'])
        self.result.update(impact=impact, success=success, steps_completed=self.step_count, video_frames=self.frame_count, collection_status='completed')
        reasons = self.result.setdefault('failure_reasons', [])
        if not impact['passed']:
            reasons.append('working-face impact contract failed')
        if not observations_ok:
            reasons.append('observation movement/synchronization validation failed')
        if error > 0.02:
            reasons.append('measured return-to-origin failed')
        if not self.attachment_retained:
            reasons.append('hammer attachment drifted')
        if placed is False:
            reasons.append('released hammer did not settle on table at placement target')

    def _sample_contact(self):
        if not hasattr(self, '_held_arm'):
            return
        arm = self.arms[self._held_arm]
        (hp, hr) = self._pose('hammer')
        (ep, er) = arm.pose()
        (rp, rr) = self.held_hammer_transform
        position_error = float(np.linalg.norm(hp - (ep + er @ rp)))
        rotation_error = float(Rotation.from_matrix((er @ rr).T @ hr).magnitude())
        retained = position_error <= 0.005 and rotation_error <= 0.05
        diagnostic = self.result.setdefault('attachment_error_metrics', dict(max_position_error_m=0.0, max_rotation_error_rad=0.0, first_failure=None))
        diagnostic['max_position_error_m'] = max(diagnostic['max_position_error_m'], position_error)
        diagnostic['max_rotation_error_rad'] = max(diagnostic['max_rotation_error_rad'], rotation_error)
        if not retained and diagnostic['first_failure'] is None:
            diagnostic['first_failure'] = dict(step=self.step_count, phase=arm.phase, position_error_m=position_error, rotation_error_rad=rotation_error)
        self.attachment_retained = bool(self.attachment_retained and retained)
        from ..strike_contract import strike_contact_metrics, FACE_CENTER
        (bp, br) = self._pose('block')
        face_local = br.T @ (hp + hr @ FACE_CENTER - bp)
        speed = 0.0 if self.previous_face_local is None else float((self.previous_face_local[2] - face_local[2]) / self.physics_dt)
        self.previous_face_local = face_local
        if arm.phase != 'strike_block':
            self.strike_speeds.clear()
            return
        self.strike_speeds.append(speed)
        self.strike_speeds = self.strike_speeds[-3:]
        incoming_speed = max(self.strike_speeds)
        data = self.contact_view.get_contact_force_data(dt=self.physics_dt)
        if data is None or any((x is None for x in data)):
            raise RuntimeError('T05 pair-contact sensor returned no buffers')
        (forces, points, normals, separations, counts, starts) = map(_value, data)
        samples = []
        for (count, start) in zip(counts.reshape(-1), starts.reshape(-1)):
            for i in range(int(start), int(start) + int(count)):
                force = float(abs(forces.reshape(-1)[i]))
                metric = strike_contact_metrics(hp, hr, bp, br, contact_force_n=force, contact_impulse_ns=force * self.physics_dt, contact_points=[points[i]], incoming_speed_m_s=incoming_speed)
                samples.append(metric)
        record = dict(step=self.step_count, time_s=self.step_count * self.physics_dt, hammer_position=hp.tolist(), hammer_rotation=hr.tolist(), block_position=bp.tolist(), block_rotation=br.tolist(), contacts=samples, pair_contact_count=int(np.sum(counts)))
        raw = []
        for (count, start) in zip(counts.reshape(-1), starts.reshape(-1)):
            for i in range(int(start), int(start) + int(count)):
                raw.append(dict(point=points[i].tolist(), normal=normals[i].tolist(), separation_m=float(separations.reshape(-1)[i]), force_n=float(forces.reshape(-1)[i])))
        record['pair_contacts'] = raw
        self.contact_stream.write(json.dumps(record) + '\n')
        for metric in samples:
            metric.update(step=self.step_count, time_s=self.step_count * self.physics_dt)
            self.contact_samples.append(metric)

    def close(self, *, close_environment=True):
        for resource in (self.stream, self.joint_stream, self.ee_pose_stream, self.ee_delta_stream, self.contact_stream, self.video_index, self.recorder):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    pass
        if self.depth_writer is not None:
            try:
                self.depth_writer.close()
            except Exception:
                pass
        if self.depth_frame_counts:
            self.result['camera_depth'] = {name: {'file': 'depth.parquet', 'frames': count, 'dtype': 'uint16_le', 'unit': 'millimetre', 'scale_m': 0.001, 'meaning': 'distance_to_image_plane'} for (name, count) in self.depth_frame_counts.items()}
        self._export_parquets()
        if close_environment and getattr(self, 'native_env', None) is not None:
            try:
                self.native_env.close()
            except Exception:
                pass

    def _export_parquets(self):
        """Materialize the three shared-runtime state tables."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            rows = [_public_loads(x) for x in (self.args.output_dir / 'trajectory.jsonl').read_text().splitlines()]
            if getattr(self.args, 'hard', False):
                from ..hard_runtime import frame_aligned_states
                rows = frame_aligned_states(self.hard_frame_states)

            def table(kind):
                out = {'frame_idx': list(range(len(rows))), 'timestamp': [float(x.get('time_s', 0.0)) for x in rows]}
                for arm_name in ('left', 'right'):
                    vals = []
                    for row in rows:
                        robot = next((r for r in row.get('robots', []) if r.get('arm') == arm_name), {})
                        if kind == 'joint':
                            value = robot.get('positions', [])
                        elif kind == 'pose':
                            value = robot.get('ee_pose_world_xyz_wxyz', [])
                        else:
                            d = robot.get('ee_delta_world_xyz_rotvec', {})
                            value = list(d.get('translation_m', [])) + list(d.get('rotation_rad', []))
                        vals.append(value)
                    width = max((len(v) for v in vals), default=0)
                    for i in range(width):
                        out[f'{arm_name}_{i}'] = [float(v[i]) if i < len(v) else 0.0 for v in vals]
                return pa.table(out)
            pq.write_table(table('joint'), self.args.output_dir / 'joint.parquet', compression='zstd')
            pq.write_table(table('pose'), self.args.output_dir / 'ee_pose.parquet', compression='zstd')
            pq.write_table(table('delta'), self.args.output_dir / 'ee_delta.parquet', compression='zstd')
        except Exception as exc:
            self.result.setdefault('failure_reasons', []).append(f'Parquet export failed: {exc}')
