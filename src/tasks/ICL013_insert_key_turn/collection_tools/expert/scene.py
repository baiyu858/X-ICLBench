"""Measured-state insert_key_turn expert using a task-local dynamic padlock."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
from .mechanism import VERSION
from .motion_profile import motion_path
from .timing import PHYSICS_DT, VIDEO_FPS
from .grasp_geometry import GripperGeometry, candidate_grasps, grip_command, KEY_HANDLE_Z
from core.common.asset_paths import asset_root, official_object_paths
from .cooperative_backend import CooperativeBackend
from core.common.native_x5 import NativeJointView, NativeX5Arm, numpy_value
from core.common.curobo_planning import resample_path
from tasks.ICL013_insert_key_turn.collection_tools.expert.geometry import padlock_insertion_goal, quaternion_matrix_wxyz, PADLOCK_BODY_DIMENSIONS, PADLOCK_APPEARANCE_VERSION
GRIP_OPEN_M = 0.044
GRIP_CLOSED_M = 0.006
GRASP_TCP = (0.151, 0.0, -0.000244)
TRIAL_LIFT_M = 0.015
TRIAL_LIFT_MIN_M = 0.01

def load_official_layout(repo, seed):
    path = asset_root(repo) / 'Eval_Layout/RoboDojo/arx_x5/0/insert_key_0.json'
    layout = _public_loads(path.read_text())
    expected = {'key': ('Rigid', 'key'), 'slot': ('Geometry', 'key_slot')}
    for (label, (kind, category)) in expected.items():
        entries = [item for group in layout.get(kind, {}).values() for item in group if item.get('label') == label]
        if len(entries) != 1 or entries[0].get('category') != category or entries[0].get('category_idx') != 0:
            raise ValueError(f'Official layout {path} does not contain the official {label} model 00000')
    return (layout, {'path': str(path), 'sha256': __import__('hashlib').sha256(path.read_bytes()).hexdigest()})

def load_episode_layout(repo, seed, *, layout_source='generated', layout_episode=None):
    if layout_episode is not None:
        raise ValueError('Use --seed to generate an initial scene')
    layout, metadata = load_official_layout(repo, seed)
    if layout_source == 'generated':
        from core.common.seeded_scene import perturb_xy
        perturb_xy(layout, seed, ('key', 'slot'), radius=0.008)
        metadata.update(layout_policy='seeded_native_key_slot', generated_seed=seed)
    return layout, metadata

class T13CuroboBackend(CooperativeBackend):
    """Native planner with only task-intended key/slot contact exemptions."""

    def exclude_obstacle(self, name, carried, phase):
        if name.startswith('env0_geometry_key_slot_'):
            return True
        label = self.env.geometry_name_to_label.get(name, name)
        if label == carried or name == carried:
            return True
        phase = phase or ''
        if phase == 'retreat_after_release_slot' and label in ('slot', 'lock_core', 'shackle'):
            return True
        if label == 'key' and phase.startswith(('approach_key', 'grasp_key')):
            return True
        if label in ('slot', 'lock_core', 'shackle') and carried == 'slot':
            return True
        if label == 'slot' and phase.startswith(('approach_lock', 'grasp_lock')):
            return True
        if label in ('slot', 'lock_core', 'shackle') and phase.startswith(('insert_key', 'turn_key')):
            return True
        return False

class Arm(NativeX5Arm):
    TCP = GRASP_TCP

    def command(self, joints, grip=GRIP_OPEN_M):
        from .actuation_health import wake_for_target
        wake_for_target(self, joints, grip)
        return super().command(joints, grip)

    def move_pose(self, position, rotation, *, phase, carried=None, grip=GRIP_OPEN_M, seconds=1.8):
        import numpy as np
        from scipy.spatial.transform import Rotation
        self.phase = phase
        current = self.robot.get_joint_positions()[self.arm].copy()
        path = self.env.curobo_backend.plan_pose(self.index, current, np.asarray(position, dtype=float), np.asarray(rotation, dtype=float), phase, carried)
        endpoint = self.kine.fk(path[-1])
        fk_position_error = float(np.linalg.norm(endpoint[:3, 3] - position))
        fk_rotation_error = float(np.degrees(Rotation.from_matrix(np.asarray(rotation) @ endpoint[:3, :3].T).magnitude()))
        self.env.result.setdefault('planned_endpoint_checks', []).append(dict(arm=self.index, phase=phase, position_error_m=fk_position_error, rotation_error_deg=fk_rotation_error, planned_joints_rad=np.asarray(path[-1]).tolist()))
        if fk_position_error > 0.001 or fk_rotation_error > 0.5:
            raise RuntimeError(f'{phase}: native plan endpoint/world FK mismatch {fk_position_error:.6f}m/{fk_rotation_error:.3f}deg')
        path = motion_path(self.env, path, seconds, phase, carried, self.kine)
        self.env.result.setdefault('motion_routes', []).append({'arm': self.index, 'phase': phase, 'planner': 'cuRobo', 'samples': len(path), 'goal_position_m': np.asarray(position).tolist()})
        for joints in path:
            self.command(joints, grip)
            yield
        if phase.startswith('retreat_after_release'):
            settled = 0
            for _ in range(int(math.ceil(1.5 / self.env.physics_dt))):
                self.command(path[-1], grip)
                yield
                (measured_p, measured_r) = self.pose()
                position_error = float(np.linalg.norm(measured_p - position))
                rotation_error = float(np.degrees(Rotation.from_matrix(rotation @ measured_r.T).magnitude()))
                settled = settled + 1 if position_error <= 0.018 and rotation_error <= 12.0 else 0
                if settled >= max(1, int(math.ceil(0.1 / self.env.physics_dt))):
                    break
        (actual_p, actual_r) = self.pose()
        p_error = float(np.linalg.norm(actual_p - position))
        r_error = float(np.degrees(Rotation.from_matrix(rotation @ actual_r.T).magnitude()))
        self.env.result.setdefault('tracking_checks', []).append({'arm': self.index, 'phase': phase, 'position_error_m': p_error, 'rotation_error_deg': r_error, 'measured_joints_rad': self.robot.get_joint_positions()[self.arm].tolist(), 'commanded_joints_rad': self.commanded[self.arm].tolist(), 'measured_position_m': np.asarray(actual_p).tolist(), 'goal_position_m': np.asarray(position).tolist()})
        if p_error > 0.018 or r_error > 12.0:
            raise RuntimeError(f'arm {self.index} cuRobo tracking error {p_error:.4f}m/{r_error:.2f}deg at {phase}')

    def move_joints_curobo(self, goal, *, phase='return_to_origin', seconds=1.8):
        import numpy as np
        self.phase = phase
        start = self.robot.get_joint_positions()[self.arm].copy()
        path = self.env.curobo_backend.plan_joints(self.index, start, np.asarray(goal, dtype=float), phase)
        path = motion_path(self.env, path, seconds, phase, kine=self.kine)
        for joints in path:
            self.command(joints, GRIP_OPEN_M)
            yield
        settled = 0
        for _ in range(int(math.ceil(2.0 / self.env.physics_dt))):
            self.command(path[-1], GRIP_OPEN_M)
            yield
            error = float(np.max(np.abs(self.robot.get_joint_positions()[self.arm] - goal)))
            settled = settled + 1 if error < 0.05 else 0
            if settled >= int(math.ceil(0.15 / self.env.physics_dt)):
                break
        if settled < int(math.ceil(0.15 / self.env.physics_dt)):
            raise RuntimeError(f'arm {self.index} did not settle at measured home joints')

class Episode:

    def __init__(self, repo, app, args, result):
        from types import SimpleNamespace
        from omegaconf import OmegaConf
        from isaacsim.core.api import SimulationContext
        from core.common.official_scene import create_official_scene, DEFAULT_SCENE_PROFILE
        self.repo = Path(repo).resolve()
        (self.app, self.args, self.result) = (app, args, result)
        self.step_count = self.frame_count = 0
        self.recorder = self.video_index = self.stream = None
        self.modalities = None
        self.video_fps = float(VIDEO_FPS)
        self.next_capture = None
        self.native_env = None
        self.physics_dt = PHYSICS_DT
        self.pending_controls = {}
        self.stage = None
        self.curobo_backend = None
        self._closed = False
        self.planning_deadline = None
        self.result['failure_stage'] = 'layout_screening'
        (self.layout, self.layout_source) = load_episode_layout(self.repo, args.seed, layout_source=getattr(args, 'layout_source', 'generated'), layout_episode=getattr(args, 'layout_episode', None))
        (args.output_dir / 'source_layout.json').write_text(json.dumps(self.layout, indent=2) + '\n')
        from .key_stand import supported_key_layout
        metadata = _public_loads(official_object_paths(self.repo, 'key', 0, object_type='Rigid')['metadata'].read_text())
        self.replay_source = None
        success_source = getattr(args, 'replay_success', None) or getattr(args, 'replan_success_source', None)
        if success_source:
            from .replay import load_source
            loaded = load_source(success_source, args.layout_episode, self.layout)
            if getattr(args, 'replay_success', None):
                self.replay_source = loaded
            (directory, prior, _) = loaded
            adaptation = prior.get('workspace_adaptation')
            if adaptation is not None:
                from .workspace_adaptation import apply_record
                (self.layout, self.layout_source) = apply_record(self.layout, self.layout_source, adaptation)
                self.result['workspace_adaptation'] = adaptation
                (args.output_dir / 'workspace_adaptation.json').write_text(json.dumps(adaptation, indent=2) + '\n')
            (self.layout, self.key_stand_metadata) = supported_key_layout(self.layout, metadata['geometry']['aligned_bbox']['vertices'])
        elif getattr(args, 'adapt_workspace', False):
            from .workspace_adaptation import choose_layout
            (self.layout, self.layout_source, self.key_stand_metadata, adaptation) = choose_layout(self.layout, self.layout_source, self.repo, metadata['geometry']['aligned_bbox']['vertices'], args.output_dir / 'workspace_search.json', rank=getattr(args, 'workspace_rank', 0))
            self.result['workspace_adaptation'] = adaptation
            if 'human_correspondence' in self.result:
                self.result['human_correspondence']['runtime_adaptation'] = 'bounded pair transform plus upright key support; see workspace_adaptation'
            (args.output_dir / 'workspace_adaptation.json').write_text(json.dumps(adaptation, indent=2) + '\n')
        else:
            (self.layout, self.key_stand_metadata) = supported_key_layout(self.layout, metadata['geometry']['aligned_bbox']['vertices'])
        (args.output_dir / 'runtime_layout.json').write_text(json.dumps(self.layout, indent=2) + '\n')
        (args.output_dir / 'key_stand.json').write_text(json.dumps(self.key_stand_metadata, indent=2) + '\n')
        from .bimanual import BimanualState
        self.bimanual_state = BimanualState()
        self.grasp_references = {}
        self.stream = (args.output_dir / 'trajectory.jsonl').open('w')
        self.result['failure_stage'] = 'infrastructure'
        try:
            from core.common.official_environment import load_official_config
            cfg = load_official_config(self.repo, 'insert_key', args.curobo_gpu, args.seed, camera_profile=DEFAULT_SCENE_PROFILE.camera, capture_depth=True)
            cfg.sim.dt = PHYSICS_DT
            from task.RoboDojo.tasks.insert_key import InsertKeyCommon
            from env.environment.task_env import TaskEnv
            from .mechanism import INSTRUCTION
            episode = self

            class InsertKeyTurnTask(InsertKeyCommon, TaskEnv):

                def gen_instruction(self, env_idx):
                    return [INSTRUCTION]

                def close(self):
                    import sys, traceback
                    if sys.exception() is not None:
                        from .runtime_health import atomic_json
                        atomic_json(args.output_dir / 'native_close_exception.json', dict(traceback=traceback.format_exc(), stack=traceback.format_stack()))
                    return super().close()

                def _setup_scene(self, sim):
                    super()._setup_scene(sim)
                    from .grasp_contact import configure_stage_contact
                    episode.result['gripper_contact_before_physics'] = configure_stage_contact(self.stage)

                def sim_step(self, render=True):
                    super().sim_step(render=render)
                    mechanism = getattr(self, 'padlock_runtime', None)
                    if mechanism is not None:
                        mechanism.update(float(self.dt))

                def reset(self, seed=None, options=None):
                    if getattr(self, 'padlock_runtime', None) is not None:
                        raise RuntimeError('Recreate T13 Episode for each reset/seed, as the batch collector does')
                    from .key_stand import author_key_stand
                    self.key_stand_paths = author_key_stand(self.scene_manager.stage, episode.key_stand_metadata)
                    return super().reset(seed=seed, options=options)

                def run_reward(self):
                    state = getattr(self, 'padlock_state', None)
                    if state is None:
                        return {'success': False}
                    from .success import evaluate
                    return evaluate(self)

                def get_score(self):
                    return 100 if self.run_reward()['success'] else 0
            (self.native_env, cfg, visuals) = create_official_scene(self.repo, 'insert_key', args.curobo_gpu, args.seed, app, self.layout, profile=DEFAULT_SCENE_PROFILE, native_config=cfg, task_factory=InsertKeyTurnTask, capture_depth=True)
            self.native_env.bimanual_state = self.bimanual_state
            self.manager = self.native_env.robot_manager
            self.manager.set_origin_endpose()
            self.manager.set_robot_init_state()
            self.native_env.reward_manager.init_state()
            self.simulation = SimulationContext.instance()
            if self.simulation is None:
                raise RuntimeError('Official insert_key TaskEnv did not create a SimulationContext')
            self.simulation.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
            self.stage = self.native_env.scene_manager.stage
            self.world = SimpleNamespace(stage=self.stage)
            from .dataset import audit_table_material
            self.result['table_material_validation'] = audit_table_material(self.stage, visuals, args.seed)
            self.physics_dt = float(cfg.sim.dt)
            actual_dt = float(self.simulation.get_physics_dt())
            if not math.isclose(actual_dt, PHYSICS_DT, rel_tol=0, abs_tol=1e-08):
                raise RuntimeError(f'T13 simulator physics step differs from 250 Hz: {actual_dt}')
            self.result['physics_clock_readback'] = dict(physics_dt_s=actual_dt, state_hz=1 / actual_dt)
            self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
            self.robots = [NativeJointView(key) for key in self.manager.robot_key]
            if len(self.robots) != 2:
                raise RuntimeError(f'T13 requires the official dual-X5 embodiment; found {len(self.robots)} robots')
            self.native_objects = {}
            for obj in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values():
                label = str(obj.instance_config.get('label', ''))
                if label:
                    self.native_objects[label] = obj
            self.geometry_objects = {}
            self.geometry_name_to_label = {}
            for (name, obj) in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').items():
                label = str(obj.instance_config.get('label', ''))
                self.geometry_objects[label] = obj
                self.geometry_name_to_label[str(name)] = label
            if 'key' not in self.native_objects or 'slot' not in self.geometry_objects:
                raise RuntimeError('Official insert_key TaskEnv is missing the key or key_slot geometry')
            for (index, path) in enumerate(self.native_env.key_stand_paths):
                self.native_objects[f'key_stand_{index}'] = SimpleNamespace(prim_path=path)
            from pxr import Sdf
            support_layer = Sdf.Layer.CreateAnonymous()
            Sdf.CopySpec(self.stage.GetRootLayer(), '/World/T13KeyStand', support_layer, '/T13KeyStand')
            support_layer.Export(str(args.output_dir / 'key_stand.usda'))
            self.arms = [Arm(self, i) for i in range(2)]
            from .grasp_contact import configure_gripper_contact
            configure_gripper_contact(self)
            self.parking = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in self.arms]
            self.active_target_name = 'key'
            self.key_metadata = _public_loads(official_object_paths(self.repo, 'key', 0, object_type='Rigid')['metadata'].read_text())
            self.slot_metadata = _public_loads(official_object_paths(self.repo, 'key_slot', 0, object_type='Geometry')['metadata'].read_text())
            self.key_bbox = self.key_metadata['geometry']['aligned_bbox']['vertices']
            self.slot_bbox = self.slot_metadata['geometry']['aligned_bbox']['vertices']
            from .padlock import RuntimePadlock
            self.padlock = RuntimePadlock(self)
            self.native_env.padlock_runtime = self.padlock
            from .appearance import apply_key_plastic, audit_plastics
            self.result['task_appearance'] = apply_key_plastic(self.stage, self.native_objects['key'].prim_path)
            self.result['task_appearance']['validation'] = audit_plastics(self.stage, [self.native_objects['key'].prim_path, '/World/T13Padlock', '/World/T13KeyStand'])
            from .planning_geometry import object_collision_points
            self.key_collision_hull = object_collision_points(self, 'key')
            self.initial_key_pose = self.object_pose('key')
            self.initial_slot_pose = self.object_pose('slot')
            (self.goal_position, self.goal_rotation) = padlock_insertion_goal(self.initial_slot_pose[0], self.initial_slot_pose[1], self.key_bbox)
            table = self.layout['Table']
            self.table_top_z = float(table['default_pos'][2] + table['scale'][2] / 2)
            self.result.update(environment='official_with_task_local_padlock', task='insert_key_turn', planner_backend='curobo', planner_instance='native RoboDojo RobotManager planner', physics_dt_s=self.physics_dt, state_hz=1 / self.physics_dt, visual_overrides=visuals, camera_profile=visuals.get('camera_profile'), scene_profile=visuals.get('scene_interface'), source_layout=self.layout_source, success_contract_version=VERSION, success_contract={'basis': 'ordered measured insertion, clockwise core rotation, shackle opening', 'two_hands_required': True, 'handoff_required': False, 'mechanism': 'virtual keyed clutch, physical joint drives'}, environment_overrides=['task_local_dynamic_padlock', 'shared_official_camera_profile', 'shared_table_visual_color'], object_pose_commands_after_reset=0, grasp_attachment_constraints=0, handoff={'required': False}, bimanual_required=True, key_stand=self.key_stand_metadata, object_geometry={'key_dimensions_m': self.key_metadata['geometry']['bbox'], 'padlock_body_dimensions_m': list(PADLOCK_BODY_DIMENSIONS), 'padlock_shackle_closed_max_y_m': 0.084, 'padlock_appearance_version': PADLOCK_APPEARANCE_VERSION, 'keyhole_face': 'bottom end, body -Y, opposite shackle', 'target_depth_m': 0.035})
            self.gripper_geometry = GripperGeometry(self.repo)
            self.result['grasp_policy'] = dict(version='upper_handle_clear_blade_and_lock_v1', key_handle_z_m=KEY_HANDLE_Z, key_insertion_reserved_m=0.048, lock_face_z_m=0.0375, lock_face_pad_center_x_m=[-0.032, 0.032], key_grip_command_m=grip_command('key'), lock_grip_command_m=grip_command('slot'), screening='full native finger collision meshes; table/shackle/keyhole/blade checks', candidate_search='original grasps first; pinch-axis tilt and mirrored lock grips if originals fail', key_candidates=len(candidate_grasps(np.zeros(3), np.eye(3), 'key')), lock_candidates=len(candidate_grasps(np.zeros(3), np.eye(3), 'slot')))
            self.curobo_backend = T13CuroboBackend(self)
            self.result['layout_sampling'] = self.layout_source.get('layout_policy', 'official_saved_positions_with_bottom_entry_padlock_v3')
            self.result['human_episode_id'] = self.layout_source.get('episode_id')
            self.result['layout_resampled'] = False
            self.result['requires_lock_reorientation'] = self.layout_source.get('requires_lock_reorientation', False)
            if getattr(args, 'hard', False):
                from .hard import apply_scene
                visuals = apply_scene(self, visuals)
                self.result.update(visual_overrides=visuals, camera_profile=visuals.get('camera_profile'), scene_profile=visuals.get('scene_interface'))
        except BaseException:
            import traceback
            from .runtime_health import atomic_json
            atomic_json(args.output_dir / 'initialization_exception.json', dict(traceback=traceback.format_exc()))
            try:
                self.close()
            except Exception as cleanup_error:
                self.result.setdefault('cleanup_errors', []).append(str(cleanup_error))
                atomic_json(args.output_dir / 'initialization_cleanup_exception.json', dict(traceback=traceback.format_exc()))
            raise

    @staticmethod
    def pose_of(obj):
        (p, q) = obj.get_world_pose()
        return (numpy_value(p).reshape(-1, 3)[0].copy(), numpy_value(q).reshape(-1, 4)[0].copy())

    def object_pose(self, label):
        obj = self.native_objects[label] if label in self.native_objects else self.geometry_objects[label]
        return self.pose_of(obj)

    def sample(self):
        objects = {}
        for label in ('key', 'slot', 'lock_core', 'shackle'):
            (p, q) = self.object_pose(label)
            obj = self.native_objects.get(label, self.geometry_objects.get(label))
            velocity = numpy_value(obj.get_linear_velocity()).reshape(-1, 3)[0] if label in self.native_objects else [0.0, 0.0, 0.0]
            angular = numpy_value(obj.get_angular_velocity()).reshape(-1, 3)[0] if label in self.native_objects else [0.0, 0.0, 0.0]
            objects[label] = {'position_m': p.tolist(), 'quaternion_wxyz': q.tolist(), 'linear_velocity_m_s': np_array(velocity), 'angular_velocity_rad_s': np_array(angular)}
        from .trajectory import sample_robots
        if not hasattr(self, '_previous_recorded_ee'):
            self._previous_recorded_ee = {}
        row = {'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'robots': sample_robots(self.arms, self._previous_recorded_ee), 'objects': objects, 'padlock': self.padlock_state.report(), 'bimanual': self.bimanual_state.report()}
        self.stream.write(json.dumps(row) + '\n')

    def step(self):
        from core.common.fast30 import check_next_step
        check_next_step(self)
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        self.sample()
        from .hard import check_step
        check_step(self)
        if self.bimanual_state.violated:
            raise RuntimeError('Measured grasp/lift lost during bimanual insertion/turn')
        sim_time = self.step_count * self.physics_dt
        if self.recorder is not None and self.next_capture is not None and (sim_time + 1e-09 >= self.next_capture):
            self.recorder.capture(force=True)
            from .hard import check_frame
            check_frame(self)
            while self.next_capture <= sim_time + 1e-09:
                self.next_capture += 1 / self.video_fps

    def execute(self, generator):
        for _ in generator:
            self.step()

    def wait(self, seconds):
        for _ in range(max(1, int(math.ceil(seconds / self.physics_dt)))):
            self.step()

    def setup_video(self):
        from core.common.tiled_video_capture import RGBVideoRecorder
        from .dataset import EpisodeModalities
        self.video_index = (self.args.output_dir / 'video_frames.jsonl').open('w')
        self.modalities = EpisodeModalities(self)
        self.recorder = RGBVideoRecorder(self.native_env, self.args.output_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True, episode_writer=self.modalities)
        self.modalities.configure()
        self.result['camera_videos'] = self.recorder.camera_videos
        self.result['camera_frame_index'] = 'video_frames.jsonl'
        self.result['video_fps'] = self.video_fps
        for _ in range(32):
            self.native_env.render()
        self.recorder.capture(force=True)
        from .hard import check_frame
        check_frame(self)
        self.result['video_start_step'] = self.step_count
        self.next_capture = self.step_count * self.physics_dt + 1 / self.video_fps

    def check_planning_budget(self, phase):
        from .planning_budget import check_budget
        check_budget(self, phase)

    def _grasp_candidates(self, arm, object_pose, prefix, label='key', *, return_all=False):
        from scipy.spatial.transform import Rotation
        (p_obj, q_obj) = object_pose
        r_obj = quaternion_matrix_wxyz(q_obj)
        candidates = candidate_grasps(p_obj, r_obj, label)
        geometry_reports = {}
        reports = []
        if return_all:
            from .grasp_search import audited_candidates
            (candidates, geometry_reports, rejected) = audited_candidates(self, p_obj, r_obj, label)
            reports = list(rejected)
            from .grasp_contact import diverse_grasp_order
            candidates = diverse_grasp_order(candidates)
        original_count = 2 if label == 'key' else 6
        deadline = getattr(self, 'planning_deadline', None)
        local_deadline = time.monotonic() + max(0.0, deadline - time.monotonic()) * 0.25 if return_all and deadline is not None else None
        for (candidate_index, (name, pinch, tool_r, pinch_width)) in enumerate(candidates):
            feasible_count = sum((item['feasible'] for item in reports))
            if return_all and (feasible_count >= (6 if label == 'key' else 4) or (local_deadline is not None and time.monotonic() >= local_deadline)):
                break
            self.check_planning_budget(prefix)
            if not return_all and candidate_index == original_count and any((item['feasible'] for item in reports)):
                break
            grasp_p = pinch - tool_r @ np.asarray(GRASP_TCP)
            approach_p = grasp_p - tool_r[:, 0] * 0.08
            contact_grip = max(0.0, (pinch_width - 0.0008) / 2)
            if name in geometry_reports:
                geometry = geometry_reports[name]
            else:
                checks = []
                for distance in (0.08, 0.04, 0.0):
                    for grip in (GRIP_OPEN_M,) if distance else (GRIP_OPEN_M, contact_grip):
                        check = self.gripper_geometry.audit(grasp_p - tool_r[:, 0] * distance, tool_r, p_obj, r_obj, label, table_z=self.table_top_z, key_tip_z=float(np.min(np.asarray(self.key_bbox)[:, 2])), grips=(grip,))
                        checks.append(check)
                bad = next((check for check in checks if not check['passed']), None)
                if bad:
                    reports.append(dict(name=name, feasible=False, reason=bad['reason'], geometry_validation=bad))
                    continue
                geometry = dict(passed=True, minimum_blade_clearance_m=min((c['minimum_blade_clearance_m'] for c in checks if c['minimum_blade_clearance_m'] is not None), default=None))
            current = arm.robot.get_joint_positions()[arm.arm].copy()
            try:
                approach = self.curobo_backend.plan_pose(arm.index, current, approach_p, tool_r, prefix + '_pregrasp')
                grasp = self.curobo_backend.plan_pose(arm.index, approach[-1], grasp_p, tool_r, prefix + '_contact')
                cost = float(np.linalg.norm(np.diff(np.vstack((current, approach, grasp)), axis=0), axis=1).sum())
                if return_all:
                    from .cooperative import object_tcp
                    from .route_repair import lift_goal
                    relative = (tool_r.T @ (p_obj - grasp_p), tool_r.T @ r_obj)
                    end = grasp[-1].copy()
                    lift_height = (0.095 if r_obj[2, 2] < -0.5 else 0.135) if label == 'slot' else 0.115
                    with self.curobo_backend.prediction(attachments={label: relative}, grips={arm.index: contact_grip}):
                        for (height, phase) in [(0.015, 'trial_lift_' + ('lock' if label == 'slot' else 'key') + '_preflight'), (lift_height, 'clear_table_with_lock_preflight' if label == 'slot' else 'lift_key_preflight')]:
                            lifted = p_obj + np.array([0.0, 0.0, height]) if height == 0.015 else lift_goal(self, arm, label, p_obj, r_obj, height)
                            (target, rotation) = object_tcp(lifted, r_obj, relative)
                            path = self.curobo_backend.plan_pose(arm.index, end, target, rotation, phase, label)
                            end = path[-1].copy()
                if label == 'slot':
                    if name.startswith('lock_balanced_'):
                        penalty = 0.0
                    elif 'adaptive' in name:
                        penalty = 8.0
                    elif name.startswith('lock_side'):
                        penalty = 2.0
                    else:
                        penalty = 4.0
                    cost += penalty
                elif '_tilt_' in name:
                    cost += 0.025 * abs(float(name.rsplit('_', 1)[-1]))
                reports.append(dict(name=name, rotation=tool_r, object_position=p_obj.copy(), object_rotation=r_obj.copy(), grasp_position=grasp_p, grasp_end=grasp[-1].copy(), contact_grip_m=contact_grip, approach_position=approach_p, cost=cost, feasible=True, geometry_validation=geometry, pinch_point_object_m=(r_obj.T @ (pinch - p_obj)).tolist()))
            except RuntimeError as exc:
                reports.append(dict(name=name, feasible=False, reason=str(exc)))
        self.result.setdefault('grasp_route_search', []).append(dict(arm=arm.index, object=label, phase=prefix, candidates=[{k: v for (k, v) in item.items() if k not in ('rotation', 'grasp_position', 'approach_position', 'grasp_end')} for item in reports]))
        feasible = [item for item in reports if item['feasible']]
        if not feasible:
            raise RuntimeError(f'No cuRobo grasp route for {label} with arm {arm.index}')
        return sorted(feasible, key=lambda item: item['cost']) if return_all else min(feasible, key=lambda item: item['cost'])

    def _acquire_object(self, arm, label):
        prefix = 'key' if label == 'key' else 'lock'
        choice = getattr(self, 'preflight_grasps', {}).get(label)
        if choice is None:
            choice = self._grasp_candidates(arm, self.object_pose(label), 'approach_' + prefix, label)
        self.result.setdefault('attempted_grasps', {})[label] = dict(arm=arm.index, name=choice.get('name'), expected_contact_grip_m=choice['contact_grip_m'])
        from .grasp_contact import attained_grasp_targets, wait_grip_convergence
        (approach, grasp, rotation) = attained_grasp_targets(choice, *self.object_pose(label))
        self.execute(arm.move_pose(approach, rotation, phase='approach_' + prefix))
        (_, grasp, rotation) = attained_grasp_targets(choice, *self.object_pose(label))
        self.execute(arm.move_pose(grasp, rotation, phase='grasp_' + prefix))
        self._audit_live_grasp(arm, label, 'before_close')
        arm.target = label
        start_grip = float(np.mean(arm.robot.get_joint_positions()[arm.grip]))
        for target in np.linspace(start_grip, grip_command(label), 25)[1:]:
            arm.command(arm.robot.get_joint_positions()[arm.arm], float(target))
            self.wait(0.0125)
        wait_grip_convergence(self, arm, label, choice['contact_grip_m'])
        self._audit_live_grasp(arm, label, 'after_close')
        (p0, q0) = self.object_pose(label)
        (rel_p, rel_r) = self._object_in_tool(arm, p0, q0)
        self.grasp_references[label] = (arm.index, rel_p.copy(), rel_r.copy())
        self._move_object(arm, p0 + np.array([0.0, 0.0, TRIAL_LIFT_M]), quaternion_matrix_wxyz(q0), rel_p, rel_r, phase='trial_lift_' + prefix, seconds=1.2, carried=label)
        (p1, _) = self.object_pose(label)
        delta = p1 - p0
        trial = dict(arm=arm.index, object=label, requested_lift_m=TRIAL_LIFT_M, measured_lift_m=float(delta[2]), xy_drift_m=float(np.linalg.norm(delta[:2])))
        trial['passed'] = trial['measured_lift_m'] >= TRIAL_LIFT_MIN_M and trial['xy_drift_m'] <= 0.01
        self.result.setdefault('grasp_trials', []).append(trial)
        if not trial['passed']:
            raise RuntimeError(f'{label} failed measured trial lift: {trial}')
        self.wait(0.15)
        self._audit_live_grasp(arm, label, 'after_trial_lift')
        (rel_p, rel_r) = self._object_in_tool(arm, *self.object_pose(label))
        self.grasp_references[label] = (arm.index, rel_p.copy(), rel_r.copy())
        self.result.setdefault('measured_grasps', {})[label] = dict(arm=arm.index, position_object_in_tool_m=rel_p.tolist(), rotation_object_in_tool=rel_r.tolist())
        return (rel_p, rel_r)

    def _audit_live_grasp(self, arm, label, phase):
        (p, q) = self.object_pose(label)
        (tool_p, tool_r) = arm.pose()
        check = self.gripper_geometry.audit(tool_p, tool_r, p, quaternion_matrix_wxyz(q), label, table_z=self.table_top_z, key_tip_z=float(np.min(np.asarray(self.key_bbox)[:, 2])), grips=arm.robot.get_joint_positions()[arm.grip].tolist())
        self.result.setdefault('live_grasp_geometry_checks', []).append(dict(arm=arm.index, object=label, phase=phase, **check))
        if not check['passed']:
            raise RuntimeError(f'{label} unsafe grasp geometry ({phase}): {check}')

    def observe_bimanual(self, dt):
        from scipy.spatial.transform import Rotation
        observations = {}
        for (label, (index, ref_p, ref_r)) in self.grasp_references.items():
            arm = self.arms[index]
            (p, q) = self.object_pose(label)
            (rel_p, rel_r) = self._object_in_tool(arm, p, q)
            r = quaternion_matrix_wxyz(q)
            if label == 'key':
                vertices = np.asarray(self.key_bbox)
                support_top = self.key_stand_metadata['table_z_m'] + 0.014
            else:
                (w, l, h) = PADLOCK_BODY_DIMENSIONS
                vertices = np.array([[x, y, z] for x in (-w / 2, w / 2) for y in (-l / 2, l / 2) for z in (0, h)])
                support_top = self.table_top_z
            clearance = float(((r @ vertices.T).T + p)[:, 2].min() - support_top)
            fingers = arm.robot.get_joint_positions()[arm.grip]
            observations[label] = dict(arm=index, registered=True, clearance_m=clearance, position_drift_m=float(np.linalg.norm(rel_p - ref_p)), angle_drift_deg=float(np.degrees(Rotation.from_matrix(rel_r @ ref_r.T).magnitude())), gripper_closed=bool(np.isfinite(fingers).all() and max(fingers) < GRIP_OPEN_M - 0.002 and np.allclose(arm.commanded[arm.grip], grip_command(label), atol=0.0001)))
            if label == 'key':
                free = self.gripper_geometry.free_blade_length(*arm.pose(), p, r, fingers, float(np.min(np.asarray(self.key_bbox)[:, 2])))
                observations[label].update(free_insertion_length_m=free, reserved_segment_clear=free >= 0.048)
        return self.bimanual_state.update(dt, observations, time_s=self.step_count * self.physics_dt)

    @staticmethod
    def _object_in_tool(arm, obj_position, obj_quaternion_wxyz):
        (tcp_p, tcp_r) = arm.pose()
        obj_rotation = quaternion_matrix_wxyz(obj_quaternion_wxyz)
        return (tcp_r.T @ (obj_position - tcp_p), tcp_r.T @ obj_rotation)

    def _move_object(self, arm, goal_position, goal_rotation, rel_p, rel_r, *, phase, seconds=2.0, grip=None, carried='key'):
        if grip is None:
            grip = grip_command(carried)
        tcp_r = goal_rotation @ rel_r.T
        tcp_p = goal_position - tcp_r @ rel_p
        self.execute(arm.move_pose(tcp_p, tcp_r, phase=phase, carried=carried, grip=grip, seconds=seconds))

    def _park(self, arm):
        self.execute(arm.move_joints_curobo(self.parking[arm.index]))

    def _retreat_and_park(self, arm):
        from .cleanup import retreat_and_park
        arm.target = None
        retreat_and_park(self, arm)

    def _tabletop_handoff_pose(self):
        import numpy as np
        (p, q) = self.initial_key_pose
        r = quaternion_matrix_wxyz(q)
        (slot_p, _) = self.initial_slot_pose
        point = (p + slot_p) / 2
        vertices = np.asarray(self.key_bbox, dtype=float)
        z_offsets = (r @ vertices.T).T[:, 2]
        point[2] = self.table_top_z + 0.002 - float(z_offsets.min())
        return (point, r)

    def _release(self, arm):
        arm.command(arm.robot.get_joint_positions()[arm.arm], GRIP_OPEN_M)
        self.wait(0.5)

    def run(self):
        self.sample()
        self.wait(0.5)
        if self.replay_source is not None:
            if self.args.record_video:
                self.setup_video()
            from .replay import execute
            return execute(self)
        budget = float(getattr(self.args, 'preflight_timeout', 300.0))
        self.result['preflight_timeout_s'] = budget
        self.result['failure_stage'] = 'pickup_preflight'
        self.planning_deadline = time.monotonic() + budget
        pairs = []
        key_position = self.object_pose('key')[0]
        lock_position = self.object_pose('slot')[0]
        order = sorted((0, 1), key=lambda i: float(np.linalg.norm(key_position[:2] - self.arms[i].kine.base[:2, 3]) + np.linalg.norm(lock_position[:2] - self.arms[1 - i].kine.base[:2, 3])))
        global_deadline = self.planning_deadline
        self.planning_global_deadline = global_deadline
        for (assignment_index, key_index) in enumerate(order):
            lock_index = 1 - key_index
            self.planning_deadline = time.monotonic() + max(0.0, global_deadline - time.monotonic()) / (len(order) - assignment_index)
            self.planning_budget_scope = 'assignment'
            self.planning_completion_deadline = global_deadline - (min(45.0, budget * 0.15) if assignment_index == 0 else 0.0)
            try:
                adaptive = getattr(self.args, 'adapt_workspace', False)
                self.planning_stage = 'pickup_preflight'
                self.result['failure_stage'] = self.planning_stage
                key_choice = self._grasp_candidates(self.arms[key_index], self.object_pose('key'), 'approach_key', 'key', return_all=adaptive)
                lock_choice = self._grasp_candidates(self.arms[lock_index], self.object_pose('slot'), 'approach_lock', 'slot', return_all=adaptive)
                if adaptive:
                    self.planning_stage = 'complete_route_preflight'
                    self.result['failure_stage'] = self.planning_stage
                    from .route_preflight import select_preflight_pair
                    (key_choice, lock_choice) = select_preflight_pair(self, self.arms[key_index], self.arms[lock_index], key_choice, lock_choice)
                pairs.append((key_choice['cost'] + lock_choice['cost'], key_index, lock_index))
                if not hasattr(self, 'preflight_choices'):
                    self.preflight_choices = {}
                self.preflight_choices[key_index] = {'key': key_choice, 'slot': lock_choice}
                if adaptive:
                    break
            except (RuntimeError, TimeoutError) as exc:
                self.result.setdefault('assignment_failures', []).append(str(exc))
                self.result.setdefault('assignment_failure_details', []).append(dict(key_arm=key_index, lock_arm=lock_index, stage=self.result.get('failure_stage'), reason=str(exc)))
            finally:
                self.planning_deadline = global_deadline
        if not pairs:
            details = self.result.get('assignment_failure_details', [])
            self.result['failure_stage'] = 'complete_route_preflight' if any(('complete_route' in x['stage'] for x in details)) else self.result['failure_stage']
            raise RuntimeError('No complete feasible bimanual route: ' + '; '.join((f"key arm {x['key_arm']}, lock arm {x['lock_arm']}, {x['stage']}: {x['reason']}" for x in details)))
        self.planning_deadline = None
        (_, key_index, lock_index) = min(pairs)
        (arm, lock_arm) = (self.arms[key_index], self.arms[lock_index])
        if getattr(self.args, 'adapt_workspace', False):
            self.preflight_grasps = self.preflight_choices[key_index]
        self.result['arm_assignment'] = dict(key_arm=key_index, lock_arm=lock_index, two_hands_required=True, selection='first complete native-checked route, nearest-hand order' if getattr(self.args, 'adapt_workspace', False) else 'minimum feasible sum of opposite-hand pickup routes')
        if getattr(self.args, 'preflight_only', False):
            self.result.update(preflight_only=True, preflight_passed=True, success=False, failure_stage=None)
            return
        if self.args.record_video:
            self.setup_video()

        def pickup_lock():
            self.result['failure_stage'] = 'lock_pickup'
            relative = self._acquire_object(lock_arm, 'slot')
            (p, q) = self.object_pose('slot')
            lock_lift = 0.08 if quaternion_matrix_wxyz(q)[2, 2] < -0.5 else 0.12
            from .route_repair import lift_goal
            goal = lift_goal(self, lock_arm, 'slot', p, quaternion_matrix_wxyz(q), lock_lift)
            self._move_object(lock_arm, goal, quaternion_matrix_wxyz(q), *relative, phase='clear_table_with_lock', seconds=1.8, carried='slot')

        def pickup_key():
            self.result['failure_stage'] = 'key_pickup'
            relative = self._acquire_object(arm, 'key')
            (p, q) = self.object_pose('key')
            from .route_repair import lift_goal
            goal = lift_goal(self, arm, 'key', p, quaternion_matrix_wxyz(q), 0.1)
            self._move_object(arm, goal, quaternion_matrix_wxyz(q), *relative, phase='lift_key', seconds=1.4, carried='key')
        order = getattr(self, 'preflight_grasps', {}).get('key', {}).get('pickup_order', 'lock_first')
        self.result['pickup_order'] = order
        staged = getattr(self, 'preflight_grasps', {}).get('key', {}).get('stage_first_object', False)

        def stage_first_object(label, holding_arm):
            if not staged:
                return
            from .route_preflight import staging_goal
            (p, q) = self.object_pose(label)
            relative = self._object_in_tool(holding_arm, p, q)
            goal = staging_goal(holding_arm, p)
            self.result['failure_stage'] = 'first_object_staging'
            self._move_object(holding_arm, goal, quaternion_matrix_wxyz(q), *relative, phase='stage_' + ('key' if label == 'key' else 'lock'), seconds=1.8, carried=label)
            self.result['first_object_staging'] = dict(object=label, arm=holding_arm.index, goal_position_m=goal.tolist())
        if order == 'key_first':
            pickup_key()
            stage_first_object('key', arm)
            pickup_lock()
        else:
            pickup_lock()
            stage_first_object('slot', lock_arm)
            pickup_key()
        from .cooperative import search, execute_alignment
        self.wait(0.15)
        self.result['failure_stage'] = 'measured_cooperative_planning'
        cooperative_plan = search(self, arm, lock_arm)
        for alignment_attempt in range(3):
            try:
                self.result['failure_stage'] = 'measured_alignment'
                execute_alignment(self, arm, lock_arm, cooperative_plan)
                break
            except RuntimeError as exc:
                if self.bimanual_state.violated or alignment_attempt == 2:
                    raise
                self.result.setdefault('alignment_retries', []).append(dict(attempt=alignment_attempt, reason=str(exc), rejected_presentation=self.result.get('cooperative_selection')))
                self.wait(0.15)
                self.result['failure_stage'] = 'measured_cooperative_planning'
                cooperative_plan = search(self, arm, lock_arm)
        self.result['failure_stage'] = 'axial_insertion'
        from .axial_insertion import execute_insertion
        execute_insertion(self, arm)
        self.result['failure_stage'] = 'key_turn'
        self.wait(0.2)
        if not self.padlock_state.engaged:
            raise RuntimeError('Key did not achieve measured full insertion; refusing to turn')
        from .key_turn import execute_turn
        execute_turn(self, arm)
        self.wait(0.35 if getattr(self.args, 'execution_profile', None) == 'fast30' else 0.75)
        self.finish_task(arm, lock_arm)

    def finish_task(self, arm, lock_arm):
        self.result['final_key_pose'] = self.pose_record('key')
        mechanism_outcome = self._evaluate_success()
        if all((value for (name, value) in mechanism_outcome['success_checks'].items() if name not in ('lock_on_table', 'grippers_open', 'arms_parked'))):
            self.result['failure_stage'] = 'post_unlock_setdown'
            from .cleanup import execute_cleanup
            execute_cleanup(self, arm, lock_arm)
        outcome = self._evaluate_success()
        self.result.update(outcome)
        if outcome.get('success'):
            self.result['failure_stage'] = None
        self.result['score'] = 100 if outcome['success'] else 0
        if not outcome['success']:
            self.result.setdefault('failure_reasons', []).append('Bimanual held insertion / clockwise core turn / physical shackle opening did not all pass')

    def pose_record(self, label):
        (p, q) = self.object_pose(label)
        return {'position_m': p.tolist(), 'quaternion_wxyz': q.tolist()}

    def _evaluate_success(self):
        from tasks.ICL013_insert_key_turn.collection_tools.expert.success import evaluate
        return evaluate(self)

    def close(self):
        if self._closed:
            return
        self._closed = True
        errors = []
        for item in (self.recorder, self.modalities, self.video_index, self.stream):
            if item is not None:
                try:
                    item.close()
                except Exception as exc:
                    errors.append(str(exc))
        if self.native_env is not None:
            try:
                self.native_env.close()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError('; '.join(errors))

def np_array(value):
    return [float(x) for x in value]
