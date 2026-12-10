"""Native scene, measured X5 motion, real cuRobo and shared synchronized storage."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.native_recording import NativeRecording
from core.common.native_x5 import NativeJointView, NativeX5Arm, numpy_value
from core.common.native_curobo import NativeCuroboBackend
from .scene import ROOT, local_assets
from .semantics import key_order
from .bootstrap import single_episode_planner

class Episode(NativeRecording):

    def __init__(self, args, app, result, layout, metadata):
        (self.args, self.repo, self.result) = (args, args.robodojo_root, result)
        self.native_env = self.stream = self.video_index = self.recorder = self.depth_writer = None
        self.step_count = self.frame_count = 0
        self.pending_controls = {}
        self._closed = False
        from omegaconf import OmegaConf
        from core.common.official_environment import load_official_config, CLEAN_TABLE_COLOR_RGB
        from core.common.official_scene import create_official_scene, DEFAULT_SCENE_PROFILE
        from .hard_reference_runtime import native_layout
        from core.common.render_sync import configure_render_sync, render_sync_diagnostics
        from task.RoboDojo.tasks.play_Xylophone import play_Xylophone

        class Task(play_Xylophone):

            def run_reward(self):
                return None
        cfg = load_official_config(self.repo, 'play_Xylophone', args.cuda_gpu, args.seed, capture_depth=True)
        configure_render_sync(cfg)
        try:
            with single_episode_planner(), local_assets(metadata['assets']) as loaded:
                (self.native_env, cfg, visuals) = create_official_scene(self.repo, 'play_Xylophone', args.cuda_gpu, args.seed, app, native_layout(layout), native_config=cfg, task_factory=Task, capture_depth=True)
            if {r['label'] for r in loaded} != {'mallet', 'xylophone'}:
                raise RuntimeError('Local assets not loaded')
            assert tuple(visuals['color_rgb']) == CLEAN_TABLE_COLOR_RGB
            self.manager = self.native_env.robot_manager
            self.manager.set_origin_endpose()
            self.manager.set_robot_init_state()
            self.stage = self.native_env.scene_manager.stage
            if 'ReferenceClutter' in layout:
                from .hard_reference_runtime import apply_reference_clutter
                result['reference_clutter'] = apply_reference_clutter(self.native_env, layout)
            if getattr(args, 'hard', False):
                from .hard_interface import apply_scene
                visuals = apply_scene(self, layout, visuals)
            self.physics_dt = float(cfg.sim.dt)
            self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
            self.robots = [NativeJointView(k) for k in self.manager.robot_key]
            self.arms = [NativeX5Arm(self, i) for i in range(2)]
            self.parking = [a.robot.get_joint_positions()[a.arm].copy() for a in self.arms]
            self.native_objects = {str(o.instance_config['label']): o for o in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()}
            geometry = {str(o.instance_config.get('label')): o for o in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').values()}
            self.xylophone = geometry['xylophone']
            self.curobo_backend = NativeCuroboBackend(self)
            item = layout['Geometry']['xylophone'][0]
            self.keys = key_order(_public_loads((ROOT / 'assets/objects/xylophone/00000/metadata.json').read_text()), item['default_pos'], item['default_ori'], item['scale'], DEFAULT_SCENE_PROFILE.camera.position, DEFAULT_SCENE_PROFILE.camera.quaternion_wxyz)
            from pxr import Usd, UsdPhysics
            colliders = [str(p.GetPath()) for p in Usd.PrimRange(self.stage.GetPrimAtPath(self.xylophone.prim_path)) if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
            result.update(physics_dt_s=self.physics_dt, state_hz=1 / self.physics_dt, video_fps=30, environment='official', source_task='play_Xylophone', visual_overrides=visuals, scene_profile=visuals['scene_interface'], camera_profile=visuals['camera_profile'], loaded_asset_overrides=loaded, robot_configs=self.configs, render_sync=render_sync_diagnostics(self.native_env), semantics=dict(instruction='Pick up the mallet and strike all eight xylophone keys from left to right.', ordering='increasing horizontal projection in shared head camera', keys=self.keys, physical_contact_required=True, lift_between_keys_required=True), xylophone_collision_paths=colliders, official_reward_used_as_physical_success=False, object_pose_commands_after_reset=0)
            if not colliders:
                raise RuntimeError('Official xylophone has no enabled physical collision mesh')
            (args.output_dir / 'official_scene.json').write_text(json.dumps(dict(config=OmegaConf.to_container(cfg, resolve=True), visuals=visuals), indent=2) + '\n')
            self.open_recording()
        except BaseException:
            self.close()
            raise

    def state(self, label):
        obj = self.native_objects[label]
        (p, q) = obj.get_world_pose()
        return dict(position_m=numpy_value(p).reshape(3).tolist(), quaternion_wxyz=numpy_value(q).reshape(4).tolist(), linear_velocity_m_s=numpy_value(obj.get_linear_velocity()).reshape(3).tolist(), angular_velocity_rad_s=numpy_value(obj.get_angular_velocity()).reshape(3).tolist())

    def step(self):
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        self.capture_after_step()

    def sample(self):
        guard = getattr(self, 'hard_guard', None)
        if guard is not None:
            guard.check()
        super().sample()

    def record_frame(self, index, depth_metadata=None):
        guard = getattr(self, 'hard_guard', None)
        if guard is not None:
            guard.check(check_view=True)
        super().record_frame(index, depth_metadata)

    def setup_video(self):
        super().setup_video()
        if getattr(self.args, 'hard', False):
            from .hard_interface import validate_camera_contract
            self.result['camera_contract_validation'] = validate_camera_contract(self)

    def run_hard_smoke(self):
        self.wait(0.25)
        self.setup_video()
        self.wait(self.args.hard_smoke_seconds)
        self.result.update(hard_smoke_passed=True, expert_collection_skipped=True, success=False)

    def wait(self, seconds):
        for _ in range(max(1, round(seconds / self.physics_dt))):
            self.step()

    def run(self):
        self.wait(0.25)
        self.setup_video()
        if self.args.mode == 'integration-check':
            arm = self.arms[0]
            goal = self.parking[0].copy()
            goal[0] += 0.1
            arm.mark('integration_curobo_joint_move')
            for _ in arm.move_joints(goal, seconds=0.5):
                self.step()
            displacement = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - self.parking[0])))
            if displacement < 0.05:
                raise RuntimeError('Diagnostic arm did not actually move')
            arm.mark('integration_return_home')
            for _ in arm.move_joints(self.parking[0], seconds=0.5):
                self.step()
            (p, r) = arm.pose()
            target = p + np.array([0.0, 0.0, 0.02])
            arm.mark('integration_curobo_pose_move')
            for _ in arm.move(target, r, seconds=0.5):
                self.step()
            arm.mark('integration_pose_return_home')
            for _ in arm.move_joints(self.parking[0], seconds=0.5):
                self.step()
            self.wait(0.3)
            errors = [float(np.max(np.abs(a.robot.get_joint_positions()[a.arm] - q))) for (a, q) in zip(self.arms, self.parking)]
            self.result.update(integration_check_passed=max(errors) < 0.02, home_return=dict(required=True, max_joint_error_rad=max(errors), passed=max(errors) < 0.02), measured_joint_displacement_rad=displacement, expert_collection_skipped=True, success=False)
            if not self.result['integration_check_passed']:
                raise RuntimeError('Return to initial pose failed')
        else:
            raise ValueError('Unsupported diagnostic mode')

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.close_recording()
        finally:
            if self.native_env is not None:
                from core.common.hard_scene import detach_hard_scene_layer
                detach_hard_scene_layer(self.native_env)
                try:
                    self.native_env.close()
                except Exception as exc:
                    text = str(exc).lower()
                    if not ('simulation view object is invalidated' in text or 'failed to get rigid body disable gravities from backend' in text):
                        raise
