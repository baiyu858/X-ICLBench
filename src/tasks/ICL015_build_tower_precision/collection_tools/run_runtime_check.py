"""Diagnostic official scene + real cuRobo motion + shared synchronized dataset check.

This is infrastructure validation, not a tower-building expert or training episode.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import argparse, json, copy, sys, os, traceback
from datetime import datetime
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
from runtime_scene import prepare_episode, local_asset_loading
from core.common.native_recording import NativeRecording
from core.common.native_x5 import NativeX5Arm, NativeJointView, numpy_value
from core.common.native_curobo import NativeCuroboBackend
from core.common.motion_quality import bounded_robot, check_path, timed_path
from core.common.curobo_planning import quaternion

class Backend(NativeCuroboBackend):

    def initialize_motion_scene(self):
        original = self.planner.robot_cfg
        limited = copy.deepcopy(original)
        config = limited['robot_cfg']['kinematics']
        path = self.env.args.output_dir / 'bounded_x5.urdf'
        self.route_bounds = bounded_robot(config['urdf_path'], path, joint_speed=1.0)
        config['urdf_path'] = str(path)
        try:
            self.planner.robot_cfg = limited
            super().initialize_motion_scene()
        finally:
            self.planner.robot_cfg = original

class Episode(NativeRecording):

    def __init__(self, args, app, result, layout, metadata):
        (self.args, self.repo, self.result) = (args, args.robodojo_root, result)
        self.native_env = self.stream = self.video_index = self.recorder = self.depth_writer = None
        self.step_count = self.frame_count = 0
        self.motion_limits = {'joint_speed': 1.0, 'ee_speed': 0.2}
        self.closed = False
        try:
            from core.common.asset_paths import configure_native_asset_paths
            from core.common.official_scene import create_official_scene
            from core.common.official_environment import CLEAN_TABLE_COLOR_RGB
            from isaacsim.core.api import SimulationContext
            from omegaconf import OmegaConf
            sys.path.insert(0, str(self.repo))
            configure_native_asset_paths(self.repo)
            with local_asset_loading(metadata['assets']) as loaded:
                (self.native_env, cfg, visuals) = create_official_scene(self.repo, 'build_tower', args.render_gpu, args.seed, app, layout, capture_depth=True)
            assert set((x['label'] for x in loaded)) == set(metadata['assets'])
            assert tuple(visuals['color_rgb']) == CLEAN_TABLE_COLOR_RGB
            self.manager = self.native_env.robot_manager
            self.manager.set_origin_endpose()
            self.manager.set_robot_init_state()
            self.native_env.reward_manager.init_state()
            self.stage = self.native_env.scene_manager.stage
            self.physics_dt = float(cfg.sim.dt)
            SimulationContext.instance().get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
            self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
            self.robots = [NativeJointView(k) for k in self.manager.robot_key]
            self.pending_controls = {}
            self.native_objects = {str(o.instance_config['label']): o for o in self.native_env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()}
            assert set(self.native_objects) == set(metadata['assets'])
            self.parking = [r.get_joint_positions()[[r.dof_names.index(f'joint{i}') for i in range(1, 7)]].copy() for r in self.robots]
            self.arms = [NativeX5Arm(self, i) for i in range(2)]
            for arm in self.arms:
                arm.gripper_target = float(arm.robot.get_joint_positions()[arm.grip[0]])
            if getattr(args, 'hard', False):
                from core.common.task_hard import apply_scene
                visuals = apply_scene(self, 'ICL015_build_tower_precision', visuals)
            result.update(physics_dt_s=self.physics_dt, state_hz=1 / self.physics_dt, video_fps=30, camera_profile=visuals['camera_profile'], visual_overrides=visuals, scene_profile=visuals['scene_interface'], loaded_assets=loaded, robot_configs=self.configs, environment='official_build_tower', planner_backend='curobo', expert_collection_skipped=True, expert_data_eligible=False, tower_task_success_claimed=False)
            (args.output_dir / 'official_scene.json').write_text(json.dumps({'config': OmegaConf.to_container(cfg, resolve=True), 'visuals': visuals}, indent=2) + '\n')
            self.open_recording()
        except BaseException:
            self.close()
            raise

    def pose(self, label):
        (p, q) = self.native_objects[label].get_world_pose()
        return (numpy_value(p).reshape(3), Rotation.from_quat(np.roll(numpy_value(q).reshape(4), -1)).as_matrix())

    def state(self, label):
        obj = self.native_objects[label]
        (p, r) = self.pose(label)
        return {'position_m': p.tolist(), 'quaternion_wxyz': quaternion(r), 'linear_velocity_m_s': numpy_value(obj.get_linear_velocity()).reshape(3).tolist(), 'angular_velocity_rad_s': numpy_value(obj.get_angular_velocity()).reshape(3).tolist()}

    def step(self):
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        if getattr(self, 'hard_guard', None) is not None:
            capture = self.recorder is not None and self.step_count * self.physics_dt + 1e-9 >= self.next_capture
            self.hard_guard.check(check_view=capture)
        self.capture_after_step()

    def follow(self, index, path, phase):
        arm = self.arms[index]
        arm.mark(phase)
        check_path(path, arm.kine, self.curobo_backend.route_bounds, phase)
        for q in timed_path(path, arm.kine, self.physics_dt, round(0.75 / self.physics_dt), **self.motion_limits):
            arm.command(q, arm.gripper_target)
            self.step()

    def camera_bounds(self):
        from pxr import Usd, UsdGeom, Gf
        paths = [str(p.GetPath()) for p in self.stage.Traverse() if p.IsA(UsdGeom.Camera) and 'cam_head' in str(p.GetPath())]
        assert len(paths) == 1, paths
        cam = UsdGeom.Camera(self.stage.GetPrimAtPath(paths[0])).GetCamera(Usd.TimeCode.Default())
        view = cam.frustum.ComputeViewMatrix()
        proj = cam.frustum.ComputeProjectionMatrix()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        margins = {}
        for (label, obj) in self.native_objects.items():
            b = cache.ComputeWorldBound(self.stage.GetPrimAtPath(obj.prim_path)).ComputeAlignedBox()
            uv = []
            for i in range(8):
                v = view.Transform(b.GetCorner(i))
                assert v[2] < 0
                ndc = proj.Transform(v)
                uv.append([(ndc[0] + 1) * 320, (1 - ndc[1]) * 240])
            uv = np.array(uv)
            margins[label] = float(min(uv[:, 0].min(), 639 - uv[:, 0].max(), uv[:, 1].min(), 479 - uv[:, 1].max()))
        assert min(margins.values()) >= 16, margins
        self.result['runtime_head_camera_bounds'] = {'passed': True, 'path': paths[0], 'minimum_margin_px': min(margins.values()), 'objects': margins, 'robot_occlusion_checked': False}

    def run(self):
        self.setup_video()
        self.camera_bounds()
        self.result['initial_states'] = {k: self.state(k) for k in self.native_objects}
        for _ in range(round(0.3 / self.physics_dt)):
            self.step()
        self.curobo_backend = Backend(self)
        arm = self.arms[0]
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        goal = current.copy()
        goal[0] += 0.03
        path = self.curobo_backend.plan_joints(0, current, goal, 'runtime_check_outbound')
        self.follow(0, path, 'runtime_check_outbound')
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        path = self.curobo_backend.plan_joints(0, current, self.parking[0], 'runtime_check_return')
        self.follow(0, path, 'runtime_check_return')
        for _ in range(round(0.3 / self.physics_dt)):
            self.step()
        error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - self.parking[0])))
        assert error < 0.03, error
        self.result['curobo_motor_check'] = {'passed': True, 'joint_motion_rad': 0.03, 'max_return_error_rad': error, 'planning_fallback_used': False}
        self.camera_bounds()
        self.result['final_states'] = {k: self.state(k) for k in self.native_objects}
        self.result['runtime_check_passed'] = True

    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        try:
            self.close_recording(getattr(getattr(self, 'curobo_backend', None), 'route_bounds', None))
        except Exception as exc:
            errors.append(str(exc))
        if self.native_env is not None:
            try:
                if getattr(self, 'planner_clutter_paths', None):
                    from core.common.hard_scene import detach_hard_scene_layer
                    detach_hard_scene_layer(self.native_env)
                    # Removing the USD layer invalidates live PhysX views.
                    self.result['native_environment_teardown'] = 'delegated_to_kit_shutdown'
                else:
                    self.native_env.close()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError('; '.join(errors))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--render-gpu', type=int, required=True)
    p.add_argument('--seed', type=int, default=15000)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--robodojo-root', type=Path, default=Path(_public_path('${ROBODOJO_ROOT}')))
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    args.output_dir = (args.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL015_build_tower_precision')) / datetime.now().strftime('runtime_check_%Y%m%d_%H%M%S')).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = {'success': False, 'runtime_check_passed': False, 'failure_reasons': [], 'events': [], 'expert_data_eligible': False, 'tower_task_success_claimed': False, 'dataset_schema_version': 'shared_five_camera_three_trajectory_depth_parquet_v1'}
    episode = app = None
    try:
        (layout, meta) = prepare_episode(args.seed, args.robodojo_root, args.output_dir)
        result['scene_metadata'] = meta
        if args.prepare_only:
            result['preparation_passed'] = True
        else:
            from core.common.gpu_identity import resolve_gpu_selection
            from core.common.official_launch import launch_official_app
            selection = resolve_gpu_selection(args.render_gpu, graphics_order='kit_pci')
            result['gpu_selection'] = selection
            app = launch_official_app(args.robodojo_root, args.render_gpu, gpu_selection=selection, isolate_cuda=True)
            args.render_gpu = selection['cuda_gpu']
            episode = Episode(args, app, result, layout, meta)
            episode.run()
    except Exception as exc:
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if episode is not None:
            result.update(steps_completed=episode.step_count, video_frames=episode.frame_count)
            try:
                episode.close()
            except Exception as exc:
                result['failure_reasons'].append('Cleanup: ' + str(exc))
        result['success'] = False
        result['expert_data_eligible'] = False
        result['runtime_check_passed'] = bool(result['runtime_check_passed'] and (not result['failure_reasons']) and result.get('dataset_validation', {}).get('passed'))
        (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print('RUNTIME_RESULT', args.output_dir, result['runtime_check_passed'], result['failure_reasons'], flush=True)
    code = 0 if (result['runtime_check_passed'] or result.get('preparation_passed')) and (not result['failure_reasons']) else 1
    if app is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code
if __name__ == '__main__':
    raise SystemExit(main())
