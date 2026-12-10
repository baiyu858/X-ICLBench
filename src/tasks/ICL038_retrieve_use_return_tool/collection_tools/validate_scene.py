"""Native RoboDojo five-camera scene and physical component smoke test.

Both X5 arms execute cuRobo routes through native motor controls. The separate
drawer/eraser component tests use joint drives and a force/torque actuator.
This is not yet an autonomous robot retrieval demonstration or dataset.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import argparse
import json
import os
import sys
import traceback
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parents[1]
REPO = Path(os.environ.get('ROBODOJO_ROOT', _public_path('${ROBODOJO_ROOT}')))
sys.path.insert(0, str(SHARED))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'third_party/curobo'))
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
for finder in list(sys.meta_path):
    if getattr(finder, '__module__', '').startswith('__editable___nvidia_curobo'):
        sys.meta_path.remove(finder)

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def array(value):
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    return np.asarray(value)

def spawn_assets(stage, expert=False):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
    from tasks.ICL038_retrieve_use_return_tool.collection_tools.build_assets import material
    root = '/World/ICL038'
    UsdGeom.Xform.Define(stage, root)
    cabinet = stage.DefinePrim(root + '/Cabinet', 'Xform')
    from tasks.ICL038_retrieve_use_return_tool.collection_tools.cabinet_profile import OVERLAY, SCALE, STYLE, ERASER_SCALE, BOARD_SHIFT_X, placement, appearance, asset_hashes, eraser_asset_hashes
    from tasks.ICL038_retrieve_use_return_tool.collection_tools.cabinet_appearance import apply_cabinet_appearance
    if not OVERLAY.is_file():
        raise FileNotFoundError(f'Build the ICL053 cabinet overlay first: {OVERLAY}')
    cabinet.GetReferences().AddReference(str(OVERLAY))
    xf = UsdGeom.Xformable(cabinet)
    cabinet_position = placement(expert)
    xf.AddTranslateOp(opSuffix='layout').Set(Gf.Vec3d(*cabinet_position))
    xf.AddRotateZOp(opSuffix='layout').Set(90.0)
    xf.AddScaleOp(opSuffix='layout').Set(Gf.Vec3f(*SCALE))
    extra = {}
    if expert:
        from tasks.ICL038_retrieve_use_return_tool.collection_tools.expert_support import prepare_cabinet
        extra = prepare_cabinet(stage, root + '/Cabinet')
    cabinet_look = apply_cabinet_appearance(stage, root + '/Cabinet', appearance(), _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL038_retrieve_use_return_tool')))
    extra.update(cabinet_appearance=cabinet_look, cabinet_style=STYLE, cabinet_scale_xyz=SCALE.tolist(), cabinet_position_m=cabinet_position.tolist(), cabinet_rotation_z_deg=90.0, cabinet_asset_sha256=asset_hashes(), eraser_uniform_scale=ERASER_SCALE, eraser_asset_sha256=eraser_asset_hashes())
    for i in (1, 2, 3):
        drive = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(root + f'/Cabinet/joints/joint_{i}'), 'linear')
        drive.CreateTypeAttr('force')
        passive = expert and i == 2
        drive.CreateStiffnessAttr(0.0 if passive else 900.0)
        drive.CreateDampingAttr(3.0 if passive else 90.0)
        drive.CreateMaxForceAttr(3.0 if passive else 50.0)
        drive.CreateTargetPositionAttr(0.0)
    from tasks.ICL038_retrieve_use_return_tool.collection_tools.layout_variation import plan, point
    variation = plan()
    board_center = point(np.array([0.22 + BOARD_SHIFT_X, -0.035, 0.776]) + np.r_[variation['board_delta_xy_m'], 0.0])

    def box(path, center, size, color):
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*point(np.asarray(center) + [BOARD_SHIFT_X, 0.0, 0.0] + np.r_[variation['board_delta_xy_m'], 0.0])))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material(stage, path + '_Material', color))
        return cube.GetPrim()
    UsdGeom.Xform.Define(stage, root + '/Whiteboard')
    surface = box(root + '/Whiteboard/Surface', (0.22, -0.035, 0.776), (0.42, 0.28, 0.018), (0.88, 0.88, 0.86))
    top = 0.785
    for (name, center, size) in [('Left', (0.003, -0.035, 0.777), (0.014, 0.308, 0.022)), ('Right', (0.437, -0.035, 0.777), (0.014, 0.308, 0.022)), ('Back', (0.22, 0.112, 0.777), (0.42, 0.014, 0.022)), ('Front', (0.22, -0.182, 0.777), (0.42, 0.014, 0.022))]:
        box(root + '/Whiteboard/' + name, center, size, (0.045, 0.052, 0.06))
    eraser = stage.DefinePrim(root + '/Eraser', 'Xform')
    eraser.GetReferences().AddReference(str(ROOT / 'assets/usd/whiteboard_eraser.usda'))
    UsdGeom.Xformable(eraser).AddTranslateOp().Set(Gf.Vec3d(0.22, -0.035, top + 0.09))
    UsdGeom.Xformable(eraser).AddScaleOp(opSuffix='task').Set(Gf.Vec3f(ERASER_SCALE))
    PhysxSchema.PhysxContactReportAPI.Apply(eraser).CreateThresholdAttr(0.0)
    PhysxSchema.PhysxRigidBodyAPI.Apply(eraser).CreateSolverPositionIterationCountAttr(24)
    PhysxSchema.PhysxRigidBodyAPI.Apply(eraser).CreateSolverVelocityIterationCountAttr(4)
    for p in Usd.PrimRange(eraser):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            api = PhysxSchema.PhysxCollisionAPI.Apply(p)
            api.CreateContactOffsetAttr(0.001)
            api.CreateRestOffsetAttr(0.0)
    pm = UsdShade.Material.Define(stage, root + '/ToolContactMaterial')
    physics = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    physics.CreateStaticFrictionAttr(0.45)
    physics.CreateDynamicFrictionAttr(0.35)
    physics.CreateRestitutionAttr(0.0)
    for p in (eraser, surface):
        UsdShade.MaterialBindingAPI.Apply(p).Bind(pm, materialPurpose='physics')
    return dict(board_center_xy=board_center[:2].tolist(), board_top_z=top, layout_variation=dict(variation), board_offset_x_m=BOARD_SHIFT_X, **extra, eraser_path=root + '/Eraser', board_path=root + '/Whiteboard/Surface', cabinet_path=root + '/Cabinet', disabled_source_collision_meshes=0, collision_policy='source cabinet meshes retained; CPU PhysX selected to avoid GPU cooking/context failure; articulated joints retained')

class Diagnostic:

    def __init__(self, args, app, result):
        from omegaconf import OmegaConf
        from core.common.official_scene import create_official_scene, DEFAULT_SCENE_PROFILE
        from core.common.official_environment import load_official_config
        from core.common.render_sync import configure_render_sync
        from env.environment.task_env import TaskEnv
        from pxr import UsdGeom, Gf
        (self.args, self.app, self.result) = (args, app, result)
        self.env = self.recorder = None
        self.motion = None
        self.steps = 0
        self.next_frame_time = 0.0
        self.samples = []
        self.phase = 'setup'
        self.ink = None
        owner = self

        class ICL038Task(TaskEnv):

            def setup_physics(self, sim):
                from omni.physx import acquire_physx_interface
                self.physics_interface = acquire_physx_interface()
                self.physics_interface.overwrite_gpu_setting(0)
                self.physics_context = sim.sim.get_physics_context()

            def _setup_scene(self, sim):
                super()._setup_scene(sim)
                owner.layout = spawn_assets(self.stage, expert=getattr(args, 'expert', False))

            def run_reward(self):
                return None

            def gen_instruction(self, env_idx):
                return ['Open the middle drawer, retrieve the eraser, wipe the board, return the eraser and close the drawer.']
        cfg = load_official_config(REPO, 'general_pickup', args.cuda_gpu, args.seed, capture_depth=getattr(args, 'expert', False))
        cfg.sim.device = 'cpu'
        cfg.robot.support_surface_z_m = 0.765
        if 'physx' in cfg.sim and 'use_gpu' in cfg.sim.physx:
            cfg.sim.physx.use_gpu = False
        if 'physx' in cfg.sim and 'use_gpu_pipeline' in cfg.sim.physx:
            cfg.sim.physx.use_gpu_pipeline = False
        cfg.task_env = OmegaConf.create({})
        for robot in cfg.robot.robots:
            robot.need_planner = True
        configure_render_sync(cfg)
        native = OmegaConf.to_container(cfg.scene, resolve=True)
        native = {k: v for (k, v) in native.items() if k in ('Room', 'Table', 'Ground', 'Light', 'Background')}
        native['Background']['category_name'] = native['Background']['default']
        from core.common.camera_stand import ensure_camera_stand
        native = ensure_camera_stand(native)
        save_json(args.output_dir / 'official_layout.json', native)
        (self.env, cfg, visuals) = create_official_scene(REPO, 'general_pickup', args.cuda_gpu, args.seed, app, native, native_config=cfg, task_factory=ICL038Task, profile=getattr(args, 'scene_profile', DEFAULT_SCENE_PROFILE))
        self.stage = self.env.scene_manager.stage
        self.dt = float(cfg.sim.dt)
        self.result['official_visuals'] = visuals
        self.result['native_robot_configs'] = OmegaConf.to_container(cfg.robot.robots, resolve=True)
        self.result['planner_backend'] = 'curobo'
        self.result['planner_device'] = str(getattr(cfg.robot, 'planner_device', 'unknown'))
        self.result['planner_config'] = str(getattr(cfg.robot, 'planner_override_path', 'unknown'))
        self.result['planner_initialized'] = False
        self.result['planner_calls'] = 0
        self._init_task_planner()
        from isaacsim.core.api import SimulationContext
        self.result['physics_device'] = str(self.env.sim.sim.device)
        SimulationContext.instance().get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        import carb
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
        from isaacsim.core.prims import RigidPrim, SingleArticulation
        self.tool = RigidPrim(prim_paths_expr=self.layout['eraser_path'], name='icl038_eraser', track_contact_forces=True, contact_filter_prim_paths_expr=[self.layout['board_path']], max_contact_count=256, reset_xform_properties=False, disable_stablization=False)
        self.tool.initialize()
        initial = self.layout['eraser_initial_position_m'] if getattr(args, 'expert', False) else [0.22, -0.035, self.layout['board_top_z'] + 0.09]
        orientation = self.layout['eraser_initial_quaternion_wxyz'] if getattr(args, 'expert', False) else [1.0, 0.0, 0.0, 0.0]
        self.tool.set_world_poses(positions=self.tensor([initial]), orientations=self.tensor([orientation]))
        self.tool.set_velocities(self.tensor(np.zeros((1, 6))))
        self.cabinet = SingleArticulation(prim_path=self.layout['cabinet_path'], name='icl038_cabinet')
        self.cabinet.initialize()
        from tasks.ICL038_retrieve_use_return_tool.collection_tools.ink_surface import InkSurface
        self.ink = InkSurface(self.stage, '/World/ICL038/Whiteboard/Ink', self.layout['board_center_xy'], [0.42, 0.28], self.layout['board_top_z'])
        self.result['board_text'] = self.ink.text
        self.result['board_stroke_width_m'] = self.ink.stroke_width_m
        from core.common.tiled_video_capture import RGBVideoRecorder
        self.recorder = RGBVideoRecorder(self.env, args.output_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True)
        if not getattr(args, 'expert', False):
            self.recorder.warmup(render_frames=24)
        self.size = np.asarray(_public_loads((ROOT / 'assets/usd/build_report.json').read_text())['eraser_size_xyz_m']) * self.layout['eraser_uniform_scale']
        self.layout['eraser_effective_size_xyz_m'] = self.size.tolist()
        self.result['camera_contract'] = self.camera_contract()
        self.result['layout'] = self.layout

    def camera_contract(self):
        from pxr import UsdGeom, Usd
        from core.common.camera_profile import OFFICIAL_CAMERA_POSITION, THIRD_PERSON_CAMERAS
        names = self.env.camera_manager.camera_names[0]
        records = {}
        for (name, camera) in zip(names, self.env.camera_manager.cameras[0]):
            usd = UsdGeom.Camera(self.stage.GetPrimAtPath(camera.prim_path))
            m = usd.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            records[name] = dict(path=camera.prim_path, world_position=list(m.ExtractTranslation()), focal_length_mm=usd.GetFocalLengthAttr().Get(), resolution=list(camera.get_resolution()))
        for (name, spec) in THIRD_PERSON_CAMERAS.items():
            records[name] = dict(path='/World/' + name, **spec)
        assert len(records) == 5
        assert np.allclose(records['cam_head']['world_position'], OFFICIAL_CAMERA_POSITION, atol=1e-05)
        return records

    def _init_task_planner(self):
        """Attach the native RobotManager cuRobo planners to this episode.

        Planner creation happens inside the official TaskEnv constructor when
        ``need_planner`` is true.  This adapter records the concrete planner
        objects and exposes one measured-pose planning check for diagnostics.
        """
        manager = getattr(self.env, 'robot_manager', None)
        if manager is None:
            raise RuntimeError('Official task environment has no robot_manager')
        planners = getattr(manager, 'planner', {})
        if not planners:
            raise RuntimeError('cuRobo planner map is empty; check robot.need_planner')
        self.manager = manager
        self.planners = planners
        self.result['planner_initialized'] = True
        self.result['planner_robots'] = {str(name): str(getattr(planner, 'device_cfg', None).device if getattr(planner, 'device_cfg', None) is not None else 'unknown') for (name, planner) in planners.items()}

    def _planning_check(self):
        """Ask cuRobo for an EE trajectory from the measured current pose.

        This deliberately does not move the robot; it validates planner
        initialization and the native world/base transform before a rollout.
        """
        robot = self.manager.robot_list[0]
        planner = self.planners[robot.robot_name]
        key = self.manager.robot_key[0]
        current = np.asarray(array(key.data.joint_pos)[0])[0:6]
        pose = self.manager.get_real_endpose(robot, env_idx_list=[0], is_relative=False)[0]
        result = planner.plan_path(curr_joint_pos=current, target_ee_pose=np.asarray(pose).tolist(), real_robot_pose=list(robot.entity_origin_pose), constraint_pose=None)
        self.result['planner_calls'] += 1
        status = result.get('status') if isinstance(result, dict) else str(result)
        path = np.asarray(result.get('position')) if isinstance(result, dict) and result.get('position') is not None else None
        self.result['planning_check'] = {'status': status, 'target_pose': np.asarray(pose).tolist(), 'robot': str(robot.robot_name), 'start_joints_rad': current.tolist(), 'waypoint_count': int(len(path)) if path is not None and path.ndim == 2 else 0, 'diagnostics': result.get('diagnostics') if isinstance(result, dict) else None}
        if status != 'Success':
            raise RuntimeError(f'cuRobo measured-pose planning check failed: {result}')

    def pose(self):
        (p, q) = self.tool.get_world_poses()
        return (array(p)[0].astype(float), array(q)[0].astype(float))

    def tensor(self, value):
        import torch
        return torch.as_tensor(np.asarray(value), dtype=torch.float32, device='cpu')

    def force(self):
        f = self.tool.get_contact_force_matrix(dt=self.dt)
        return float(np.linalg.norm(array(f)))

    def tick(self, seconds, servo=None, erase=False):
        from scipy.spatial.transform import Rotation
        for _ in range(max(1, round(seconds / self.dt))):
            if servo is not None:
                target = np.asarray(servo(self.steps * self.dt), float)
                (p, q) = self.pose()
                v = array(self.tool.get_linear_velocities())[0]
                w = array(self.tool.get_angular_velocities())[0]
                f = np.clip((target - p) * [90.0, 90.0, 900.0] - v * [5.0, 5.0, 12.0], [-5.0, -5.0, -4.0], [5.0, 5.0, 4.0])
                f[2] += 0.12 * 9.81
                rotation = Rotation.from_quat(np.roll(q, -1))
                torque = np.clip(-0.15 * rotation.as_rotvec() - 0.025 * w, -0.08, 0.08)
                self.tool.apply_forces_and_torques_at_pos(forces=self.tensor([f]), torques=self.tensor([torque]), is_global=True)
            if self.motion is not None:
                import copy
                from env.robot_manager.control_manager import MetaControl
                self.env.step([MetaControl(copy.deepcopy(self.pending_controls))])
            self.env.sim_step(render=False)
            self.steps += 1
            (p, q) = self.pose()
            force = self.force()
            rotation = Rotation.from_quat(np.roll(q, -1)).as_matrix()
            removed = 0
            if erase:
                removed = self.ink.erase(p[:2], rotation[:2, :2], self.size[:2] / 2, force, p[2], rotation[2, 2])
            if self.steps % 5 == 0:
                if self.motion is not None:
                    self.motion.record()
                self.samples.append(dict(step=self.steps, time_s=self.steps * self.dt, phase=self.phase, eraser_position=p.tolist(), board_force_n=force, removed_segments=removed, ink_remaining=self.ink.remaining))
            if self.steps * self.dt + 1e-09 >= self.next_frame_time:
                self.recorder.capture(force=True)
                self.next_frame_time += 1 / 30

    def snapshot(self, name, record_video=True):
        from PIL import Image
        if record_video:
            self.recorder.capture(force=True)
            head = self.recorder._previous_frame
        else:
            self.recorder._task_env.render()
            result = self.recorder._capture_manager.step(env_ids=[0], cam_ids=self.recorder._camera_ids)
            head = np.asarray(result[0]['rgb'][0]['data'])[..., :3]
            if head.dtype != np.uint8:
                head = np.clip(head * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(head).save(self.args.output_dir / f'{name}_head.png')
        for (cam, record) in self.recorder._third_person.items():
            data = np.asarray(record['rgb'].get_data())[..., :3]
            Image.fromarray(data.astype(np.uint8)).save(self.args.output_dir / f'{name}_{cam}.png')

    def set_style(self, mode):
        if mode == 'clean':
            return
        from core.common.hard_scene import HardSceneConfig, sample_hard_scene
        from core.common.table_appearance import apply_table_appearance
        plan = sample_hard_scene(self.args.seed, episode_index=0, table_bounds_xy=[-0.7, -0.6, 0.7, 0.5], tabletop_z=0.765, protected_regions=[[-0.6, -0.5, 0.6, 0.45]], light_paths=['/World/background'], config=HardSceneConfig(distractor_count=(0, 0)))
        applied = apply_table_appearance(self.stage, self.result['official_visuals']['table_path'], plan['table'], self.args.output_dir)
        self.result['hard_table_appearance'] = applied
        self.result['hard_scope'] = 'shared Hard tabletop policy only; no distractor or lighting benchmark claim'
        save_json(self.args.output_dir / 'hard_table_plan.json', plan)

    def run(self):
        from isaacsim.core.utils.types import ArticulationAction
        self.phase = 'gravity_drop'
        if self.args.planning_check:
            self._planning_check()
        start = self.pose()[0]
        self.tick(0.65)
        end = self.pose()[0]
        self.result['gravity_test'] = dict(drop_distance_m=float(start[2] - end[2]), final_bottom_z=float(end[2]), expected_board_top_z=self.layout['board_top_z'], contact_force_n=self.force())
        from tasks.ICL038_retrieve_use_return_tool.collection_tools.curobo_motion import CuroboMotion
        self.repo = REPO
        self.motion = CuroboMotion(self)
        self.motion.validate_motion()
        if self.args.motion_only:
            self.result['passed'] = bool(self.result['curobo_motion_check']['passed'])
            return
        self.snapshot('01_clean_written')
        self.set_style('hard')
        for _ in range(12):
            self.env.render()
        self.snapshot('02_hard_written')
        from core.common.official_environment import apply_table_color, CLEAN_TABLE_COLOR_RGB
        table = self.env.scene_manager._tables[0]
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI(self.stage.GetPrimAtPath(table.prim_path)).UnbindAllBindings()
        apply_table_color(self.stage, table.prim_path, CLEAN_TABLE_COLOR_RGB, table_object=table)
        self.phase = 'drawer_open'
        indices = [self.cabinet.get_dof_index(f'joint_{i}') for i in (1, 2, 3)]
        q0 = array(self.cabinet.get_joint_positions()).copy()
        target = q0.copy()
        target[indices[1]] = 0.12
        self.cabinet.apply_action(ArticulationAction(joint_positions=self.tensor(target)))
        self.tick(1.0)
        opened = array(self.cabinet.get_joint_positions()).copy()
        self.snapshot('03_middle_drawer_open')
        self.phase = 'drawer_close'
        self.cabinet.apply_action(ArticulationAction(joint_positions=self.tensor(q0)))
        self.tick(1.0)
        closed = array(self.cabinet.get_joint_positions()).copy()
        self.result['drawer_test'] = dict(joint_names=list(self.cabinet.dof_names), initial=q0.tolist(), opened=opened.tolist(), closed=closed.tolist(), middle_joint='joint_2', identification='source link_2 Z bounds lie between link_1 and link_3', method='PhysX articulation drive targets; no link teleportation', passed=bool(opened[indices[1]] - q0[indices[1]] > 0.07 and abs(closed[indices[1]] - q0[indices[1]]) < 0.01))
        center = np.asarray(self.layout['board_center_xy'])
        z = self.layout['board_top_z']
        self.phase = 'lift_for_no_contact_control'
        hover = np.r_[center, z + 0.035]
        self.tick(0.6, lambda t: hover)
        initial = self.ink.remaining
        self.phase = 'no_contact_control'
        t0 = self.steps * self.dt
        self.tick(1.0, lambda t: np.r_[center + [0.1 * np.sin((t - t0) * 2 * np.pi), 0], z + 0.035], erase=True)
        self.result['no_contact_control'] = dict(before=initial, after=self.ink.remaining, passed=self.ink.remaining == initial, clearance_m=0.035)
        self.snapshot('04_no_contact_unchanged')
        self.phase = 'contact_wipe'
        points = [center + [-0.13, -0.025], center + [0.13, -0.025], center + [0.13, 0.025], center + [-0.13, 0.025]]
        begin = self.pose()[0]
        target = np.r_[points[0], z - 0.0015]
        self.tick(0.8, lambda t: target, erase=True)
        for point in points[1:]:
            a = self.pose()[0].copy()
            b = np.r_[point, z - 0.0015]
            t0 = self.steps * self.dt
            duration = max(0.5, float(np.linalg.norm(b[:2] - a[:2])) / 0.11)
            self.tick(duration, lambda t, a=a, b=b, t0=t0, duration=duration: a + (b - a) * np.clip((t - t0) / duration, 0, 1), erase=True)
            if point is points[1]:
                self.snapshot('05_partial_wipe')
        self.snapshot('06_wiped')
        self.result['wipe_test'] = dict(initial_segments=initial, remaining_segments=self.ink.remaining, erased_fraction=1 - self.ink.remaining / initial, contact_force_max_n=max((s['board_force_n'] for s in self.samples if s['phase'] == 'contact_wipe')), passed=self.ink.remaining / initial < 0.03, method='bounded external force/torque actuator; actual PhysX board contacts gate surface-state erasure', robot_expert_demonstration=False, writing_method='procedural marker strokes, not simulated pen')
        self.result['camera_videos'] = self.recorder.camera_videos
        self.result['physics_steps'] = self.steps
        self.result['passed'] = bool(self.result['curobo_motion_check']['passed'] and self.result['drawer_test']['passed'] and self.result['no_contact_control']['passed'] and self.result['wipe_test']['passed'] and (self.result['gravity_test']['drop_distance_m'] > 0.03))
        self.stage.GetRootLayer().Export(str(self.args.output_dir / 'scene_snapshot.usda'))

    def close(self):
        self.result['physics_steps'] = self.steps
        if self.motion is not None:
            self.motion.close()
        if self.recorder is not None:
            self.recorder.close()
            self.result['camera_videos'] = self.recorder.camera_videos
        if self.samples:
            with (self.args.output_dir / 'physics_trace.jsonl').open('w') as f:
                for row in self.samples:
                    f.write(json.dumps(row) + '\n')
        if self.env is not None:
            self.env.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, default=4)
    parser.add_argument('--seed', type=int, default=38000)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--planning-check', action='store_true', help='Initialize cuRobo and validate a measured end-effector pose before rollout')
    parser.add_argument('--motion-only', action='store_true', help='Execute actual cuRobo robot motor routes, skipping the external-force component tests')
    parser.add_argument('--no-cuda-isolation', action='store_true', help='Do not set CUDA_VISIBLE_DEVICES; useful for diagnosing Kit/PhysX device mapping')
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = dict(task='ICL038', passed=False, test_type='curobo_motor_validation' if args.motion_only else 'curobo_motor_and_physical_components', planner_backend='curobo', planner_initialized=False, planner_calls=0, expert_data_eligible=False, full_robot_sequence_tested=False)
    app = diag = None
    try:
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import launch_official_app
        isolate_cuda = not args.no_cuda_isolation
        selection = resolve_gpu_selection(args.render_gpu, graphics_order='kit_pci') if isolate_cuda else {'physical_gpu': args.render_gpu, 'cuda_gpu': args.render_gpu, 'graphics_gpu': args.render_gpu, 'isolated_cuda': False, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
        result['gpu_selection'] = selection
        app = launch_official_app(REPO, args.render_gpu, gpu_selection=selection if isolate_cuda else None, isolate_cuda=isolate_cuda, extra_kit_args='--/validate/p2p/enabled=false')
        args.cuda_gpu = selection['cuda_gpu']
        from tasks.ICL038_retrieve_use_return_tool.collection_tools.build_assets import main as build
        if not (ROOT / 'assets/usd/whiteboard_eraser.usda').is_file():
            build()
        diag = Diagnostic(args, app, result)
        diag.run()
    except BaseException:
        result['passed'] = False
        result['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if diag is not None:
            try:
                diag.close()
            except BaseException:
                result['cleanup_error'] = traceback.format_exc()
        save_json(args.output_dir / 'result.json', result)
        print('[ICL038 RESULT]', json.dumps(result, ensure_ascii=False), flush=True)
        if app is not None:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0 if result['passed'] else 1)
    return 0 if result['passed'] else 1
if __name__ == '__main__':
    raise SystemExit(main())
