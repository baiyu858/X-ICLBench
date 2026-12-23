"""Ordered button articulation scene and physics evidence."""

import copy
import os

from collection_pipeline.asset_overlay import reference_overlay

from core.common.franka.collection_tools.collector import FrankaCollector, atomic_json


class ButtonSequenceCollector(FrankaCollector):
    """Ordered button articulation scene and physics evidence."""

    supported_splits = ('clean', 'hard')
    use_fabric = False
    per_arm_home = True
    settle_frames = 61
    tracking_frames = 18
    velocity_feedforward = 0.8
    always_return_home = True
    reset_options = {}

    def prepare_source(self):
        self.row['layout'] = copy.deepcopy(self.row['selected_layout'])

    def prepare_assets(self, asset_root):
        articulation = 'Object/RoboDojo/Articulation'
        overlay = reference_overlay(
            asset_root, self.out / 'Assets', writable_dirs=(articulation,),
        )
        models = self.task_root / 'assets/objects/spring_button'
        target = overlay / articulation / 'SpringButton'
        if target.is_symlink():
            target.unlink()
        target.symlink_to(models, target_is_directory=True)
        os.environ['ROBODOJO_ASSET_ROOT'] = str(overlay)

    def configure_task(self, config):
        import env.scene_manager.layout_manager as layout_manager

        layout_manager.OBJECTS_PATH = str(self.assets / 'Object/RoboDojo')

    def prepare_output(self):
        super().prepare_output()
        self.report.update(
            instruction=self.row['instruction'],
            sequence_colors=self.row['sequence_colors'],
        )
        atomic_json(
            self.out / 'instruction.json',
            {
                'instruction': self.row['instruction'],
                'source_episode': self.row['source_episode'],
                'source_method_sha256': self.plan['source_instruction_method_sha256'],
            },
        )

    def environment_type(self):
        original = super().environment_type()
        row = self.row

        class ButtonEnvironment(original):
            def gen_instruction(self, env_idx):
                return list(row['instruction'])

        return ButtonEnvironment

    def validate_environment(self):
        objects = self.env.scene_manager.get_objects(
            env_ids=[0], object_type='articulation'
        )
        labels = [str(obj.instance_config.get('label')) for obj in objects.values()]
        if sorted(labels) != sorted(self.row['sequence_labels']):
            raise ValueError(
                {'expected': self.row['sequence_labels'], 'actual': labels}
            )

    def validate_spawn(self):
        import numpy as np

        spawn_home = {}
        for side, asset in zip(self.arm_sides, self.env.robot_manager.robot_key):
            value = (
                asset.data.default_joint_pos[
                    0,
                    self.env.robot_manager.robot_list[
                        self.arm_sides.index(side)
                    ].arm_joint_indices,
                ]
                .detach()
                .cpu()
                .numpy()
            )
            assert (
                np.max(
                    np.abs(
                        value - np.asarray(self.r['arms'][side]['initial_joint_pos'])
                    )
                )
                < 1e-06
            )
            spawn_home[side] = value.tolist()
        self.report['spawn_initial_joints'] = spawn_home
        atomic_json(
            self.out / 'spawn_initial_pose.json',
            {
                'passed': True,
                'joints': spawn_home,
                'mode': 'per-arm initial state before scene creation',
            },
        )

    def setup_scene(self):
        from source_scene import apply_source_scene, verify_stage

        self.report['source_scene'] = apply_source_scene(self.env, self.row, self.out)
        self.report['stage_validation'] = verify_stage(
            self.env, self.row, self.layout, self.out
        )

    def before_recording(self):
        for _ in range(2):
            self.env.sim_step(render=True)
        self.env.sim.sim.forward()

    def validate_recording(self):
        import numpy as np
        from pxr import Usd, UsdGeom
        from shared_runtime.render_sync import render_sync_diagnostics
        import carb

        self.env.sim.sim.forward()
        self.env.render()
        from isaacsim.core.prims import XFormPrim

        if self.cfg.sim.use_fabric:
            self.report['render_sync'] = render_sync_diagnostics(self.env)
        else:
            self.report['render_sync'] = {
                'transport': 'physx_usd',
                'fabric_interface_enabled': bool(self.env.sim.sim.is_fabric_enabled()),
                'physics_device': str(self.env.sim.sim.device),
                'render_mode': getattr(
                    self.env.sim.sim.render_mode,
                    'name',
                    str(self.env.sim.sim.render_mode),
                ),
                'usd_pose_writes': carb.settings.get_settings().get(
                    '/physics/updateToUsd'
                ),
            }
            assert self.report['render_sync']['usd_pose_writes'] is True, self.report[
                'render_sync'
            ]
            assert self.report['render_sync']['render_mode'] not in [
                'NO_GUI_OR_RENDERING',
                'NO_RENDERING',
            ], self.report['render_sync']
        initial_validation = []
        for side, asset in zip(self.arm_sides, self.env.robot_manager.robot_key):
            asset.update(self.env.dt)
            measured = self.rm.get_joint(self.robots[side])[0]
            expected = np.asarray(self.r['arms'][side]['initial_joint_pos'])
            joint_error = float(np.max(np.abs(measured - expected)))
            candidates = [
                prim
                for prim in self.env.scene_manager.stage.Traverse()
                if prim.GetName() == 'panda_hand'
                and '/robot' + str(self.arm_sides.index(side)) + '/'
                in str(prim.GetPath())
            ]
            assert len(candidates) == 1, [str(p.GetPath()) for p in candidates]
            usd = np.asarray(
                UsdGeom.Xformable(candidates[0]).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
            ).T
            physical = np.asarray(
                self.rm.get_real_endpose(self.robots[side], is_relative=False)[0]
            )
            raw = (
                asset.root_physx_view.get_link_transforms()[
                    0, asset.body_names.index('panda_hand')
                ]
                .detach()
                .cpu()
                .numpy()
            )
            raw_physical = np.r_[raw[:3], raw[6], raw[3:6]]
            view = XFormPrim(
                prim_paths_expr=[str(candidates[0].GetPath())],
                name='initial_render_' + side,
                reset_xform_properties=False,
            )
            render_positions, render_quaternions = view.get_world_poses(
                usd=not bool(self.cfg.sim.use_fabric)
            )

            def host_array(value):
                return (
                    value.detach().cpu().numpy()
                    if hasattr(value, 'detach')
                    else np.asarray(value)
                )

            hp = raw_physical[:3]
            render_p = host_array(render_positions)[0]
            render_q = host_array(render_quaternions)[0]
            transform_error = float(np.linalg.norm(np.asarray(render_p) - hp))
            q0 = raw_physical[3:7] / np.linalg.norm(raw_physical[3:7])
            q1 = np.asarray(render_q) / np.linalg.norm(render_q)
            rotation_error = float(2 * np.arccos(np.clip(abs(np.dot(q0, q1)), 0, 1)))
            root_p = asset.data.root_pos_w[0].detach().cpu().numpy()
            base_error = float(
                np.linalg.norm(root_p - np.asarray(self.r['arms'][side]['base_pos']))
            )
            initial_validation.append(
                {
                    'side': side,
                    'expected_base_m': self.r['arms'][side]['base_pos'],
                    'physics_base_m': root_p.tolist(),
                    'base_error_m': base_error,
                    'expected_joints': expected.tolist(),
                    'measured_joints': measured.tolist(),
                    'max_joint_error_rad': joint_error,
                    'physics_hand_m': hp.tolist(),
                    'render_hand_m': np.asarray(render_p).tolist(),
                    'render_transform_error_m': transform_error,
                    'render_rotation_error_rad': rotation_error,
                    'render_transform_source': (
                        'Fabric worldMatrix'
                        if self.cfg.sim.use_fabric
                        else 'USD with PhysX transform writeback'
                    ),
                    'usd_static_hand_m_diagnostic_only': usd[:3, 3].tolist(),
                }
            )
            atomic_json(
                self.out / ('initial_sync_case%03d.json' % self.args.case),
                {
                    'arms': initial_validation,
                    'cached_physics_hand': physical.tolist(),
                    'raw_physics_hand': raw_physical.tolist(),
                },
            )
            assert (
                joint_error < 0.015
                and transform_error < 0.003
                and (rotation_error < 0.02)
                and (base_error < 0.003)
            ), (side, joint_error, transform_error, rotation_error, base_error)
        self.rm.set_origin_endpose()
        self.rm.set_robot_init_state()
        assert self.env.gen_instruction(0) == self.row['instruction']
        atomic_json(
            self.out / 'initial_pose_validation.json',
            {
                'passed': True,
                'arms': initial_validation,
                'instruction': self.row['instruction'],
            },
        )

    def setup_callbacks(self):
        from button_evidence import Recorder

        self.evidence = Recorder(self.env, self.row, self.out, self.origin)
        self.callbacks.append(self.evidence.sample)

    def duration_exceeded(self):
        return self.frames >= int(
            (float(self.row['duration_limit_s']) + 1e-6) * self.fps
        )

    def run_expert(self):
        from task_strategy import run_task

        return run_task(self)

    def check_success(self, checks, home_error):
        max_frames = int((float(self.row['duration_limit_s']) + 1e-6) * self.fps)
        return checks['passed'] and home_error < 0.06 and self.frames <= max_frames

    def finish_evidence(self):
        self.evidence.close()

    def close_task(self):
        if hasattr(self, 'evidence'):
            self.evidence.close()

    def close_environment(self):
        if self.env is not None:
            self.env.close()
            import gc

            gc.collect()
        if self.app is not None:
            for _ in range(3):
                self.app.update()
