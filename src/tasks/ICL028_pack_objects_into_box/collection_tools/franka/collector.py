"""Five-object packing scene, motion policy and full geometry acceptance."""

import inspect
import json
import os
from pathlib import Path
import time

from core.common.franka.collection_tools.collector import (
    FrankaCollector,
    atomic_json,
    sha256,
)


class PackingCollector(FrankaCollector):
    """Five-object packing scene, motion policy and full geometry acceptance."""

    supported_splits = ('clean', 'hard')

    def prepare_source(self):
        if 'manifest' not in self.row:
            path = self.plan_path.parent / self.row['manifest_path']
            self.row['manifest'] = json.loads(path.read_text())
        if self.row['split'] == 'hard':
            return
        profile_path = self.plan_path.parent / self.row['source_profile']
        if (
            sha256(profile_path)
            != self.row['source_files_sha256']['scene_profile.json']
        ):
            raise ValueError('Scene profile differs from the collection record')
        self.row['source_profile'] = str(profile_path.resolve())

    def prepare_assets(self, asset_root):
        from tasks.ICL028_pack_objects_into_box.collection_tools.icl028_asset_view import (
            task_asset_view,
        )

        os.environ['ROBODOJO_ASSET_ROOT'] = str(
            task_asset_view(asset_root, self.out / 'Assets')
        )

    def prepare_output(self):
        super().prepare_output()
        sources = [
            *sorted(self.native_root.glob('*.py')),
            Path(__file__),
            Path(inspect.getfile(FrankaCollector)),
        ]
        atomic_json(
            self.out / 'code_hashes.json',
            {
                Path(os.path.relpath(path, self.root)).as_posix(): sha256(path)
                for path in sources
            },
        )

    def configure_task(self, config):
        from omegaconf import OmegaConf
        import env.scene_manager.layout_manager as native_layout_manager

        config.task_env = OmegaConf.create({})
        config.scene.Geometry = OmegaConf.create({})
        native_layout_manager.OBJECTS_PATH = str(self.assets / 'Object/RoboDojo')

    def environment_type(self):
        from source_task import icl028_pack_objects_into_box

        class PackingEnvironment(icl028_pack_objects_into_box):
            def run_reward(self):
                return None

        return PackingEnvironment

    def collision_scene(self, base):
        scene = super().collision_scene(base)
        for index in range(32):
            scene['cuboid']['obstacle_%02d' % index] = {
                'dims': [0.001] * 3,
                'pose': [0, 0, -10 - index, 1, 0, 0, 0],
            }
        return scene

    def reset_seed(self):
        return self.row['seed']

    def setup_scene(self):
        from source_scene import apply_clean_lighting, setup

        if self.row['split'] == 'hard':
            from source_scene import replay_hard
            self.report['hard_scene'] = replay_hard(self.env, self.row, self.out)
        else:
            self.report['lighting'] = apply_clean_lighting(self.env, self.row, self.out)
        self.contact_subscription = setup(
            self.env, self.row, self.out, self.report,
            expected_table=self.layout['Table'],
        )

    def setup_callbacks(self):
        policy_path = (
            self.root
            / 'inputs/franka'
            / self.row['split']
            / self.row['delivery_episode']
            / 'task_motion_policy.json'
        )
        self.motion_policy = (
            json.loads(policy_path.read_text()) if policy_path.exists() else {}
        )
        if self.motion_policy:
            assert (
                self.motion_policy['source_episode'] == self.row['source_episode']
                and self.motion_policy['diagnosed_reason']
            )
            assert 1 <= self.motion_policy.get('free_motion_factor', 1) <= 2.2
            atomic_json(self.out / 'task_motion_policy.json', self.motion_policy)
            self.report['task_motion_policy_sha256'] = sha256(policy_path)

    def after_capture(self, phase):
        import numpy as np

        trace = self.object_trace(phase)
        full_state = {}
        for label, obj in self.rigid.items():
            pp, qq = obj.get_world_pose()
            full_state[label] = dict(
                position_m=np.asarray(pp).tolist(),
                quaternion_wxyz=np.asarray(qq).tolist(),
                linear_velocity_mps=np.asarray(obj.get_linear_velocity()).tolist(),
                angular_velocity_radps=np.asarray(obj.get_angular_velocity()).tolist(),
                body_type='dynamic',
            )
        trace['physics_state'] = full_state
        trace['grippers_open'] = all(
            (
                np.min(self.rm.get_end_effector_real_val(self.robots[s])[0]) > 0.035
                for s in self.arm_sides
            )
        )
        trace['robot_back_to_origin'] = all(
            (
                np.max(np.abs(self.rm.get_joint(self.robots[s])[0] - self.home[s]))
                < 0.06
                for s in self.arm_sides
            )
        )
        trace['grippers_retreated'] = all(
            (
                np.linalg.norm(
                    self.hand(s)[0]
                    + self.hand(s)[1] @ np.array([0, 0, self.r['tcp_offset_m']])
                    - np.asarray(full_state[k]['position_m'])
                )
                > 0.08
                for s in self.arm_sides
                for k in self.rigid
                if k != 'pack_box'
            )
        )
        with (self.out / 'physical_trace.jsonl').open('a') as f:
            f.write(json.dumps(trace) + '\n')

    def after_frame(self):
        if self.frames % 30 == 0 and self.resident_app is not None:
            from resource_gate import runtime_guard

            proof = runtime_guard()
            self.report['resources_latest'] = proof
            wait_started = time.monotonic()
            while not proof['passed']:
                self.report['resource_wait'] = dict(
                    reasons=proof['errors'], time=time.time()
                )
                self.save()
                time.sleep(30)
                proof = runtime_guard()
            waited = time.monotonic() - wait_started
            self.started += waited
            if waited > 1:
                self.report['resource_wait_total_s'] = (
                    self.report.get('resource_wait_total_s', 0) + waited
                )
            self.report.pop('resource_wait', None)
        super().after_frame()

    def motion_factor(self, phase):
        free_motion = phase.startswith(
            ('approach_', 'carry_', 'retreat_')
        ) or phase.endswith('_home')
        return self.motion_policy.get('free_motion_factor', 1) if free_motion else 1

    def after_expert(self):
        from task_strategy import protect_scene

        self.report['home_collision_scene'] = protect_scene(self)
        self.save()

    def skip_home(self, side):
        import numpy as np

        if (
            self.report.get('controller_mode')
            == 'fresh_source_bound_motor_replay_free_motion_only_retimed'
            and np.max(np.abs(self.targets[side] - self.home[side])) < 1e-5
        ):
            self.report.setdefault('already_commanded_home_held', {})[side] = dict(
                target_max_error_rad=float(
                    np.max(np.abs(self.targets[side] - self.home[side]))
                ),
                measured_error_before_final_hold_rad=float(
                    np.max(
                        np.abs(
                            self.rm.get_joint(self.robots[side])[0] - self.home[side]
                        )
                    )
                ),
                final_hold_frames=self.settle_frames,
            )
            return True
        return super().skip_home(side)

    def check_success(self, checks, home_error):
        contact_ok = all(
            (
                self.report['contacts']['robot_blocks'].get(k, 0) > 0
                for k in [
                    'blue_arch',
                    'green_long',
                    'green_small',
                    'red_small',
                    'cyan_small',
                ]
            )
        )
        from success import evaluate

        physical = [
            json.loads(line)
            for line in (self.out / 'physical_trace.jsonl').read_text().splitlines()
        ]
        samples = [
            dict(
                timestamp=x['timestamp'],
                objects=x['physics_state'],
                **{
                    k: x[k]
                    for k in [
                        'grippers_open',
                        'robot_back_to_origin',
                        'grippers_retreated',
                    ]
                }
            )
            for x in physical
        ]
        pack_check = evaluate(samples, self.row['manifest'])
        atomic_json(self.out / 'packing_validation.json', pack_check)
        checks.update(full_geometry_contract=pack_check)
        passed = (
            checks['passed']
            and pack_check['success']
            and (home_error < 0.06)
            and (self.frames / 30 <= self.row['duration_limit_s'] + 1e-08)
            and all(
                (
                    self.report['lift_evidence'].get(k, 0) > 0.025
                    for k in [
                        'blue_arch',
                        'green_long',
                        'green_small',
                        'red_small',
                        'cyan_small',
                    ]
                )
            )
        )
        self.report['contact_passed'] = contact_ok
        return passed
