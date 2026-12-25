"""CPU regressions for the shared Franka lifecycle and task overrides."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from core.common.franka.collection_tools.collector import FrankaCollector
from tasks.ICL003_stack_blocks_three.collection_tools.franka.collector import (
    StackBlocksCollector,
)
from tasks.ICL020_press_button_sequence.collection_tools.franka.collector import (
    ButtonSequenceCollector,
)
from tasks.ICL028_pack_objects_into_box.collection_tools.franka.collector import (
    PackingCollector,
)


class ICL057LaunchConfig(unittest.TestCase):
    def test_kit_cache_paths_are_isolated_under_portable_root(self):
        import importlib.util
        module_path = (ROOT / 'src/tasks/ICL057_play_Xylophone/collection_tools/franka/native'
                       / 'icl061_launch.py')
        spec = importlib.util.spec_from_file_location('icl057_franka_launch', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            'os.environ', {'ROBODOJO_KIT_PORTABLE_ROOT': directory}, clear=False
        ):
            config = module.app_config(ROOT, 0, Path(directory) / 'kit.log')
        for setting, suffix in (
            ('/app/cachePath=', 'cache'),
            ('/app/dataPath=', 'data'),
            ('/renderer/shaderCachePath=', 'shadercache'),
        ):
            self.assertIn(setting + str(Path(directory) / suffix), config['kit_args'])


class LifecycleCollector(FrankaCollector):
    settle_frames = 2

    def prepare(self):
        self.out = self.args.out
        self.out.mkdir()
        self.fps = 30
        self.report = {'robot_task_success': False, 'independent_task_success': False}
        self.events = []
        self.app = Mock()

    def create_environment(self):
        self.events.append('environment')
        self.env = Mock()

    def setup_scene(self):
        self.events.append('scene')

    def start_recording(self):
        self.events.append('recording')
        self.recorders['head'] = Mock()
        self.recorders['wrist'] = Mock()
        self.modalities = Mock(close=Mock(return_value={'frames': 2}))

    def run_expert(self):
        self.events.append('expert')
        return {'passed': True}

    def after_expert(self):
        self.events.append('after_expert')

    def return_home(self):
        self.events.append('home')

    def tick(self, phase):
        self.events.append(phase)
        self.frames += 1

    def home_error(self):
        return 0.0

    def finish_evidence(self):
        self.events.append('evidence')

    def check_success(self, checks, home_error):
        self.events.append('success')
        return checks['passed']


class FrankaCollectors(unittest.TestCase):
    def collector(self, cls, output, **kwargs):
        args = SimpleNamespace(out=output, preflight=False, gpu=0)
        native_root = (
            ROOT / 'src/tasks/ICL003_stack_blocks_three/collection_tools/franka/native'
        )
        return cls(args, native_root, **kwargs)

    def test_native_entries_work_from_an_unrelated_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for task in (
                'ICL003_stack_blocks_three',
                'ICL020_press_button_sequence',
                'ICL028_pack_objects_into_box',
            ):
                entry = (
                    ROOT
                    / 'src/tasks'
                    / task
                    / 'collection_tools/franka/native/run_franka.py'
                )
                with self.subTest(task=task):
                    result = subprocess.run(
                        [sys.executable, '-I', str(entry), '--help'],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('--franka-config', result.stdout)
                    self.assertIn('--preflight', result.stdout)

    def test_packing_code_hashes_cover_native_task_and_shared_implementations(self):
        import hashlib
        import inspect

        task = ROOT / 'src/tasks/ICL028_pack_objects_into_box/collection_tools/franka'
        native_root = task / 'native'
        with tempfile.TemporaryDirectory() as directory:
            collector = PackingCollector(SimpleNamespace(), native_root)
            collector.out = Path(directory)
            collector.row = {}
            collector.prepare_output()
            hashes = json.loads((collector.out / 'code_hashes.json').read_text())
            for path in native_root.glob('*.py'):
                self.assertEqual(
                    hashes['native/' + path.name],
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            resolved = {(task / key).resolve(): value for key, value in hashes.items()}
            for cls in (PackingCollector, FrankaCollector):
                path = Path(inspect.getfile(cls)).resolve()
                self.assertEqual(
                    resolved[path], hashlib.sha256(path.read_bytes()).hexdigest()
                )

    def test_tasks_use_the_shared_lifecycle_and_motion_methods(self):
        for cls in (StackBlocksCollector, ButtonSequenceCollector, PackingCollector):
            with self.subTest(task=cls.__name__):
                for name in (
                    'run',
                    'prepare',
                    'create_environment',
                    'start_recording',
                    'tick',
                    'run_path',
                    'move',
                    'return_home',
                    'close',
                ):
                    self.assertIs(getattr(cls, name), getattr(FrankaCollector, name))

    def test_lifecycle_runs_task_overrides_and_closes_each_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = self.collector(LifecycleCollector, Path(directory) / 'episode')
            self.assertEqual(collector.run(), 0)
            self.assertEqual(
                collector.events,
                [
                    'environment',
                    'scene',
                    'recording',
                    'expert',
                    'after_expert',
                    'home',
                    'final_settle',
                    'final_settle',
                    'evidence',
                    'success',
                ],
            )
            for writer in collector.recorders.values():
                writer.close.assert_called_once_with()
            collector.modalities.close.assert_called_once_with(expected_frames=2)
            collector.app.close.assert_called_once_with(
                wait_for_replicator=False, skip_cleanup=True
            )
            result = json.loads((collector.out / 'result.json').read_text())
            self.assertTrue(result['independent_task_success'])
            self.assertTrue(result['writers_closed'])

    def test_expert_failure_still_closes_writers_and_rejects_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = self.collector(LifecycleCollector, Path(directory) / 'episode')
            with patch.object(
                collector, 'run_expert', side_effect=RuntimeError('expert failed')
            ):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(collector.run(), 1)
            collector.recorders['head'].close.assert_called_once_with()
            collector.recorders['wrist'].close.assert_called_once_with()
            result = json.loads((collector.out / 'result.json').read_text())
            self.assertEqual(result['status'], 'failed')
            self.assertFalse(result['independent_task_success'])
            self.assertTrue(result['writers_closed'])

    def test_one_writer_failure_does_not_skip_other_writers(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = self.collector(LifecycleCollector, Path(directory) / 'episode')
            original = collector.start_recording

            def start_recording():
                original()
                collector.recorders['head'].close.side_effect = RuntimeError(
                    'flush failed'
                )

            with patch.object(
                collector, 'start_recording', side_effect=start_recording
            ):
                self.assertEqual(collector.run(), 1)
            collector.recorders['wrist'].close.assert_called_once_with()
            collector.modalities.close.assert_called_once_with(expected_frames=2)
            result = json.loads((collector.out / 'result.json').read_text())
            self.assertFalse(result['writers_closed'])
            self.assertFalse(result['robot_task_success'])
            self.assertFalse(result['independent_task_success'])

    def test_zero_exit_from_application_does_not_erase_failure_report(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = self.collector(LifecycleCollector, Path(directory) / 'episode')
            original = collector.prepare

            def prepare():
                original()
                collector.app.close.side_effect = SystemExit(0)

            with patch.object(collector, 'prepare', side_effect=prepare), patch.object(
                collector, 'run_expert', side_effect=RuntimeError('expert failed')
            ), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    collector.run()
            result = json.loads((collector.out / 'result.json').read_text())
            self.assertEqual(result['exit_code'], 1)
            self.assertFalse(result['independent_task_success'])

    def test_resident_application_and_scene_are_returned_to_the_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            application = Mock()
            state = {'RESIDENT_APP': application}
            collector = self.collector(
                LifecycleCollector, Path(directory) / 'episode', resident_state=state
            )
            original = collector.prepare

            def prepare():
                original()
                collector.app = application

            with patch.object(collector, 'prepare', side_effect=prepare):
                self.assertEqual(collector.run(), 0)
            application.close.assert_not_called()
            self.assertIs(state['LAST_ENV'], collector.env)
            self.assertIs(state['ACTIVE_CONTEXT'], collector)
            self.assertIs(state['LAST_REPORT'], collector.report)

    def test_capture_uses_one_render_and_preserves_the_physics_clock(self):
        import numpy as np
        import time

        collector = self.collector(StackBlocksCollector, Path('/unused'))
        collector.fps = 30
        collector.row = {'duration_limit_s': 30}
        collector.started = time.monotonic()
        collector.origin = 100
        simulator = SimpleNamespace(current_time_step_index=100, forward=Mock())
        render = Mock()

        def sim_step(render):
            simulator.current_time_step_index += 1

        collector.env = SimpleNamespace(
            dt=0.004,
            sim=SimpleNamespace(sim=simulator),
            sim_step=sim_step,
            step=Mock(),
            render=render,
        )
        collector.robots = {
            'left': SimpleNamespace(arm_name='arm', gripper_name='gripper')
        }
        collector.arm_sides = ('left',)
        collector.rm = SimpleNamespace(process_name=lambda name: name)
        collector.targets = {'left': np.zeros(7)}
        collector.velocities = {'left': np.zeros(7)}
        collector.grips = {'left': 0.04}
        collector.modalities = Mock()
        collector.callbacks = [Mock()]
        collector.recorders = {
            'head': Mock(
                capture=Mock(side_effect=lambda **kwargs: collector.env.render())
            ),
            'wrist': Mock(
                capture=Mock(side_effect=lambda **kwargs: collector.env.render())
            ),
        }
        controller = SimpleNamespace(ICL061MetaControl=lambda value: value)
        with patch.dict(sys.modules, {'icl061_control': controller}), patch.object(
            collector, 'after_capture'
        ), patch.object(collector, 'after_frame'):
            collector.tick('first')
            collector.tick('second')
        self.assertEqual(render.call_count, 2)
        self.assertIs(collector.env.render, render)
        self.assertEqual(collector.recording_step, 8)
        self.assertEqual(collector.callbacks[0].call_count, 8)
        context = collector.modalities.set_context.call_args.kwargs
        self.assertEqual(context['frame'], 1)
        self.assertEqual(context['step'], 8)
        self.assertEqual(context['absolute_step'], 108)
        self.assertEqual(context['timestamp'], 0.032)

    def test_robot_manager_overrides_are_restored_after_scene_failure(self):
        collector = self.collector(ButtonSequenceCollector, Path('/unused'))
        collector.r = {
            'arm_joint_names': ['joint1'],
            'finger_joint_names': ['finger1', 'finger2'],
            'gripper_open_m': 0.04,
            'arms': {'left': {'initial_joint_pos': [0.1]}, 'right': {'initial_joint_pos': [0.2]}},
        }
        original_setup, original_attach = Mock(), Mock()
        manager_type = type(
            'RobotManager',
            (),
            {'_setup_planner': original_setup, '_attach_scene_cfg': original_attach},
        )
        module = SimpleNamespace(RobotManager=manager_type)
        with patch.dict(sys.modules, {'env.robot_manager.robot_manager': module}):
            with self.assertRaisesRegex(RuntimeError, 'scene failed'):
                with collector.robot_manager_configuration():
                    self.assertIsNot(manager_type._setup_planner, original_setup)
                    manager = manager_type()
                    robot = SimpleNamespace(
                        SceneCfg=SimpleNamespace(init_state=SimpleNamespace(joint_pos={}))
                    )
                    cfg = {'robot_name': 'franka'}
                    manager._attach_scene_cfg(robot_name='franka', robots=(robot,), idx=1, cfg=cfg)
                    original_attach.assert_called_once_with(manager, 'franka', (robot,), 1, cfg)
                    self.assertEqual(
                        robot.SceneCfg.init_state.joint_pos,
                        {'joint1': 0.2, 'finger1': 0.04, 'finger2': 0.04},
                    )
                    raise RuntimeError('scene failed')
        self.assertIs(manager_type._setup_planner, original_setup)
        self.assertIs(manager_type._attach_scene_cfg, original_attach)

    def test_stacking_retains_lift_home_and_duration_conditions(self):
        collector = self.collector(StackBlocksCollector, Path('/unused'))
        collector.fps = 30
        collector.row = {'duration_limit_s': 10}
        collector.frames = 300
        collector.report = {
            'contacts': {'robot_blocks': {}},
            'lift_evidence': {'block_1': 0.036, 'block_2': 0.036},
        }
        self.assertTrue(collector.check_success({'passed': True}, 0.059))
        collector.report['lift_evidence']['block_2'] = 0.035
        self.assertFalse(collector.check_success({'passed': True}, 0))
        collector.report['lift_evidence']['block_2'] = 0.036
        self.assertFalse(collector.check_success({'passed': True}, 0.06))
        collector.frames = 301
        self.assertFalse(collector.check_success({'passed': True}, 0))

    def test_button_and_packing_keep_their_motion_overrides(self):
        button = self.collector(ButtonSequenceCollector, Path('/unused'))
        self.assertFalse(button.use_fabric)
        self.assertTrue(button.per_arm_home)
        self.assertEqual(button.velocity_feedforward, 0.8)
        self.assertEqual(button.tracking_frames, 18)
        self.assertEqual(button.settle_frames, 61)
        packing = self.collector(PackingCollector, Path('/unused'))
        packing.motion_policy = {'free_motion_factor': 2}
        self.assertEqual(packing.motion_factor('approach_object'), 2)
        self.assertEqual(packing.motion_factor('left_home'), 2)
        self.assertEqual(packing.motion_factor('grasp_object'), 1)


if __name__ == '__main__':
    unittest.main()
