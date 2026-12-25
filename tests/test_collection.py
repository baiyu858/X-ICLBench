"""CPU tests for public collection behavior; no simulator is started."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from collection_pipeline import launcher as collection


class CollectionContract(unittest.TestCase):
    def test_every_public_variant_has_a_real_episode_entry(self):
        for task, config in collection.task_configs().items():
            expected = ['clean'] if task == 'ICL017_clamp_pick_place' else ['clean', 'hard']
            self.assertEqual(config['splits'], expected, task)
            for split in config['splits']:
                with self.subTest(task=task, split=split), contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(collection.main(['--task', task, '--split', split, '--dry-run']), 0)
                    command = json.loads(output.getvalue())['commands'][0]
                    entry = command[command.index('--entry') + 1]
                    self.assertTrue((ROOT / 'src/tasks' / task / entry).is_file())
                    self.assertFalse(any('/nas/' in arg or '/autodl-fs/' in arg for arg in command))

    def test_franka_pilot_command_targets_the_franka_implementation(self):
        layout = (ROOT / 'src/tasks/ICL059_push_T/collection_tools/franka/native'
                  / 'configs/pilot_layout.json')
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(collection.main([
                '--robot', 'franka', '--task', 'ICL059', '--franka-layout',
                str(layout), '--dry-run',
            ]), 0)
        report = json.loads(output.getvalue())
        command = report['commands'][0]
        self.assertEqual(report['robot'], 'franka')
        self.assertTrue(command[1].endswith('collection_tools/franka/native/run_icl059.py'))
        self.assertEqual(command[command.index('--layout') + 1], str(layout))
        self.assertEqual(report['verified_splits'], [])

    def test_franka_sample_routes_to_the_registered_expert_and_plan(self):
        for task, split, case, entry in [
            ('ICL001', 'clean', '0', 'native/run_icl001.py'),
            ('ICL001', 'hard', '0', 'native/run_icl001.py'),
            ('ICL005', 'hard', '4', 'native/run_icl005.py'),
            ('ICL010', 'hard', '18', 'native/run_franka.py'),
            ('ICL032', 'hard', '0', 'native/run_x5_clean.py'),
            ('ICL002', 'clean', '0', 'variants/local_clean/run_icl002.py'),
            ('ICL002', 'hard', '0', 'variants/local_clean/run_icl002.py'),
            ('ICL003', 'clean', '0', 'native/run_franka.py'),
            ('ICL003', 'hard', '1', 'native/run_franka.py'),
            ('ICL011', 'clean', '0', 'variants/ljx_clean/run_franka.py'),
            ('ICL011', 'hard', '0', 'variants/ljx_clean/run_franka.py'),
            ('ICL013', 'clean', '0', 'variants/ljx_clean/run_franka.py'),
            ('ICL013', 'hard', '0', 'variants/ljx_clean/run_franka.py'),
            ('ICL012', 'clean', '0', 'native/run_franka.py'),
            ('ICL012', 'hard', '0', 'native/run_franka.py'),
            ('ICL014', 'clean', '1', 'native/run_franka.py'),
            ('ICL014', 'hard', '1', 'native/run_franka.py'),
            ('ICL030', 'clean', '0', 'native/run_franka.py'),
            ('ICL030', 'hard', '0', 'native/run_franka.py'),
            ('ICL053', 'clean', '0', 'native/run_franka.py'),
            ('ICL053', 'hard', '0', 'native/run_franka.py'),
            ('ICL016', 'clean', '0', 'native/run_franka.py'),
            ('ICL016', 'hard', '0', 'native/run_franka.py'),
            ('ICL017', 'clean', '0', 'native/run_icl017_shared_red_tongs_natural_v39.py'),
            ('ICL017', 'hard', '0', 'native/run_icl017_shared_red_tongs_natural_v39.py'),
            ('ICL018', 'clean', '0', 'native/run_franka.py'),
            ('ICL018', 'hard', '5', 'native/run_franka.py'),
            ('ICL020', 'clean', '0', 'native/run_franka.py'),
            ('ICL020', 'hard', '0', 'native/run_franka.py'),
            ('ICL028', 'clean', '0', 'native/run_franka.py'),
            ('ICL028', 'hard', '11', 'native/run_franka.py'),
            ('ICL035', 'clean', '0', 'native/run_franka.py'),
            ('ICL035', 'hard', '0', 'native/run_franka.py'),
            ('ICL040', 'clean', '0', 'native/run_franka.py'),
            ('ICL040', 'hard', '0', 'native/run_franka.py'),
            ('ICL050', 'clean', '0', 'variants/local_clean/run_franka.py'),
            ('ICL049', 'hard', '0', 'variants/local_clean/run_franka.py'),
            ('ICL050', 'hard', '0', 'variants/local_clean/run_franka.py'),
            ('ICL057', 'hard', '0', 'native/run_franka.py'),
            ('ICL060', 'hard', '1', 'native/run_icl060_franka.py'),
            ('ICL059', 'hard', '0', 'native/run_icl059.py'),
            ('ICL061', 'hard', '0', 'variants/hard/icl061_demo.py'),
            ('ICL062', 'hard', '3', 'variants/hard/run_icl062_safe.py'),
        ]:
            with self.subTest(task=task, split=split), contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(collection.main([
                    '--robot', 'franka', '--task', task, '--split', split,
                    '--start-episode', case, '--dry-run', '--franka-preflight',
                ]), 0)
            report = json.loads(output.getvalue())
            command = report['commands'][0]
            self.assertFalse(report['requires_native_arguments'])
            self.assertIn('--preflight', command)
            self.assertEqual(command[command.index('--case') + 1], case)
            self.assertTrue(Path(command[command.index('--plan') + 1]).is_file())
            self.assertTrue(command[1].endswith('/collection_tools/franka/' + entry))

    def test_franka_class_entry_exposes_shared_native_arguments(self):
        from collection_pipeline.franka import native_entry_contract
        for task in ('ICL003', 'ICL020', 'ICL028'):
            entry = next((ROOT / 'src/tasks').glob(task + '*/collection_tools/franka/native/run_franka.py'))
            contract = native_entry_contract(entry)
            with self.subTest(task=task):
                self.assertTrue(contract['main_guard'])
                self.assertTrue(contract['cli'])
                self.assertEqual(contract['flags'],
                                 ['--case', '--franka-config', '--gpu', '--out', '--plan', '--preflight'])

    def test_franka_sample_rejects_failed_report_with_zero_exit(self):
        def worker(command, **kwargs):
            output = Path(command[command.index('--out') + 1])
            output.mkdir(parents=True)
            (output / 'result.json').write_text('{"status":"failed","robot_task_success":false}')
            return unittest.mock.Mock(wait=lambda **_kwargs: 0)

        with tempfile.TemporaryDirectory() as directory, patch(
            'collection_pipeline.franka.subprocess.Popen', side_effect=worker,
        ), contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(collection.main([
                '--robot', 'franka', '--task', 'ICL020', '--split', 'clean', '--output', directory,
            ]), 1)
            self.assertIn('failed acceptance', errors.getvalue())

    def test_franka_source_candidate_does_not_fall_back_to_x5(self):
        from collection_pipeline.franka import registrations

        name = 'ICL003_stack_blocks_three'
        config = registrations(ROOT)[name]
        config.pop('sample_cases')
        with (
            patch('collection_pipeline.franka.registrations', return_value={name: config}),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(collection.main([
                '--robot', 'franka', '--task', name, '--check',
            ]), 2)
        report = json.loads(output.getvalue())
        self.assertFalse(report['ready'])
        self.assertTrue(report['source_available'])
        self.assertFalse(report['integrated_pilot'])

    def test_private_task_is_excluded_from_franka_public_commands(self):
        from collection_pipeline.franka import registrations

        self.assertNotIn('ICL036_organize_table', registrations(ROOT))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(collection.main(['--robot', 'franka', '--list']), 0)
        self.assertNotIn('ICL036', output.getvalue())
        with (
            contextlib.redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit) as exited,
        ):
            collection.main(['--robot', 'franka', '--task', 'ICL036', '--check'])
        self.assertEqual(exited.exception.code, 2)
        self.assertIn('Unknown task', errors.getvalue())

    def test_franka_native_entry_uses_selected_task_and_split(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(collection.main([
                '--robot', 'franka', '--task', 'ICL001', '--split', 'hard',
                '--dry-run', '--', '--gpu', '0', '--layout', '/tmp/layout.json',
                '--out', '/tmp/franka-episode', '--preflight',
            ]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report['mode'], 'native-entry')
        self.assertEqual(report['entry'], 'native/run_icl001.py')
        self.assertEqual(report['commands'][0][1], str(
            ROOT / 'src/tasks/ICL001_pick_place_block/collection_tools/franka/native/run_icl001.py'))
        self.assertEqual(report['commands'][0][-1], '--preflight')

    def test_franka_shared_capture_helper_preserves_clock_contract(self):
        from core.common.franka.collection_tools.capture import capture_step
        self.assertEqual(capture_step(30, 0.004, 30), 250)
        with self.assertRaises(ValueError):
            capture_step(1, 0.1, 30)

    def test_franka_check_uses_the_selected_split_source(self):
        for split, expected_entry, expected_selection in [
            ('clean', 'variants/local_clean/run_icl002.py', 'l20_delivered_controller'),
            ('hard', 'variants/local_clean/run_icl002.py', 'integrated_frozen_sample'),
        ]:
            with (
                self.subTest(split=split),
                patch.dict(os.environ, {'ROBODOJO_ROOT': '/nonexistent-robodojo'}),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(collection.main([
                    '--robot', 'franka', '--task', 'ICL002', '--split', split, '--check',
                ]), 2)
            report = json.loads(output.getvalue())
            self.assertEqual(report['entry'], expected_entry)
            self.assertEqual(report['source_selection'], expected_selection)

    def test_renamed_task_ids_resolve_to_the_same_collector(self):
        configs = collection.task_configs()
        for task in configs:
            self.assertRegex(task, r'^ICL[0-9]{3}_')
        for old, new in [('T1', 'ICL001'), ('T3', 'ICL003'), ('T14', 'ICL014'),
                         ('T15', 'ICL035'), ('T20', 'ICL020'), ('T32', 'ICL032')]:
            with self.subTest(old=old, new=new):
                self.assertEqual(collection.resolve_task(old, configs),
                                 collection.resolve_task(new, configs))

    def test_a_diagnostic_or_failed_result_is_never_accepted(self):
        cases = [({'success': False}, 0), ({'success': True}, 1),
                 ({'success': True, 'expert_data_eligible': False}, 0),
                 ({'success': True, 'planning_only': True}, 0),
                 ({'success': True, 'failure_reasons': ['collision']}, 0)]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            self.assertFalse(collection.accepted_episode(p, 0))
            for result, code in cases:
                (p / 'result.json').write_text(json.dumps(result))
                self.assertFalse(collection.accepted_episode(p, code))
            (p / 'result.json').write_text(json.dumps({'success': True, 'expert_data_eligible': True}))
            self.assertTrue(collection.accepted_episode(p, 0))

    def test_retry_preserves_failure_and_keeps_success_paths_valid(self):
        actual_popen = subprocess.Popen
        attempts = []
        def fake_native(command, **kwargs):
            native = command[command.index('--') + 1:]
            out = native[native.index('--output-dir') + 1]
            success = bool(attempts)
            attempts.append(out)
            code = ('import pathlib,json,sys; p=pathlib.Path(sys.argv[1]); p.mkdir(parents=True); '
                    'ok=sys.argv[2]=="yes"; (p/"result.json").write_text(json.dumps('
                    '{"success":ok,"output_dir":str(p),"expert_data_eligible":ok})); '
                    'raise SystemExit(0 if ok else 1)')
            return actual_popen([sys.executable, '-c', code, out, 'yes' if success else 'no'], **kwargs)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'collection'
            with patch.object(collection, 'check_runtime', return_value={'ready': True}), \
                 patch.object(collection.subprocess, 'Popen', side_effect=fake_native), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                result = collection.main(['--task', 'T02', '--attempts', '2', '--output', str(output)])
            self.assertEqual(result, 0)
            accepted = output / 'episode_000'
            failed = output / '.attempts/episode_000_attempt_00'
            self.assertTrue(failed.is_dir())
            self.assertFalse(json.loads((failed / 'result.json').read_text())['success'])
            self.assertEqual(json.loads((accepted / 'result.json').read_text())['output_dir'], str(accepted))
            self.assertTrue(collection.accepted_episode(accepted, 0))

    def test_existing_episode_is_protected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / 'episode_000'
            directory.mkdir()
            marker = directory / 'user-file'
            marker.write_text('keep me')
            with patch.object(collection, 'check_runtime', return_value={'ready': True}), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                collection.main(['--task', 'T02', '--output', temporary])
            self.assertEqual(marker.read_text(), 'keep me')

    def test_native_output_override_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            collection.main(['--task', 'T02', '--dry-run', '--', '--output-dir', '/tmp/unmanaged'])

    def test_dynamic_background_dependency_and_root_config_are_bundled(self):
        task = ROOT / 'src/tasks/ICL001_pick_place_block'
        self.assertTrue((task / 'randomization.json').is_file())
        self.assertTrue((ROOT / 'src/core/common/background_randomization.py').is_file())

    def test_seeded_hanging_hard_uses_slot_without_a_saved_layout(self):
        for episode in [0, 49, 50, 74]:
            args = collection.native_arguments('ICL002_hanging_mug', 'hard', 0, 42, episode, 42, Path('/tmp/episode'))
            self.assertIn('--generated-hard', args)
            self.assertNotIn('--hard-layout-file', args)
            self.assertEqual(args[args.index('--hard-episode-index') + 1], str(episode))

    def test_t01_hard_slots_do_not_select_nonexistent_native_templates(self):
        for episode in [0, 49, 74]:
            args = collection.native_arguments('ICL001_pick_place_block', 'hard', 0, 42, episode, 42, Path('/tmp/episode'))
            self.assertEqual(args[args.index('--layout-id') + 1], '0')
            self.assertEqual(args[args.index('--hard-episode-index') + 1], str(episode))


if __name__ == '__main__':
    unittest.main()
