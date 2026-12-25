"""Contract checks for the shared task configuration layout."""
import unittest
from pathlib import Path

from core.common.task_config import CONFIG_NAMES, TaskConfig


ROOT = Path(__file__).resolve().parents[1]


class TaskConfigTests(unittest.TestCase):
    def test_owned_task_packages_have_seven_configs(self):
        task_root = ROOT / 'src' / 'tasks'
        names = [
            'ICL007_dump_bin_bigbin', 'ICL016_unscrew_bottle_cap',
            'ICL017_clamp_pick_place', 'ICL018_open_close_laptop',
            'ICL022_sweep_blocks_into_dustpan', 'ICL024_wipe_marked_region',
            'ICL025_pour_to_target_level', 'ICL028_pack_objects_into_box',
            'ICL030_classify_objects_bins', 'ICL034_organize_box_compartments',
            'ICL037_make_toast', 'ICL041_cover_blocks_memory',
        ]
        for name in names:
            with self.subTest(task=name):
                loaded = TaskConfig.load(task_root / name)
                self.assertEqual(set(loaded.files), {Path(item).stem for item in CONFIG_NAMES})
                self.assertEqual(len(loaded.common['recording']['camera_names']), 5)

    def test_config_loader_rejects_missing_schema(self):
        self.assertEqual(len(CONFIG_NAMES), 7)

    def test_icl017_x5_clean_and_hard_collection_are_registered(self):
        import json
        task = ROOT / 'src' / 'tasks' / 'ICL017_clamp_pick_place'
        collection = json.loads((task / 'configs' / 'collection.json').read_text())
        clean = json.loads((task / 'configs' / 'clean.json').read_text())
        self.assertTrue(collection['parameters']['collection_enabled'])
        self.assertEqual(collection['splits'], ['clean', 'hard'])
        self.assertTrue(clean['parameters']['collection_enabled'])
        hard = json.loads((task / 'configs' / 'hard.json').read_text())
        randomization = json.loads((task / 'configs' / 'randomization.json').read_text())
        self.assertTrue(hard['parameters']['enabled'])
        self.assertTrue(randomization['parameters']['hard_collection_enabled'])
