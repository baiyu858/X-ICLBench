"""Regression checks for portable native integrity manifests."""
import io
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from collection_pipeline.resource_paths import load, canonical_config, x5_config_digest


class ResourceConfiguration(unittest.TestCase):
    def test_icl020_generates_four_color_buttons_from_native_template(self):
        root = Path(__file__).resolve().parents[1]
        code = '''
import random
import sys
from collection_pipeline.resource_paths import configure
root = configure('ICL020_press_button_sequence')
sys.path.insert(0, str(root / 'src'))
from tasks.ICL020_press_button_sequence.collection_tools.expert.scene import generate_layout
template = {'Articulation': {'SpringButton': [
    {'label': f'button{i}', 'category_idx': category}
    for i, category in enumerate((2, 2, 3))]}, 'Geometry': {'number_card': [{}]}}
layout = generate_layout(42, template, random.Random(42))
assert layout == generate_layout(42, template, random.Random(42))
assert layout != generate_layout(43, template, random.Random(43))
buttons = layout['Articulation']['SpringButton']
assert [(item['label'], item['category_idx']) for item in buttons] == [
    ('button0', 2), ('button1', 3), ('button2', 5), ('button3', 4)]
assert len({tuple(item['default_pos']) for item in buttons}) == 4
assert 'number_card' not in layout['Geometry']
assert len(template['Articulation']['SpringButton']) == 3
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root / 'src'),
                                     'PYTHONDONTWRITEBYTECODE': '1'},
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_icl057_hard_bundle_loads_without_the_original_fs_mount(self):
        root = Path(__file__).resolve().parents[1]
        code = '''
import os, sys
from pathlib import Path
from collection_pipeline.resource_paths import configure
configure('ICL057_play_Xylophone')
task = Path(os.environ['XICLBENCH_TASK_ROOT'])
sys.path.insert(0, str(task.parent.parent))
from tasks.ICL057_play_Xylophone.collection_tools.hard_interface import config
for slot in (0, 49, 50, 74):
    selected = config(slot, 42)
    assert Path(selected.catalog_path).is_relative_to(task / 'assets')
    assert len(selected.distractor_asset_ids) == 15
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root / 'src'),
                                     'PYTHONDONTWRITEBYTECODE': '1'},
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_integrity_manifest_expands_path_keys_and_values(self):
        with patch.dict(os.environ, {'XICLBENCH_SHARED_ASSETS': '/tmp/shared'}):
            source = {'${XICLBENCH_SHARED_ASSETS}/model.usd': {
                'source': '${XICLBENCH_SHARED_ASSETS}/texture.png'}}
            result = load(io.StringIO(json.dumps(source)))
            self.assertEqual(result, {'/tmp/shared/model.usd': {'source': '/tmp/shared/texture.png'}})
            self.assertEqual(canonical_config(result), source)

    def test_planner_digest_survives_relocation_but_detects_joint_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'curobo.yml'

            def write(root, limit):
                path.write_text(json.dumps({'robot_cfg': {'kinematics': {
                    'asset_root_path': root, 'urdf_path': root + '/X5A.urdf',
                    'joint_limits': [-limit, limit]}}}))
                return x5_config_digest(path)

            original = write('/first/assets/x5', 3.14)
            self.assertEqual(original, write('/another/assets/x5', 3.14))
            self.assertNotEqual(original, write('/another/assets/x5', 2.0))


if __name__ == '__main__':
    unittest.main()
