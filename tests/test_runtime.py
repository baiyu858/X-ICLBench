"""Verify shared module selection and relocated resources for every task."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


class CommonModules(unittest.TestCase):
    def test_hard_plan_hashes_the_selected_shared_modules(self):
        code = '''
import hashlib, sys
from pathlib import Path
from collection_pipeline.resource_paths import configure
from collection_pipeline.module_registry import module_path
root = configure('ICL032_sort_blocks_size')
sys.path.insert(0, str(root / 'src'))
from tasks.ICL032_sort_blocks_size.collection_tools.t32_hard import batch_plan
plan = batch_plan(42, 42, count=1)
for name, expected in plan['shared_sources_sha256'].items():
    assert hashlib.sha256(module_path(name).read_bytes()).hexdigest() == expected
'''
        result = subprocess.run([sys.executable, '-c', code],
            env={**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'PYTHONDONTWRITEBYTECODE': '1'},
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_task_resolves_its_selected_implementations_in_a_fresh_process(self):
        # Resolve specs without importing simulator extensions. Checking only
        # --help would miss runtime modules imported later during collection.
        code = '''
import importlib.util, json, os, sys
from pathlib import Path
from collection_pipeline.resource_paths import configure, expand_path
from collection_pipeline.module_registry import module_paths
configure(sys.argv[1])
task = Path(os.environ['XICLBENCH_TASK_ROOT'])
root = configure()
import core.common
for name, relative in json.loads((task / 'configs/modules.json').read_text())['modules'].items():
    actual = Path(importlib.util.find_spec('core.common.' + name).origin).resolve()
    assert actual == (root / relative).resolve(), (name, actual, relative)
    assert module_paths()[name] == actual
    assert Path(expand_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime/' + name + '.py')).resolve() == actual
from core.common.clutter_selection import CURATED_CATALOG
from core.common.distractor_assets import DEFAULT_CATALOG
assets = Path(os.environ['XICLBENCH_SHARED_ASSETS'])
# Tasks can supply their own frozen catalog; optional legacy defaults need
# the relocated resource root even when that catalog is not selected.
assert CURATED_CATALOG.is_relative_to(assets), CURATED_CATALOG
assert DEFAULT_CATALOG.is_relative_to(assets), DEFAULT_CATALOG
assert Path(expand_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime/assets/distractors/unified/catalog.json')).is_file()
'''
        for manifest in sorted((ROOT / 'src/tasks').glob('*/configs/modules.json')):
            task = manifest.parent.parent.name
            with self.subTest(task=task):
                result = subprocess.run([sys.executable, '-c', code, task],
                    env={**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'PYTHONDONTWRITEBYTECODE': '1'},
                    capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_identical_implementations_are_stored_once_and_task_overrides_stay_local(self):
        implementations = {}
        for manifest in sorted((ROOT / 'src/tasks').glob('*/configs/modules.json')):
            task = manifest.parent.parent
            self.assertFalse((task / 'runtime').exists())
            for name, relative in json.loads(manifest.read_text())['modules'].items():
                path = ROOT / relative
                self.assertTrue(path.is_file(), relative)
                implementations.setdefault((name, path.read_bytes()), set()).add(relative)
        for (name, _), paths in implementations.items():
            with self.subTest(module=name):
                self.assertEqual(len(paths), 1, paths)


if __name__ == '__main__':
    unittest.main()
