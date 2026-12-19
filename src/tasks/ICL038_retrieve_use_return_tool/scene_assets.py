"""Locate the repository and native simulation assets used by ICL038."""
import json
from pathlib import Path
import os

from collection_pipeline.resource_paths import configure
from core.common.episode_usd import EpisodeUsdAssets


class ICL038SceneAssets(EpisodeUsdAssets):
    task_root = Path(__file__).resolve().parent

    def __init__(self, episode):
        configure()
        super().__init__(episode, {
            'robodojo': os.environ['ROBODOJO_ASSET_ROOT'],
            'shared': os.environ['XICLBENCH_SHARED_ASSETS'],
            'task': self.task_root / 'assets',
        })

    def legacy_path(self, path):
        value = path.as_posix()
        prefixes = (
            ('shared', '/shared_runtime/assets/'),
            ('shared', '/src/assets/shared/'),
            ('task', f'/{self.task_root.name}/assets/'),
            ('robodojo', '/Assets/'),
        )
        for name, marker in prefixes:
            if marker in value:
                return self.roots[name] / value.rsplit(marker, 1)[1]
        if path.name == 'table_texture.png':
            return self.episode / path.name
        return None

    def prepare_recording(self, output):
        result = json.loads((self.episode / 'result.json').read_text())
        if result.get('task') not in ('ICL038', self.task_root.name):
            raise ValueError('Expected an ICL038 result.json')
        layout = result.get('layout', {})
        for key in ('cabinet_asset_sha256', 'eraser_asset_sha256'):
            for name, digest in layout.get(key, {}).items():
                # These JSON files document the build; the scene does not load them.
                if Path(name).suffix != '.json':
                    self.verify_asset(str(self.task_root / name), digest)
        layers = ['initial_scene.usda']
        hard = self.episode / 'hard_scene.json'
        if hard.is_file():
            scene = json.loads(hard.read_text())
            layers.insert(0, 'hard_scene_overrides.usda')
            for light in scene.get('lighting', ()):
                if light.get('texture_sha256'):
                    self.verify_asset(light['texture'], light['texture_sha256'])
            for item in scene.get('distractors', ()):
                asset = item['asset']
                self.verify_asset(asset['resolved_path'], asset['sha256'])
                for name, digest in asset.get('dependencies', {}).items():
                    if Path(name).name in {'.packman.lock', '.packman.sha1'}:
                        continue
                    self.verify_asset(str(Path(asset['catalog_directory']) / name), digest)
            texture_hash = scene.get('applied_table', {}).get('texture_sha256')
            if texture_hash:
                self.verify_asset(scene['table']['texture_file'], texture_hash)
        elif result.get('dataset_split') == 'hard':
            raise FileNotFoundError(hard)
        return self.prepare(output, layers)
