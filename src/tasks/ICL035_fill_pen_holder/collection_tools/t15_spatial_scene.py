"""Generate a single-pen scene using approved A-cup geometry."""
import copy
import json
from pathlib import Path

from collection_pipeline.resource_paths import loads
from t15_dimensions import scaled_holder_geometry

ROOT = Path(__file__).resolve().parents[1]


def prepare_spatial_episode(seed, output):
    from t15_hard import randomize_scene
    from core.common.distractor_assets import file_sha256

    spec = loads((ROOT / 'configs/scene_assets.json').read_text())
    for name, paths in spec['assets'].items():
        for field in ('usd', 'metadata'):
            if file_sha256(paths[field]) != spec['asset_specs'][name][field + '_sha256']:
                raise ValueError(f'Changed T15 asset: {name}/{field}')
    scene = loads((ROOT / 'configs/task_scene.json').read_text())
    catalog = loads(Path(spec['geometry_catalog']).read_text())['assets']
    cup = catalog['cup/00001']
    metadata = {
        'seed': seed, 'target_count': 1, 'target_labels': ['target0'],
        'task_scope': 'place one pen upright inside the fixed A-shaped pen holder',
        'holder_label': 'pen_holder', 'holder_asset': 'cup/00001',
        'assets': {'target0': spec['assets']['pen/00001'], 'pen_holder': spec['assets']['cup/00001']},
        'geometry': {'pens': {'target0': catalog['pen/00001']},
                     'holder': scaled_holder_geometry(cup, scene['Rigid']['cup'][0]['scale'])},
        'holder_collision_geometry': copy.deepcopy(cup),
    }
    scene, sampling = randomize_scene(scene, metadata, seed)
    metadata.update(layout_resampled=True, layout_policy=sampling['policy'], hard_layout=sampling)
    output = Path(output)
    (output / 'source_layout.json').write_text(json.dumps(scene, indent=2) + '\n')
    (output / 'runtime_layout.json').write_text(json.dumps(scene, indent=2) + '\n')
    (output / 'scene_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return scene, metadata
