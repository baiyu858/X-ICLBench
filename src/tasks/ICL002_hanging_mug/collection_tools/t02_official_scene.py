"""Preserve native T02 fixture and asset poses; select the original single-cup goal."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from copy import deepcopy
import json
from pathlib import Path
import random
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]

def select_layout(repo, seed, layout_seed=None, layout_index=None):
    if (layout_seed is None) != (layout_index is None):
        raise ValueError('Specify layout seed/index together')
    from core.common.asset_paths import asset_root
    root = asset_root(repo) / 'Eval_Layout/RoboDojo/arx_x5'
    if layout_seed is None:
        return root / '0' / 'hang_mugs_0.json'
    return root / str(layout_seed) / f'hang_mugs_{layout_index}.json'

def single_mug_layout(source):
    layout = deepcopy(source)
    rack = layout['Geometry']['cup_holder'][0]
    meta = _public_loads((ROOT / 'assets/t02_usd_bundle/assets/cup_holder/00000/metadata.json').read_text())
    frames = meta['passive']['functional']['handle_support_point']['frame']
    rotation = Rotation.from_quat(np.roll(rack['default_ori'], -1)).as_matrix()
    points = np.asarray([frame[:3] for frame in frames]) @ rotation.T + np.asarray(rack['default_pos'])
    highest = int(np.argmax(points[:, 2]))
    profile_data = _public_loads((ROOT / 'assets/t02_usd_bundle/single_wall_pinch_profiles.json').read_text())
    supported = {int(category) for (category, row) in profile_data['mugs'].items() if any((p.get('fully_open_descent_checked') and p.get('pregrasp_command_m') == 0.044 for p in row.get('profiles', [])))}
    candidates = [item for item in layout['Rigid']['mug'] if int(item['category_idx']) in supported]
    if not candidates:
        categories = sorted({int(item['category_idx']) for item in layout['Rigid']['mug']})
        raise ValueError(f'Official layout has no validated wall-pinch mug; categories={categories}')
    chosen = min(candidates, key=lambda item: float(np.linalg.norm(np.asarray(item['default_pos'])[:2] - points[highest, :2])))
    source_label = chosen['label']
    chosen['label'] = 'mug0'
    layout['Rigid'] = {'mug': [chosen]}
    return (layout, {'source_mug_label': source_label, 'target_hook_index': highest, 'grasp_supported_categories': sorted(supported), 'task_scope': 'one selected mug on highest hook; not the upstream three-mug reward'})

def metadata_from_layout(layout, selection, source):
    objects = {}
    for (kind, category) in (('Rigid', 'mug'), ('Geometry', 'cup_holder')):
        for item in layout[kind][category]:
            objects[item['label']] = {'category': category, 'category_idx': item['category_idx'], 'position_m': list(item['default_pos']), 'quaternion_wxyz': list(item['default_ori']), 'mass_kg': item.get('physics', {}).get('mass'), 'scale': list(item['scale'])}
    return {'source_layout': str(source), 'objects': objects, 'target_mug': 'mug0', 'environment': 'official', 'layout_adaptation': False, 'selection': selection}

def prepare_official_episode(output, seed, repo, layout_seed=None, layout_index=None):
    import yaml
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    from core.common.asset_paths import asset_root
    source = select_layout(repo, seed, layout_seed, layout_index)
    (layout, selection) = single_mug_layout(_public_loads(source.read_text()))
    from core.common.seeded_scene import perturb_xy
    if layout_seed is None:
        perturb_xy(layout, seed, ('mug0',), radius=0.008)
    metadata = metadata_from_layout(layout, selection, source)
    metadata['generated_seed'] = seed
    preset = yaml.safe_load((Path(repo) / 'env_cfg/arx_x5.yml').read_text())
    config = yaml.safe_load((Path(repo) / 'env_cfg/robot' / f"{preset['config']['robot']}.yml").read_text())
    metadata['robot_configs'] = config['robots']
    metadata['scene_interface'] = DEFAULT_SCENE_PROFILE.metadata(seed)
    metadata['asset_verification'] = {}
    for (name, item) in metadata['objects'].items():
        kind = 'Rigid' if name == 'mug0' else 'Geometry'
        relative = Path(item['category']) / f"{item['category_idx']:05d}" / 'object.usdz'
        bundled = ROOT / 'assets/t02_usd_bundle/assets' / relative
        native = asset_root(Path(repo)) / 'Object/RoboDojo' / kind / relative
        checksum = hashlib.sha256(native.read_bytes()).hexdigest()
        if checksum != hashlib.sha256(bundled.read_bytes()).hexdigest():
            raise ValueError(f'Native {name} asset differs from geometry-catalog source: {native}')
        metadata['asset_verification'][name] = {'source': str(native), 'sha256': checksum}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source_layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    (output / 'scene_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return (layout, metadata)
