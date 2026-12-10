"""Use official push_T scene and loader, replacing only explicit local assets."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
from layout_assets import ROOT, load_layout

def prepare_episode(episode_id, split, output, *, seed=None, layout_shift_y=0.0, layout_shift_x=0.0, layout_yaw_deg=0.0):
    from core.common.official_environment import CLEAN_TABLE_COLOR_RGB
    (layout, assets, _) = load_layout(episode_id if seed is None else seed, split)
    source_layout = copy.deepcopy(layout)
    layout = {key: copy.deepcopy(value) for (key, value) in layout.items() if not key.startswith('_')}
    if not -0.08 <= layout_shift_x <= 0.08:
        raise ValueError('Lateral layout shift must stay within 8 cm')
    if not -0.12 <= layout_shift_y <= 0.0:
        raise ValueError('Layout adjustment must be an inward Y shift of at most 12 cm')
    if not -15.0 <= layout_yaw_deg <= 15.0:
        raise ValueError('Common object/goal yaw adjustment must stay within 15 degrees')
    if layout_shift_y or layout_shift_x:
        for kind in ('Rigid', 'Geometry'):
            for group in layout.get(kind, {}).values():
                for item in group:
                    if item.get('label') in ('t', 'target_t'):
                        item['default_pos'][0] += layout_shift_x
                        item['xlim'] = [item['default_pos'][0]] * 2
                        item['default_pos'][1] += layout_shift_y
                        item['ylim'] = [item['default_pos'][1]] * 2
    if layout_yaw_deg:
        (c, s) = (math.cos(math.radians(layout_yaw_deg) / 2), math.sin(math.radians(layout_yaw_deg) / 2))
        for kind in ('Rigid', 'Geometry'):
            for group in layout.get(kind, {}).values():
                for item in group:
                    if item.get('label') in ('t', 'target_t'):
                        (w, x, y, z) = item['qpos']
                        orientation = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
                        item['qpos'] = orientation
                        item['default_ori'] = orientation.copy()
    layout['Table']['color'] = list(CLEAN_TABLE_COLOR_RGB)
    source = ROOT / 'configs/task_scene.json'
    metadata = dict(layout_adjustment=dict(translation_m=[layout_shift_x, layout_shift_y, 0.0], common_yaw_adjustment_deg=layout_yaw_deg, labels=['t', 'target_t'], source_preserved=True), episode_id=episode_id, generated_seed=seed, split=split, source_layout=str(source), source_layout_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), assets=assets, table_color_rgb=list(CLEAN_TABLE_COLOR_RGB), source_task='RoboDojo/push_T', metric_calibrated=False, hard_distractors_reconstructed=False)
    output = Path(output)
    (output / 'source_layout.json').write_text(json.dumps(source_layout, indent=2) + '\n')
    (output / 'layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    (output / 'scene_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return (layout, metadata)

@contextmanager
def local_asset_loading(assets):
    from env.scene_manager.scene_manager import SceneManager
    original = SceneManager.create_scene_object
    loaded = []

    def create(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        label = inst_cfg.get('label')
        if label in assets:
            asset_to_spawn = str(Path(assets[label]).resolve(strict=True))
            inst_cfg['usd_path'] = asset_to_spawn
            loaded.append(dict(label=label, path=asset_to_spawn, prim_path=prim_path))
        return original(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)
    SceneManager.create_scene_object = create
    try:
        yield loaded
    finally:
        SceneManager.create_scene_object = original
