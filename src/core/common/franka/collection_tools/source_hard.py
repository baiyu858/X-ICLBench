"""Restore recorded Hard table appearance, lighting and static distractors."""
import copy
import hashlib
import json
from pathlib import Path
import sys


def replay_source_hard(env, row, output):
    from pxr import UsdLux
    from shared_runtime.table_appearance import apply_table_appearance
    from shared_runtime.hard_lighting import apply_icl053_lighting
    from shared_runtime.hard_scene_usd import spawn_distractor

    scene = copy.deepcopy(row['hard_scene'])
    stage = env.scene_manager.stage
    table = env.scene_manager._tables[0]
    appearance = apply_table_appearance(stage, table.prim_path, scene['table'], output)
    native_lights = [str(prim.GetPath()) for prim in stage.Traverse()
                     if prim.HasAPI(UsdLux.LightAPI)]
    lighting = apply_icl053_lighting(stage, scene['lighting_generalization'], native_lights)
    original = scene['lighting'][0]
    for key in ('actual_intensity', 'actual_exposure_ev', 'actual_color_rgb', 'texture_sha256'):
        if lighting[key] != original[key]:
            raise ValueError(f'Hard lighting differs from its source record: {key}')
    for item in scene['distractors']:
        asset = item['asset']
        if asset['kind'] == 'usd':
            path = Path(asset['resolved_path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != asset['sha256']:
                raise ValueError(f'Hard distractor changed: {path}')
            for module in asset.get('runtime_shader_modules', {}).values():
                path = Path(module['path'].replace('/root/autodl-tmp/ouziyi/isaac51/', sys.prefix+'/'))
                if hashlib.sha256(path.read_bytes()).hexdigest() != module['sha256']:
                    raise ValueError(f'Hard shader changed: {path}')
                module['path'] = str(path)
        spawn_distractor(stage, item)
    (output/'hard_scene.json').write_text(json.dumps(scene, indent=2)+'\n')
    return {'source_replayed': True, 'table': appearance, 'lighting': lighting,
            'distractors': len(scene['distractors']), 'source': row['source_episode']}
