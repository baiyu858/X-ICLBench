"""Import the exact requested X5 object layouts without sampling or adaptation."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--common-snapshot', type=Path, required=True)
    parser.add_argument('--asset-package', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    common = json.loads(args.common_snapshot.read_text())['common']
    rows = []
    args.out.mkdir(parents=True)
    asset_hashes = {}
    for source in sorted((args.source_root / 'clean').glob('episode_*')):
        original = source / 'source_layout.json'
        if not original.is_file():
            continue
        raw = json.loads(original.read_text())
        metadata_path = source / 'scene_metadata.json'
        metadata = json.loads(metadata_path.read_text())
        mug = next(obj for obj in raw['Rigid']['mug'] if obj['label'] == metadata['target_mug'])
        rack = raw['Geometry']['cup_holder'][0]
        distances = {side: math.hypot(mug['default_pos'][0] - base['base_pos'][0],
                                     mug['default_pos'][1] - base['base_pos'][1])
                     for side, base in common['robot']['arms'].items()}
        side = min(distances, key=distances.get)
        scene = yaml.safe_load((HERE.parent / f'icl002_hanging_mug_franka_{side}_fast30_close_smooth' / 'scene_icl002.yml').read_text())
        for key in ('robots', 'cameras', 'table', 'camera_stand', 'initial_pose_override',
                    'layout_surface_z_m', 'shared_clutter', 'distractors'):
            scene.pop(key, None)
        source_top = raw['Table']['default_pos'][2] + raw['Table']['scale'][2] / 2
        common_top = common['table']['center_m'][2] + common['table']['size_m'][2] / 2
        if not math.isclose(source_top, common_top, abs_tol=1e-9):
            raise ValueError('Source and common table heights differ; do not silently shift the layout')
        verification = {}
        for name, obj, category in [('mug0', mug, 'mug'), ('cup_holder', rack, 'cup_holder')]:
            model_id = int(obj['category_idx'])
            asset = args.asset_package / 'assets/t02_usd_bundle/assets' / category / f'{model_id:05d}' / 'object.usdz'
            if asset not in asset_hashes:
                asset_hashes[asset] = digest(asset)
            source_hash = asset_hashes[asset]
            assert source_hash == metadata['asset_verification'][name]['sha256'], (source, name, 'asset differs from X5')
            if obj['scale'] != [1.0, 1.0, 1.0]:
                raise ValueError('Non-unit source scale requires scaled grasp geometry support')
            spec = copy.deepcopy(scene['objects'][name])
            spec.update(usd=str(asset), category_idx=model_id, pos=copy.deepcopy(obj['default_pos']),
                        quat=copy.deepcopy(obj['default_ori']), scale=copy.deepcopy(obj['scale']),
                        physics=copy.deepcopy(obj['physics']), expected_source_sha256=source_hash)
            scene['objects'][name] = spec
            verification[name] = {'category_idx': model_id, 'source_asset_sha256': source_hash,
                                  'pos': obj['default_pos'], 'quat': obj['default_ori'], 'scale': obj['scale']}
        index = int(source.name.split('_')[-1])
        seed = int(metadata['scene_interface']['seed'])
        scene['source_layout'] = str(original)
        scene['x5_pairing'] = {'source_episode': source.name, 'source_layout': str(original),
                               'source_layout_sha256': digest(original),
                               'source_metadata_sha256': digest(metadata_path),
                               'original_objects': verification, 'layout_adapted': False,
                               'adaptation_history': [], 'pose_source': 'source_layout.default_pos/default_ori'}
        scene['collection_plan'] = {'version': 'icl002_franka_x5_pairs_v1', 'split': 'clean',
                                    'episode_id': index, 'side': side, 'seed': seed,
                                    'table_style': 'clean', 'light': 'white',
                                    'common_sha256': common['_sha256'],
                                    'arm_selection': {'method': 'nearest_base_xy', 'selected': side,
                                                      'distances_m': distances}}
        output = args.out / 'clean' / source.name
        output.mkdir(parents=True)
        (output / 'source_layout.json').write_bytes(original.read_bytes())
        (output / 'source_scene_metadata.json').write_bytes(metadata_path.read_bytes())
        scene_path = output / 'scene_icl002.yml'
        scene_path.write_text(yaml.safe_dump(scene, sort_keys=False))
        layout = {'task': 'ICL002_hanging_mug', 'split': 'clean', 'episode_id': index,
                  'side': side, 'seed': seed, 'source_episode': source.name,
                  'common_sha256': common['_sha256'], 'scene_sha256': digest(scene_path),
                  'objects': verification, 'x5_pairing': scene['x5_pairing'],
                  'arm_selection': scene['collection_plan']['arm_selection'], 'layout_adapted': False}
        (output / 'layout.json').write_text(json.dumps(layout, indent=2) + '\n')
        rows.append({'source_episode': source.name, 'split': 'clean', 'episode_id': index,
                     'side': side, 'mug_model_id': mug['category_idx'],
                     'mug_xyz_m': json.dumps(mug['default_pos']), 'mug_quat_wxyz': json.dumps(mug['default_ori']),
                     'rack_xyz_m': json.dumps(rack['default_pos']), 'rack_quat_wxyz': json.dumps(rack['default_ori']),
                     'left_distance_m': distances['left'], 'right_distance_m': distances['right'],
                     'scene_sha256': digest(scene_path), 'layout_adapted': False, 'physics': 'pending'})
    with (args.out / 'pairing.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'plan.json').write_text(json.dumps({'version': 'icl002_franka_x5_pairs_v1',
        'source_root': str(args.source_root), 'count': len(rows), 'common_sha256': common['_sha256'],
        'batch_authorized': False, 'policy': 'exact source layout first; adapt only after documented execution failure',
        'rows': rows}, indent=2) + '\n')
    print(json.dumps({'count': len(rows), 'out': str(args.out), 'layout_adapted': False}))


if __name__ == '__main__':
    main()
