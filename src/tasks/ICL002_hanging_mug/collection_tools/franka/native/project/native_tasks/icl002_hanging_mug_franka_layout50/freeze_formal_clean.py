"""Freeze 75 source-paired clean slots against the live central Franka bundle."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--source-plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--package-root', type=Path, required=True)
    p.add_argument('--franka-config', type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.package_root))
    from franka_config import load_task_bundle, save_task_bundle
    bundle = load_task_bundle(a.franka_config)
    common = bundle['common']
    profile = bundle['collection_profile']
    count = int(profile['collection']['episodes_per_split']['clean'])
    assert count == 75 and profile['collection']['lighting_counts']['clean']['white'] == count
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    save_task_bundle(a.out, bundle)
    rows = []
    for index in range(count):
        source = a.source_plan/'clean'/f'episode_{index:03d}'
        scene = yaml.safe_load((source/'scene_icl002.yml').read_text())
        assert not scene.get('shared_clutter') and not scene.get('distractors')
        assert not scene['x5_pairing']['layout_adapted']
        assert not any(k in scene for k in ('robots', 'cameras', 'table', 'initial_pose_override'))
        for name, original in scene['x5_pairing']['original_objects'].items():
            for key in ('category_idx', 'pos', 'quat', 'scale'):
                assert scene['objects'][name][key] == original[key], (index, name, key)
        distances = {s: math.dist(scene['objects']['mug0']['pos'][:2], b['base_pos'][:2])
                     for s, b in common['robot']['arms'].items()}
        side = min(distances, key=distances.get)
        arm = dict(method='nearest_base_xy', selected=side, distances_m=distances)
        scene['collection_plan'].update(version='icl002_formal_clean75_v1', side=side,
            table_style='clean', light='white', common_sha256=common['_sha256'],
            collection_profile_sha256=bundle['collection_profile_sha256'], arm_selection=arm)
        output = a.out/'clean'/source.name
        output.mkdir(parents=True)
        for filename, key in [('source_layout.json','source_layout_sha256'),
                              ('source_scene_metadata.json','source_metadata_sha256')]:
            assert digest(source/filename) == scene['x5_pairing'][key]
            shutil.copy2(source/filename, output/filename)
        scene_path = output/'scene_icl002.yml'
        scene_path.write_text(yaml.safe_dump(scene, sort_keys=False))
        layout = json.loads((source/'layout.json').read_text())
        layout.update(version='icl002_formal_clean75_v1', common_sha256=common['_sha256'],
            collection_profile_sha256=bundle['collection_profile_sha256'], side=side,
            arm_selection=arm, scene_sha256=digest(scene_path))
        (output/'layout.json').write_text(json.dumps(layout, indent=2))
        rows.append(dict(split='clean', episode_id=index, source_episode=source.name,
            side=side, seed=scene['collection_plan']['seed'], mug_model_id=scene['objects']['mug0']['category_idx'],
            table_style='clean', light='white', scene=str(scene_path),
            scene_sha256=digest(scene_path), layout_adapted=False))
    plan = dict(version='icl002_formal_clean75_v1', count=count, clean=count, hard=0,
        batch_authorized=True, authorization='User: start formal collection, clean first; hard deferred',
        common_source=common['_source'], common_sha256=common['_sha256'],
        collection_profile_sha256=bundle['collection_profile_sha256'],
        source_plan=str(a.source_plan), source_selection='X5 episode_000 through episode_074, original IDs retained',
        adaptation_policy='exact first; at most two small documented layout revisions only following physical failure',
        rows=rows)
    (a.out/'plan.json').write_text(json.dumps(plan, indent=2))
    with (a.out/'pairing.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(dict(count=count, clean=count, hard=0, common_source=common['_source'],
        common_sha256=common['_sha256'], sides={s:sum(r['side']==s for r in rows) for s in ('left','right')})))


if __name__ == '__main__':
    main()
