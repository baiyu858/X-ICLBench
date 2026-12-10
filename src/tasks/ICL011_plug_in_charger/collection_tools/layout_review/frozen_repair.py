"""Fail-closed opt-in runtime for an individually reviewed missing T11 layout."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy, json, os
from pathlib import Path
from core.common.distractor_assets import file_sha256

def context():
    directory = Path(os.environ['T11_REPAIRED_LAYOUT']).resolve(strict=True)
    quality = _public_loads((directory / 'quality.json').read_text())
    scene = _public_loads((directory / 'hard_scene.json').read_text())
    from tasks.ICL011_plug_in_charger.collection_tools.expert.appearance import task_appearance_identity
    identity = task_appearance_identity()
    if quality.get('task_appearance_identity') != identity or any((scene.get('task_appearance', {}).get(k) != v for (k, v) in identity.items())):
        raise ValueError('T11 repaired task appearance differs from the reviewed hard colors')
    density_file = directory.parents[1] / 'layout_density_policy.json'
    if density_file.exists() and quality.get('density_policy') != _public_loads(density_file.read_text()):
        raise ValueError('T11 repaired density policy differs from its rendered review')
    if quality.get('passed') is not True or quality.get('visual_review_approved') is not True:
        raise ValueError('T11 repaired layout needs rendered geometry, density and visual review approval')
    if file_sha256(directory / 'source_layout.json') != quality['source_layout_sha256']:
        raise ValueError('T11 repaired task poses changed after review')
    if file_sha256(directory / 'hard_scene.json') != quality.get('scene_plan_sha256'):
        raise ValueError('T11 repaired clutter layout changed after review')
    catalog_path = Path(scene['catalog']['path'])
    catalog = _public_loads(catalog_path.read_text())
    release = _public_loads((catalog_path.parent / 'release.json').read_text())
    if not catalog.get('production_approved') or release.get('catalog_sha256') != file_sha256(catalog_path):
        raise ValueError('T11 requires the current published asset catalog')
    current = {a['id']: a for a in catalog['assets']}
    if {i['asset']['id'] for i in scene['distractors']} & set(catalog.get('quarantined_ids', [])):
        raise ValueError('T11 repaired layout contains a quarantined source asset')
    for item in scene['distractors']:
        a = item['asset']
        latest = current[a['id']]
        if a.get('variant_id'):
            variant = next((v for v in latest['variants'] if v['id'] == a['variant_id']))
            latest = {**latest, **variant}
        if latest['sha256'] != a['sha256'] or latest['size_m'] != a['size_m'] or latest.get('dependencies', {}) != a.get('dependencies', {}):
            raise ValueError('Reviewed used asset changed; repeat layout review: ' + a['id'])
        from core.common.hard_quality import require_asset_quality
        require_asset_quality(latest['quality_certificate'], current_sha256=latest['sha256'])
        if (catalog_path.parent / latest['path']).resolve() != Path(a['resolved_path']).resolve() or file_sha256(a['resolved_path']) != a['sha256']:
            raise ValueError('Repaired asset changed: ' + a['id'])
        for (dependency, digest) in latest.get('dependencies', {}).items():
            if file_sha256(catalog_path.parent / dependency) != digest:
                raise ValueError('Reviewed material dependency changed: ' + a['id'])
    from tasks.ICL011_plug_in_charger.collection_tools.layout_review.workspace_guard import validate_reserved_layout
    validate_reserved_layout(scene, directory / 'source_layout.json')
    return (directory, quality, scene)

def config(episode_index):
    from core.common.hard_scene import HardSceneConfig
    (directory, quality, scene) = context()
    if episode_index != quality['source_slot']:
        raise ValueError('Use original source slot, not NAS publication ordinal')
    return HardSceneConfig(**scene['config'])

def sample(seed, *, layout, episode_index, **kwargs):
    import hashlib
    (directory, quality, scene) = context()
    expected = _public_loads((directory / 'source_layout.json').read_text())
    if layout['Rigid'] != expected['Rigid']:
        raise ValueError('T11 repair task poses differ from reviewed layout')
    if episode_index != quality['source_slot'] or seed != scene['seed']:
        raise ValueError('T11 repair seed/source slot differ from frozen reviewed layout')
    if kwargs.get('batch_seed') != scene['lighting_generalization']['batch_seed']:
        raise ValueError('T11 repair lighting batch differs from reviewed layout')
    result = copy.deepcopy(scene)
    result['status'] = 'planned'
    result.pop('overrides_file', None)
    result.pop('overrides_sha256', None)
    result['frozen_repair_quality'] = str(directory / 'quality.json')
    result['plan_sha256_scope'] = 'sampled_runtime_frozen_repair_excluding_plan_sha256'
    result.pop('plan_sha256', None)
    result['plan_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result

def main():
    import sys
    directory = Path(sys.argv[1]).resolve(strict=True)
    os.environ['T11_REPAIRED_LAYOUT'] = str(directory)
    (directory, quality, scene) = context()
    sys.argv = [str(Path(__file__).parents[1] / 'run_expert.py'), '--hard', '--initial-layout', str(directory / 'source_layout.json'), '--hard-episode-index', str(quality['source_slot']), '--hard-batch-seed', '20261116', '--seed', str(scene['seed']), *sys.argv[2:]]
    from tasks.ICL011_plug_in_charger.collection_tools.expert.collector import main as collect
    raise SystemExit(collect())
if __name__ == '__main__':
    main()
