"""Shared Hard scene adapter; T32 control and success criteria are unchanged."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
from core.common.clutter_selection import clutter_config_for_episode, episode_split
from core.common.hard_lighting import HARD_BATCH_SIZE, build_hard_lighting_schedule
from core.common.hard_scene import POLICY_VERSION
POOL = Path(__file__).resolve().parents[1] / 'assets/hard_clutter_pool.json'
CATALOG = Path(_public_path('${ROBODOJO_CLUTTER_CATALOG}'))
PLACEMENT = dict(table_bounds_xy=[-0.7, -0.6, 0.7, 0.5], tabletop_z=0.765, protected_regions=[[-0.45, -0.45, 0.45, 0.28]])

def batch_plan(batch_seed, seed, pool=POOL, *, episode_index=0, count=None):
    """CPU-only task adapter; shared APIs own splits, quotas and perturbations."""
    if type(episode_index) is not int:
        raise ValueError('Hard start slot must be an integer')
    count = HARD_BATCH_SIZE - episode_index if count is None else count
    if type(episode_index) is not int or type(count) is not int or count < 1 or (episode_index < 0) or (episode_index + count > HARD_BATCH_SIZE):
        raise ValueError('Hard requested slots must fit the shared batch range')
    if type(seed) is not int or seed < 0:
        raise ValueError('layout seed must be nonnegative')
    slots = list(range(episode_index, episode_index + count))
    pool = Path(pool)
    data = _public_loads(pool.read_text())
    if data.get('task_id') != 'ICL032_sort_blocks_size':
        raise ValueError('Clutter pool belongs to another task')
    represented = {episode_split(slot): slot for slot in slots}
    for slot in represented.values():
        clutter_config_for_episode(data, slot, catalog_path=CATALOG)
    from collection_pipeline.module_registry import module_path
    shared_hashes = {name: hashlib.sha256(module_path(name).read_bytes()).hexdigest() for name in ('hard_scene.py', 'hard_scene_usd.py', 'hard_lighting.py', 'clutter_selection.py', 'table_appearance.py', 'distractor_assets.py', 'camera_profile.py')}
    schedule = build_hard_lighting_schedule(batch_seed)
    plan = dict(interface_version='t32_shared_hard_collection_v1', hard_policy_version=POLICY_VERSION, shared_sources_sha256=shared_hashes, task='ICL032_sort_blocks_size', batch_seed=batch_seed, layout_seed=seed, requested_slots=slots, split_counts=dict(Counter((episode_split(slot) for slot in slots))), expected_lighting_counts=dict(Counter((schedule['assignments'][slot]['color_name'] for slot in slots))), lighting=schedule, task_layout_seed_policy='layout_seed + stable hard slot; retries preserve task layout', clutter_pool=data, placement=PLACEMENT, sources_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    return plan

def prepare_batch(output, batch_seed, seed, pool=POOL, *, episode_index=0, count=None):
    plan = batch_plan(batch_seed, seed, pool, episode_index=episode_index, count=count)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    p = output / 'hard_batch_plan.json'
    if p.exists():
        if _public_loads(p.read_text()) != plan:
            raise ValueError('Frozen Hard configuration or sources changed; use a new output directory')
    else:
        p.write_text(json.dumps(plan, indent=2) + '\n')
    p = output / 'clutter_pool.json'
    if p.exists() and _public_loads(p.read_text()) != plan['clutter_pool']:
        raise ValueError('Frozen clutter pool changed')
    if not p.exists():
        p.write_text(json.dumps(plan['clutter_pool'], indent=2) + '\n')
    return plan

def apply(env, output, seed, slot, batch_seed, pool=POOL):
    from core.common.hard_scene import apply_hard_scene
    return apply_hard_scene(env, output, seed, episode_index=slot, batch_seed=batch_seed, config=clutter_config_for_episode(pool, slot, catalog_path=CATALOG), **PLACEMENT)

def validate_episode(directory, slot, batch_seed, pool=POOL):
    from core.common.hard_lighting import hard_lighting_assignment
    directory = Path(directory)
    plan = _public_loads((directory / 'hard_scene.json').read_text())
    assignment = hard_lighting_assignment(slot, batch_seed)
    if plan.get('status') != 'applied':
        raise ValueError('Hard scene was not applied')
    if plan.get('policy_version') != POLICY_VERSION:
        raise ValueError('Wrong shared Hard policy version')
    actual = plan['lighting_generalization']
    if any((actual.get(k) != v for (k, v) in assignment.items())):
        raise ValueError('Wrong Hard lighting slot/quota assignment')
    config = clutter_config_for_episode(pool, slot, catalog_path=CATALOG)
    (low, high) = config.distractor_count
    if not low <= len(plan['distractors']) <= high:
        raise ValueError('Wrong shared Hard distractor count')
    if plan['config']['clutter_pool_sha256'] != config.clutter_pool_sha256:
        raise ValueError('Wrong clutter pool')
    if plan['config']['clutter_split'] != episode_split(slot):
        raise ValueError('Wrong Hard split')
    ids = [item['asset']['id'] for item in plan['distractors']]
    if len(ids) != len(set(ids)) or not set(ids).issubset(config.distractor_asset_ids):
        raise ValueError('Hard distractors are duplicated or outside the frozen split pool')
    if plan.get('catalog', {}).get('sha256') != _public_loads(Path(pool).read_text())['catalog_sha256']:
        raise ValueError('Wrong Hard asset catalog')
    snapshot = directory / plan['catalog']['snapshot_file']
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != plan['catalog']['sha256']:
        raise ValueError('Hard asset catalog snapshot changed')
    for key in ['overrides_file']:
        if not (directory / plan[key]).is_file():
            raise ValueError('Missing Hard override layer')
    if hashlib.sha256((directory / plan['overrides_file']).read_bytes()).hexdigest() != plan['overrides_sha256']:
        raise ValueError('Hard override layer changed')
    return dict(hard_episode_index=slot, dataset_split=episode_split(slot), lighting_color=assignment['color_name'], hard_scene_status='applied')

def validate_accepted_slots(accepted, plan, *, complete=False):
    """Require an ordered prefix of frozen slots; no duplicate/hole/quota drift."""
    slots = plan['requested_slots']
    if len(accepted) > len(slots) or (complete and len(accepted) != len(slots)):
        raise ValueError('Hard accepted slot count does not match frozen request')
    directories = []
    for (entry, slot) in zip(accepted, slots):
        if entry.get('hard_episode_index') != slot:
            raise ValueError('Wrong or duplicate Hard accepted slot')
        if entry.get('dataset_split') != episode_split(slot):
            raise ValueError('Wrong accepted split')
        expected = plan['lighting']['assignments'][slot]['color_name']
        if entry.get('lighting_color') != expected:
            raise ValueError('Wrong accepted lighting assignment')
        if entry.get('seed') != plan['layout_seed'] + slot:
            raise ValueError('Wrong accepted task layout seed')
        directories.append(str(Path(entry['directory']).resolve()))
    if len(set(directories)) != len(directories):
        raise ValueError('Duplicate accepted episode directory')
    counts = dict(Counter((entry['lighting_color'] for entry in accepted)))
    if complete and counts != plan['expected_lighting_counts']:
        raise ValueError('Hard lighting quotas incomplete')
    return dict(accepted_count=len(accepted), requested_count=len(slots), lighting_counts=counts, complete=len(accepted) == len(slots))

def validate_batch(output):
    """Read-only audit: frozen config, sorting/modalities, Hard manifests and slots."""
    from tasks.ICL032_sort_blocks_size.collection_tools.supervise_collection import validate_episode as validate_task
    output = Path(output).resolve()
    plan = _public_loads((output / 'hard_batch_plan.json').read_text())
    expected = batch_plan(plan['batch_seed'], plan['layout_seed'], output / 'clutter_pool.json', episode_index=plan['requested_slots'][0], count=len(plan['requested_slots']))
    if plan != expected:
        raise ValueError('Frozen Hard configuration or sources changed')
    report = _public_loads((output / 'batch_result.json').read_text())
    checked = []
    for entry in report['accepted']:
        actual = validate_task(Path(entry['directory']))
        actual.update(validate_episode(entry['directory'], entry['hard_episode_index'], plan['batch_seed'], output / 'clutter_pool.json'))
        for key in ('seed', 'hard_episode_index', 'dataset_split', 'lighting_color'):
            if entry.get(key) != actual[key]:
                raise ValueError('Accepted summary differs from saved episode')
        checked.append(actual)
    summary = validate_accepted_slots(checked, plan, complete=bool(report.get('success')))
    return dict(output=str(output), state=report.get('state'), **summary)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--batch-seed', '--hard-batch-seed', dest='batch_seed', type=int, default=0)
    p.add_argument('--seed', type=int, default=32000)
    p.add_argument('--hard-episode-index', type=int, default=0)
    p.add_argument('--count', type=int, default=None)
    p.add_argument('--clutter-pool', type=Path, default=POOL)
    p.add_argument('--validate-batch', action='store_true', help='Read-only audit of an existing batch and accepted episodes')
    a = p.parse_args()
    if a.validate_batch:
        print(json.dumps(validate_batch(a.output_dir)))
        return
    plan = prepare_batch(a.output_dir, a.batch_seed, a.seed, a.clutter_pool, episode_index=a.hard_episode_index, count=a.count)
    print(json.dumps(dict(output=str(a.output_dir), lighting=plan['expected_lighting_counts'], split_counts=plan['split_counts'], requested_slots=plan['requested_slots'])))
if __name__ == '__main__':
    main()
