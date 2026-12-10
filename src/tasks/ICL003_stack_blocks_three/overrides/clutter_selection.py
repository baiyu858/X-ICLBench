"""Frozen per-task clutter pools for 50 training and 25 evaluation episodes."""
from collection_pipeline.resource_paths import canonical_config as _canonical_config
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import os
import json
from pathlib import Path
import numpy as np
from core.common.distractor_assets import asset_allowed_in_split, file_sha256, load_distractor_catalog
CURATED_CATALOG = Path(os.environ.get('ROBODOJO_CLUTTER_CATALOG', str(Path(os.environ['XICLBENCH_SHARED_ASSETS']) / 'distractors/materials_verified_20261116T112425Z/curated_catalog.json')))
TASK_POOLS = CURATED_CATALOG.parent / 'task_pools'

def _digest(value):
    return hashlib.sha256(json.dumps(_canonical_config(value), sort_keys=True).encode()).hexdigest()

def episode_split(episode_index):
    if type(episode_index) is not int or not 0 <= episode_index < 75:
        raise ValueError('episode_index must be in 0..74: train 0..49, eval 50..74')
    return 'train' if episode_index < 50 else 'eval'

def build_task_clutter_pool(task_id, *, train_ids=None, eval_ids=None, exclude_ids=(), pool_size=15, seed=0, catalog_path=CURATED_CATALOG):
    """Accept AI-selected IDs or generate a deterministic proposal, frozen per task.

    Shared training assets are allowed in both pools; eval-only assets never in training.
    Review task object identities, motion paths and available table area before use.
    exclude_ids excludes task targets and visually confusable variants from both pools.
    """
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError('task_id must be nonempty')
    if type(pool_size) is not int or pool_size < 11:
        raise ValueError('pool_size must be >= 11 for 9..11 items per episode')
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    catalog = load_distractor_catalog(catalog_path)
    known = {a['id'] for a in catalog['assets']}
    if set(exclude_ids) - known:
        raise ValueError(f'Unknown exclusions: {sorted(set(exclude_ids) - known)}')
    pools = {}
    for (split, selected) in [('train', train_ids), ('eval', eval_ids)]:
        eligible = sorted((a['id'] for a in catalog['assets'] if asset_allowed_in_split(a, split) and a['id'] not in exclude_ids))
        if selected is None:
            stream = int(_digest([task_id, split, seed])[:32], 16)
            if len(eligible) < pool_size:
                raise ValueError(f'{split}: fewer than {pool_size} eligible assets')
            selected = np.random.default_rng(stream).choice(eligible, pool_size, replace=False).tolist()
        if isinstance(selected, str) or len(selected) != pool_size or len(set(selected)) != pool_size:
            raise ValueError(f'{split}: select {pool_size} unique asset IDs')
        if set(selected) - set(eligible):
            raise ValueError(f'{split}: wrong split, unknown or excluded IDs: {sorted(set(selected) - set(eligible))}')
        pools[split] = sorted(selected)
    pool = dict(schema_version=1, policy='task15_episode9to11_train50_eval25_shared_v2', task_id=task_id, seed=seed, pool_size=pool_size, catalog_sha256=catalog['sha256'], pools=pools, excluded_asset_ids=sorted(exclude_ids), episode_ranges=dict(train=[0, 49], eval=[50, 74]))
    pool['pool_sha256'] = _digest(pool)
    return pool

def clutter_config_for_episode(pool, episode_index, *, catalog_path=CURATED_CATALOG, **overrides):
    """Feed the result directly into shared hard_scene's config argument."""
    from core.common.hard_scene import HardSceneConfig
    if isinstance(pool, (str, Path)):
        pool = _public_loads(Path(pool).read_text())
    if pool.get('schema_version') != 1 or pool.get('policy') != 'task15_episode9to11_train50_eval25_shared_v2':
        raise ValueError('Unsupported task pool')
    if pool.get('pool_sha256') != _digest({k: v for (k, v) in pool.items() if k != 'pool_sha256'}):
        raise ValueError('Task pool changed; rebuild and review the pool')
    if file_sha256(catalog_path) != pool['catalog_sha256']:
        raise ValueError('Catalog changed; rebuild and review the task pool')
    split = episode_split(episode_index)
    checked = build_task_clutter_pool(pool['task_id'], train_ids=pool['pools']['train'], eval_ids=pool['pools']['eval'], exclude_ids=pool['excluded_asset_ids'], pool_size=pool['pool_size'], seed=pool['seed'], catalog_path=catalog_path)
    if checked != pool:
        raise ValueError('Invalid task pool metadata')
    reserved = {'catalog_path', 'distractor_asset_ids', 'clutter_split', 'clutter_pool_sha256', 'distractor_count'}
    if reserved.intersection(overrides):
        raise ValueError('Do not override the frozen clutter policy')
    return HardSceneConfig(catalog_path=str(catalog_path), distractor_asset_ids=tuple(pool['pools'][split]), distractor_count=(9, 11), clutter_split=split, clutter_pool_sha256=pool['pool_sha256'], **overrides)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Freeze a task train/eval clutter pool')
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--train-ids', nargs='+')
    parser.add_argument('--eval-ids', nargs='+')
    parser.add_argument('--exclude-ids', nargs='*', default=[])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--catalog', type=Path, default=CURATED_CATALOG)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pool = build_task_clutter_pool(args.task_id, train_ids=args.train_ids, eval_ids=args.eval_ids, exclude_ids=args.exclude_ids, seed=args.seed, catalog_path=args.catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(pool, stream, indent=2)
        stream.write('\n')
    print(args.output)
if __name__ == '__main__':
    main()
