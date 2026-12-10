"""Explicit new T13 batch policy pinned to the published unified release."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib, json, os
from pathlib import Path
from dataclasses import asdict
ROOT = Path(__file__).resolve().parents[4]
LIB = _PublicPath(_public_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime/assets/distractors/unified'))
PIN = '72d0ca7523fb403c8d31fa99ffe7abb2694a1f786d4b05cf797bf207d2113ad7'

def enabled():
    return os.environ.get('T13_UNIFIED_CATALOG_SHA256') == PIN

def catalog():
    from core.common.distractor_assets import load_distractor_catalog, asset_allowed_in_split
    p = LIB / 'catalog.json'
    r = _public_loads((LIB / 'release.json').read_text())
    if r.get('status') != 'published' or r.get('catalog_sha256') != PIN or hashlib.sha256(p.read_bytes()).hexdigest() != PIN:
        raise ValueError('Published unified catalog version changed; explicit new batch required')
    return load_distractor_catalog(p)

def config(slot):
    from core.common.hard_scene import HardSceneConfig
    from core.common.distractor_assets import asset_allowed_in_split
    if not 0 <= slot < 75:
        raise ValueError('Hard slot out of range')
    c = catalog()
    split = 'train' if slot < 50 else 'eval'
    ids = tuple((a['id'] for a in c['assets'] if asset_allowed_in_split(a, split) and a['id'] not in ('key', 'padlock')))
    return HardSceneConfig(catalog_path=c['path'], distractor_asset_ids=ids, clutter_split=split, clutter_pool_sha256=PIN, distractor_count=(9, 11), distractor_scale=(1.0, 1.0), max_placement_attempts=2000)

def plan(seed):
    from core.common.hard_lighting import build_hard_lighting_schedule
    from core.common.task_hard import PLACEMENT_POLICY, IMAGE_MARGIN, digest
    from core.common.hard_scene import POLICY_VERSION
    p = build_hard_lighting_schedule(seed)
    p.update(task='ICL013_insert_key_turn', scene_policy=POLICY_VERSION, placement_policy=PLACEMENT_POLICY, image_margin=IMAGE_MARGIN, clutter_release=catalog()['release_id'], catalog_sha256=PIN, asset_partitions=[dict(slots=[0, 49], config=asdict(config(0))), dict(slots=[50, 74], config=asdict(config(50)))], scene_quality_policy='real_head_masks_support_clearance_v1', legacy_batches_unchanged=True)
    p['plan_sha256'] = digest(p)
    return _public_loads(json.dumps(p))
