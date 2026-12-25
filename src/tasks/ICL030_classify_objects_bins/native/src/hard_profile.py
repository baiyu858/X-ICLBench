"""Task-specific exclusions around native shared Hard; no added tabletop geometry."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
BATCH_SEED=30301104
def config(index):
    from shared_runtime.clutter_selection import clutter_config_for_episode
    return clutter_config_for_episode(ROOT/'configs/hard_clutter_pool.json',index,catalog_path=ROOT/'runtime/shared_runtime/assets/distractors/icl030_catalog.json',max_placement_attempts=3000)
def apply(env,out,seed,index):
    from shared_runtime.hard_scene import apply_hard_scene
    from shared_runtime.hard_scene_usd import world_bounds
    # Detect any table pose/geometry change around material application.
    table=env.scene_manager._tables[0].prim_path
    before=world_bounds(env.scene_manager.stage,table)
    from hard_clutter import placement_for_manifest, balanced_sampler
    manifest=json.loads((out/'layout_manifest.json').read_text())
    placement,edges=placement_for_manifest(manifest)
    plan=apply_hard_scene(env,out,seed,episode_index=index,batch_seed=BATCH_SEED,
        config=config(index),scene_sampler=balanced_sampler(edges),**placement)
    (out/'clutter_distribution_check.json').write_text(json.dumps(plan['placement']['distribution'],indent=2)+'\n')
    after=world_bounds(env.scene_manager.stage,table)
    import numpy as np
    if not all(np.allclose(a,b,atol=1e-7) for a,b in zip(before,after)):
        raise RuntimeError('Hard material application changed native table bounds')
    if abs(after[1][2]-.765)>.002:raise RuntimeError('Native tabletop height differs from0.765m')
    (out/'table_height_check.json').write_text(json.dumps({'top_z_m':float(after[1][2]),'bounds_before':[x.tolist() for x in before],'bounds_after':[x.tolist() for x in after],'added_tablecloth_geometry':False},indent=2)+'\n')
    return plan
