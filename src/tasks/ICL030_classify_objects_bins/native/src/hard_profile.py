"""Task-specific exclusions around native shared Hard v2; no added tabletop geometry."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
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

def verify_lighting(env, out, plan, moment):
    """Read the composed stage, including the native lights, around capture."""
    from pxr import UsdLux
    from shared_runtime import hard_lighting as shared
    import hashlib
    stage = env.scene_manager.stage
    light, = plan['lighting']
    path = shared.ICL053_DOME_PATH
    dome = UsdLux.DomeLight.Get(stage, path)
    assignment = shared.hard_lighting_assignment(plan['lighting_generalization']['episode_index'], BATCH_SEED)
    rgb = assignment['color_rgb'] or [1., 1., 1.]
    def attrs(api):
        return dict(intensity=api.GetIntensityAttr().Get(), exposure_ev=api.GetExposureAttr().Get(),
                    color_rgb=list(api.GetColorAttr().Get()), active=api.GetPrim().IsActive())
    actual = attrs(dome)
    actual.update(prim_path=str(dome.GetPath()), texture=dome.GetTextureFileAttr().Get().path,
                  temperature=dome.GetEnableColorTemperatureAttr().Get())
    active = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdLux.DomeLight)]
    if (actual != dict(prim_path=path, texture=str(shared.resolve_icl053_texture()), temperature=False,
                       intensity=1000., exposure_ev=0., color_rgb=rgb, active=True)
            or active != [path] or light['actual_color_rgb'] != rgb or plan['lighting_generalization'] != assignment):
        raise ValueError(f'Unexpected composed lighting {actual}, {active}')
    disabled = {}
    for item in light['disabled_native_lights']:
        p = stage.GetPrimAtPath(item['prim_path'])
        disabled[item['prim_path']] = dict(active=p.IsActive(), intensity=p.GetAttribute('inputs:intensity').Get())
        if disabled[item['prim_path']] != dict(active=False, intensity=0.):
            raise ValueError('Native dome still lit')
    kept = {}
    for item in light['preserved_native_lights']:
        p = stage.GetPrimAtPath(item['prim_path'])
        kept[item['prim_path']] = attrs(UsdLux.LightAPI(p))
        if kept[item['prim_path']] != dict(active=True, **{k:item[k] for k in ('intensity','exposure_ev','color_rgb')}):
            raise ValueError('Native non-Dome lighting changed')
    if not disabled or not kept:
        raise ValueError('Expected native room lighting')
    record = dict(dome=actual, disabled=disabled, preserved=kept,
                  implementation_sha256=hashlib.sha256(Path(shared.__file__).read_bytes()).hexdigest())
    (out/f'lighting_{moment}.json').write_text(json.dumps(record, indent=2)+'\n')
