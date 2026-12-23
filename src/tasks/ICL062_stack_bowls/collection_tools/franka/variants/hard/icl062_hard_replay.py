"""Replay the final NAS scene, never resample hard appearances or props."""
import copy, hashlib, json, math, random
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())

def resolve_frozen_reference(layout, plan_row):
    """Bind the recorded Hard case to the installed reference bundle."""
    import os

    metadata = layout['icl062_layout']
    reference = metadata['hard_reference']
    if metadata.get('hard_variant'):
        raise ValueError('The registered Hard sample requires the exact source layout')
    root = Path(os.environ.get('ICL062_HARD_REFERENCE_ROOT', plan_row['reference_root'])).expanduser().resolve()
    episode = int(reference['episode_id'])
    manifest = read(root / 'manifest.json')
    entry = manifest['entries'][episode]
    reference['directory'] = str(root / 'episodes' / f'episode{episode:03}')
    for obj in layout['Rigid']['bowl']:
        asset = entry['assets'][obj['label']]
        obj['asset_override'] = str(root.parent / asset)


def verify(layout):
    meta=layout['icl062_layout']; h=meta['hard_reference']
    base=Path(h['directory']); manifest=read(base.parent.parent/'manifest.json')
    assert sha(base/'layout.json')==h['layout_sha256']
    assert sha(base/'hard_scene.json')==h['scene_sha256']
    original=read(base/'layout.json'); actual={o['label']:o for o in layout['Rigid']['bowl']}
    entry=manifest['entries'][h['episode_id']]
    refroot=base.parent.parent.parent
    variant=meta.get('hard_variant',0)
    if variant:
        expected=make_variant(read(h['frozen_exact_layout']),variant)
        assert expected['Rigid']==layout['Rigid'], 'Repair is outside frozen deterministic policy'
    else:
        for o in original['Rigid']['bowl']:
            a=actual[o['label']]
            for k in ('default_pos','default_ori','scale','visual','physics','category','category_idx'):
                assert a.get(k)==o.get(k),(o['label'],k,'NAS exact replay differs')
    for label,rel in entry['assets'].items():
        assert actual[label]['asset_override']==str(refroot/rel)
        assert sha(refroot/rel)==manifest['files'][rel]['sha256']
    return dict(passed=True,exact_reference=not bool(variant),repair_variant=variant,
                source=h['source'],layout_sha256=h['layout_sha256'],scene_sha256=h['scene_sha256'])

def make_variant(exact,ordinal):
    assert ordinal>=1
    result=copy.deepcopy(exact); meta=result['icl062_layout']; ep=meta['hard_reference']['episode_id']
    rng=random.Random(f'ICL062-hard-v1:{ep}:{ordinal}')
    radius=(.010,.015,.020,.025,.030)[((ordinal-1)//8)%5]
    from scipy.spatial.transform import Rotation
    # Only positions and yaw change. Keep models, colors, scale, support Z, props and cloth.
    for _ in range(1000):
        objects=copy.deepcopy(exact['Rigid']['bowl'])
        for o in objects:
            theta=rng.uniform(-math.pi,math.pi);r=radius*math.sqrt(rng.random())
            o['default_pos'][0]+=r*math.cos(theta);o['default_pos'][1]+=r*math.sin(theta)
            yaw=rng.uniform(-15,15)
            q=(Rotation.from_euler('z',yaw,degrees=True)*Rotation.from_quat([o['default_ori'][i] for i in (1,2,3,0)])).as_quat()
            o['default_ori']=[float(q[i]) for i in (3,0,1,2)];o['qpos']=o['default_ori'][:]
            o['xlim']=[o['default_pos'][0]]*2;o['ylim']=[o['default_pos'][1]]*2
        # Circular bowl footprints, conservative non-overlap. No changes to clutter.
        if all(math.dist(a['default_pos'][:2],b['default_pos'][:2])>.153
               for i,a in enumerate(objects) for b in objects[i+1:]):break
    else:raise ValueError('No bounded repair candidate')
    result['Rigid']['bowl']=objects
    meta.update(source_correspondence='nas_hard_bounded_xy_yaw_v1',hard_variant=ordinal,
                repair_policy=dict(radius_m=radius,yaw_max_deg=15,models_and_tablecloth_unchanged=True))
    return result

def apply(stage,table_path,layout,out):
    from pxr import Gf, Sdf, UsdLux, UsdGeom
    import numpy as np
    from shared_runtime.table_appearance import apply_table_appearance
    from shared_runtime.hard_scene_usd import spawn_distractor
    meta=layout['icl062_layout'];h=meta['hard_reference'];base=Path(h['directory'])
    root=base.parent.parent;scene=read(base/'hard_scene.json');provenance=verify(layout)
    texture=base/'table_texture.png'
    table=apply_table_appearance(stage,table_path,copy.deepcopy(scene['table']),out,
                                texture_path=texture if texture.exists() else None)
    records=copy.deepcopy(scene['distractors'])
    for i,item in enumerate(records):
        a=item['asset'];a['catalog_directory']=str(root/'distractors');a['resolved_path']=str(root/'distractors'/a['path'])
        for name,module in a.get('runtime_shader_modules',{}).items():module['path']=str(root/'shader_modules'/name)
        spawn_distractor(stage,item)
        prim=stage.GetPrimAtPath(item['prim_path']);ops=UsdGeom.Xformable(prim).GetOrderedXformOps()
        assert np.allclose(list(ops[0].Get()),item['position_xyz_m'],atol=1e-8)
        assert float(ops[1].Get())==float(np.float32(item['yaw_deg'])), 'USD float32 yaw readback differs'
        if 'actual_bounds_world_m' in scene['distractors'][i]:
            assert np.allclose(item['actual_bounds_world_m'],scene['distractors'][i]['actual_bounds_world_m'],atol=.0001), 'Distractor geometry readback differs from NAS'
    lights=[]
    source_lights=scene['lighting'];assert len(source_lights)==1
    src=source_lights[0];path=src['prim_path']
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdLux.DomeLight) and str(prim.GetPath())!=path:
            UsdLux.LightAPI(prim).CreateIntensityAttr(0.);prim.SetActive(False)
    dome=UsdLux.DomeLight.Define(stage,path);dome.GetPrim().SetActive(True)
    dome.CreateIntensityAttr(src['actual_intensity']);dome.CreateExposureAttr(src['actual_exposure_ev'])
    dome.CreateColorAttr(Gf.Vec3f(*src['actual_color_rgb']));dome.CreateEnableColorTemperatureAttr(False)
    hdr=root/'hdr/background.hdr';assert sha(hdr)==src['texture_sha256']
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(hdr)))
    assert np.allclose(list(dome.GetColorAttr().Get()),src['actual_color_rgb'])
    native=[p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI) and not p.IsA(UsdLux.DomeLight)]
    for expected in src.get('preserved_native_lights',[]):
        candidates=[p for p in native if p.GetTypeName()==expected['type']]
        assert candidates,'Reference native room light missing'
        for prim in candidates:
            light=UsdLux.LightAPI(prim)
            light.CreateIntensityAttr(expected['intensity']);light.CreateExposureAttr(expected['exposure_ev'])
            light.CreateColorAttr(Gf.Vec3f(*expected['color_rgb']))
            lights.append(dict(path=str(prim.GetPath()),intensity=float(light.GetIntensityAttr().Get()),
                               exposure=float(light.GetExposureAttr().Get()),color=list(light.GetColorAttr().Get())))
    report=dict(provenance,table=table,table_texture_sha256=sha(texture) if texture.exists() else None,
                distractors=records,lighting_source=src,preserved_native_lights=lights,
                clutter_physics='visual_only_no_collision',reference=meta['hard_reference'],
                bowl_assets={o['label']:dict(path=o['asset_override'],sha256=sha(o['asset_override'])) for o in layout['Rigid']['bowl']})
    (out/'hard_replay_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
