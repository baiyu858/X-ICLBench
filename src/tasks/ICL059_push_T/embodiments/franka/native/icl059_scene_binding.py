import copy,hashlib,json,shutil
from contextlib import contextmanager
from pathlib import Path

@contextmanager
def local_assets(layout):
    from env.scene_manager.scene_manager import SceneManager
    root=Path(__file__).resolve().parent.parent/'task_assets'
    assets={o['label']:root/Path(o['asset_override']).relative_to('assets')
        for kind in ('Rigid','Geometry') for group in layout.get(kind,{}).values() for o in group if 'asset_override' in o}
    original=SceneManager.create_scene_object
    def create(manager,env_id,asset,prim,cfg,pos,quat,scale):
        if cfg.get('label') in assets:
            asset=str(assets[cfg['label']].resolve(strict=True));cfg['usd_path']=asset
        return original(manager,env_id,asset,prim,cfg,pos,quat,scale)
    SceneManager.create_scene_object=create
    try:yield
    finally:SceneManager.create_scene_object=original

def appearance_from_reference(env,layout,out):
    meta=layout['icl059_layout'];reference=Path(meta['exact_reference_file']).parent
    hard=reference/'hard_scene.json'
    if not hard.exists():return {'split':'clean','source_table_color':layout['Table'].get('color')}
    data=json.loads(hard.read_text());stage=env.scene_manager.stage
    from shared_runtime.hard_scene_usd import spawn_distractor
    resolution=json.loads((Path(__file__).resolve().parent.parent/'control/hard_asset_resolution.json').read_text())
    for original in data['distractors']:
        item=copy.deepcopy(original);asset=item['asset'];old=asset['resolved_path'];new=resolution['files'].get(old,old)
        assert hashlib.sha256(Path(new).read_bytes()).hexdigest()==asset['sha256']
        if new!=old:
            asset['resolved_path']=new
            asset['catalog_directory']=str(Path(new).parents[len(Path(asset['path']).parts)-1])
        spawn_distractor(stage,item)
    from shared_runtime.table_appearance import apply_table_appearance
    appearance=copy.deepcopy(data['table'])
    actual=apply_table_appearance(stage,env.scene_manager._tables[0].prim_path,appearance,out)
    if (reference/'table_texture.png').exists():
        expected=hashlib.sha256((reference/'table_texture.png').read_bytes()).hexdigest()
        assert hashlib.sha256((out/'table_texture.png').read_bytes()).hexdigest()==expected,'Reference table texture differs'
    from pxr import UsdLux,Gf
    lights=[]
    for record in data.get('lighting',[]):
        prim=stage.GetPrimAtPath(record['prim_path'])
        if not prim:
            # Rebuild the source environment light, then apply its exact inputs.
            prim=UsdLux.DomeLight.Define(stage,record['prim_path']).GetPrim()
        light=UsdLux.LightAPI(prim);color=record.get('actual_color_rgb',record.get('color_rgb',[1.,1.,1.]))
        intensity=record.get('actual_intensity',record.get('intensity',1000.))
        light.CreateColorAttr(Gf.Vec3f(*color));light.CreateIntensityAttr(float(intensity))
        light.CreateExposureAttr(float(record.get('actual_exposure_ev',0.)))
        if record.get('texture'):
            dome=UsdLux.DomeLight(prim);dome.CreateTextureFileAttr(record['texture'])
        for old in record.get('disabled_native_lights',[]):
            p=stage.GetPrimAtPath(old['prim_path'])
            if p:p.SetActive(False)
        lights.append({'path':str(prim.GetPath()),'color':list(light.GetColorAttr().Get()),'intensity':light.GetIntensityAttr().Get()})
    (out/'hard_scene.json').write_text(json.dumps(data,indent=2)+'\n')
    return {'split':'hard','table':actual,'lights':lights,'distractors':len(data['distractors']),'source':str(hard)}
