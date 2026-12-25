import copy,hashlib,json,os,shutil
from importlib.util import find_spec
from contextlib import contextmanager
from pathlib import Path

from core.common.franka.collection_tools.assets import task_asset_path


def task_assets(layout):
    task_root = Path(__file__).resolve().parents[3]
    return {obj['label']: str(task_asset_path(task_root, obj['asset_override']))
            for section in ('Rigid', 'Geometry') for group in layout.get(section, {}).values()
            for obj in group if 'asset_override' in obj}


@contextmanager
def local_assets(layout):
    from env.scene_manager.scene_manager import SceneManager
    assets = task_assets(layout)
    original=SceneManager.create_scene_object
    def create(manager,env_id,asset,prim,cfg,pos,quat,scale):
        if cfg.get('label') in assets:
            asset=assets[cfg['label']];cfg['usd_path']=asset
        return original(manager,env_id,asset,prim,cfg,pos,quat,scale)
    SceneManager.create_scene_object=create
    try:yield
    finally:SceneManager.create_scene_object=original

def appearance_from_reference(env,layout,out):
    meta=layout['icl059_layout'];reference=Path(meta['exact_reference_file']).parent
    hard=reference/'hard_scene.json'
    if not hard.exists():return {'split':'clean','source_table_color':layout['Table'].get('color')}
    data=json.loads(hard.read_text());stage=env.scene_manager.stage
    from core.common.hard_scene_usd import spawn_distractor
    registered = meta.get('appearance_sha256')
    bundle = Path(__file__).resolve().parents[3] / 'assets/hard_000'
    if registered:
        for filename, digest in registered.items():
            if hashlib.sha256((reference / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Frozen Hard appearance input changed: {filename}')
        sdk = Path(find_spec('isaacsim').origin).parent
    else:
        resolution = json.loads((Path(__file__).resolve().parent.parent / 'control/hard_asset_resolution.json').read_text())
    for original in data['distractors']:
        item = copy.deepcopy(original)
        asset = item['asset']
        old = asset['resolved_path']
        if registered:
            asset['catalog_directory'] = str(bundle)
            new = str((bundle / asset['path']).resolve(strict=True))
            for module in asset.get('runtime_shader_modules', {}).values():
                module['path'] = str(sdk / 'kit/mdl' / module['path'].split('/kit/mdl/', 1)[1])
        else:
            new = resolution['files'].get(old, old)
            if new != old:
                asset['catalog_directory'] = str(Path(new).parents[len(Path(asset['path']).parts)-1])
        if hashlib.sha256(Path(new).read_bytes()).hexdigest() != asset['sha256']:
            raise ValueError(f"Frozen Hard model changed: {asset['id']}")
        asset['resolved_path'] = new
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
            texture = record['texture']
            if registered:
                from shared_runtime.asset_paths import asset_root

                header = asset_root(Path(os.environ['ROBODOJO_ROOT'])) / 'Background' / Path(texture).name
                if hashlib.sha256(header.read_bytes()).hexdigest() != record['texture_sha256']:
                    raise ValueError(f'Frozen Hard light texture changed: {header}')
                texture = str(header.resolve(strict=True))
            dome=UsdLux.DomeLight(prim);dome.CreateTextureFileAttr(texture)
        for old in record.get('disabled_native_lights',[]):
            p=stage.GetPrimAtPath(old['prim_path'])
            if p:p.SetActive(False)
        lights.append({'path':str(prim.GetPath()),'color':list(light.GetColorAttr().Get()),'intensity':light.GetIntensityAttr().Get()})
    (out/'hard_scene.json').write_text(json.dumps(data,indent=2)+'\n')
    return {'split':'hard','table':actual,'lights':lights,'distractors':len(data['distractors']),'source':str(hard)}
