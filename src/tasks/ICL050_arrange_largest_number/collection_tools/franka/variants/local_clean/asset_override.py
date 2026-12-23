from contextlib import contextmanager
from pathlib import Path


def resolve_digit_materials(assets, work):
    """Give Kit resolved MDL paths before cloning the digit USDs."""
    from pxr import Sdf, UsdUtils

    work.mkdir()
    resolved = dict(assets)
    for label, filename in assets.items():
        if not label.startswith('digit_'):
            continue
        source = Path(filename).resolve(strict=True)
        layer = Sdf.Layer.FindOrOpen(str(source))
        runtime = Sdf.Layer.CreateAnonymous('digit.usd')
        runtime.TransferContent(layer)

        def resolve_shader(path):
            if path.endswith('.mdl') and not Path(path).is_absolute():
                return str((source.parent / path).resolve(strict=True))
            return path

        UsdUtils.ModifyAssetPaths(runtime, resolve_shader)
        target = work / (label + '.usd')
        if not runtime.Export(str(target), args={'format': 'usdc'}):
            raise RuntimeError(f'Could not stage digit material for {label}')
        resolved[label] = str(target)
    return resolved


@contextmanager
def local_assets(assets):
    from env.scene_manager.scene_manager import SceneManager
    original=SceneManager.create_scene_object
    def create(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale):
        label=inst_cfg.get('label')
        if label in assets:asset_to_spawn=str(Path(assets[label]).resolve(strict=True));inst_cfg['usd_path']=asset_to_spawn
        return original(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale)
    SceneManager.create_scene_object=create
    try:yield
    finally:SceneManager.create_scene_object=original

def verify_digit_materials(stage):
    """Read the composed material binding after the scene restores the frozen layout."""
    from pxr import Sdf, Usd

    root = stage.GetPrimAtPath('/World/envs/env_0/rigid/number')
    if not root:
        raise RuntimeError('ICL050 digit material audit could not find the number group')
    bindings = []
    for prim in Usd.PrimRange(root):
        attribute = prim.GetAttribute('info:mdl:sourceAsset')
        if not attribute or not attribute.Get():
            continue
        value = attribute.Get()
        path = Path(value.resolvedPath or value.path).resolve(strict=True)
        if not Path(value.path).is_absolute():
            attribute.Set(Sdf.AssetPath(str(path)))
        bindings.append({'shader': str(prim.GetPath()), 'material': str(path)})
    if len(bindings) < 4:
        raise RuntimeError('ICL050 digit material audit could not resolve every model')
    return bindings
