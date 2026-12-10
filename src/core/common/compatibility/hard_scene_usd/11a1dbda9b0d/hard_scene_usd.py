"""USD application details for the task-independent Hard scene contract."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import numpy as np

def world_bounds(stage, path):
    from pxr import Usd, UsdGeom
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError(f'Missing USD prim: {path}')
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeWorldBound(prim).ComputeAlignedRange()
    (low, high) = (np.asarray(box.GetMin()), np.asarray(box.GetMax()))
    if not np.isfinite([low, high]).all() or np.any(high <= low):
        raise ValueError(f'Invalid rendered bounds: {path}')
    return (low, high)

def verify_table_region(stage, path, bounds_xy, tabletop_z):
    (low, high) = world_bounds(stage, path)
    bounds = np.asarray(bounds_xy, dtype=float)
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[:2] >= bounds[2:]) or np.any(bounds[:2] < low[:2] - 0.001) or np.any(bounds[2:] > high[:2] + 0.001) or (abs(float(tabletop_z) - high[2]) > 0.02):
        raise ValueError('Placement region must be inside the native table at its real surface height')

def _validate_visual_usd(asset):
    """Admit normalized visual assets only; verify composed files and real bounds."""
    from pxr import Usd, UsdGeom, UsdLux
    from core.common.distractor_assets import file_sha256
    source = Usd.Stage.Open(asset['resolved_path'])
    if source is None or not source.GetDefaultPrim():
        raise ValueError('USD distractor needs a default prim')
    if UsdGeom.GetStageUpAxis(source) != 'Z' or not np.isclose(UsdGeom.GetStageMetersPerUnit(source), 1.0):
        raise ValueError('USD distractor must be normalized to Z up and metre units')
    root = Path(asset['resolved_path']).resolve()
    catalog_root = Path(asset['catalog_directory'])
    hashes = {root: asset['sha256'], **{(catalog_root / relative).resolve(): digest for (relative, digest) in asset.get('dependencies', {}).items()}}
    verified_files = {}

    def registered_dependency(path):
        from pxr import Ar
        text = str(path)
        outer = Ar.SplitPackageRelativePathOuter(text)[0] if Ar.IsPackageRelativePath(text) else text
        resolved = Path(outer).resolve()
        if resolved not in hashes:
            return False
        if resolved not in verified_files:
            verified_files[resolved] = file_sha256(resolved) == hashes[resolved]
        if not verified_files[resolved]:
            return False
        if not Ar.IsPackageRelativePath(text):
            return True
        import zipfile, io
        (_, member) = Ar.SplitPackageRelativePathOuter(text)
        try:
            with zipfile.ZipFile(resolved) as archive:
                while Ar.IsPackageRelativePath(member):
                    (nested, member) = Ar.SplitPackageRelativePathOuter(member)
                    archive = zipfile.ZipFile(io.BytesIO(archive.read(nested)))
                archive.getinfo(member)
            return True
        except (KeyError, OSError, zipfile.BadZipFile):
            return False
    for layer in source.GetUsedLayers():
        if layer.anonymous:
            continue
        if not registered_dependency(layer.realPath):
            raise ValueError(f'Unregistered/changed USD dependency: {layer.realPath}')
    geometry = 0
    for prim in source.Traverse():
        declared = prim.GetMetadata('apiSchemas')
        schemas = list(declared.GetAppliedItems()) if declared is not None else []
        if prim.IsInstance() or prim.IsInstanceable() or prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdGeom.Camera) or prim.GetTypeName().startswith(('Physics', 'Physx')) or any((schema.startswith(('Physics', 'Physx')) for schema in schemas)):
            raise ValueError('Register visual-only USD assets without physics, lights or cameras')
        geometry += int(prim.IsA(UsdGeom.Gprim))
        for attr in prim.GetAttributes():
            if str(attr.GetTypeName()) not in ('asset', 'asset[]'):
                continue
            value = attr.Get()
            for reference in list(value) if str(attr.GetTypeName()) == 'asset[]' and value is not None else [value]:
                if reference is None or not reference.path:
                    continue
                if reference.resolvedPath and registered_dependency(reference.resolvedPath):
                    continue
                module = asset.get('runtime_shader_modules', {}).get(reference.path)
                if attr.GetName() == 'info:mdl:sourceAsset' and module and Path(module['path']).is_file() and (file_sha256(module['path']) == module['sha256']):
                    continue
                raise ValueError(f'Unregistered/missing texture or shader module: {reference.path}')
    (low, high) = world_bounds(source, str(source.GetDefaultPrim().GetPath()))
    if not geometry or not np.allclose(high - low, asset['size_m'], atol=0.002, rtol=0) or (not np.allclose([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]], 0.0, atol=0.002)):
        raise ValueError('USD size_m / bottom-center pivot does not match its actual geometry')

def spawn_distractor(stage, item):
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    (asset, path) = (item['asset'], item['prim_path'])
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*item['position_xyz_m']))
    root.AddRotateZOp().Set(item['yaw_deg'])
    if asset['kind'] == 'usd':
        _validate_visual_usd(asset)
        child = stage.DefinePrim(path + '/Asset', 'Xform')
        if not child.GetReferences().AddReference(asset['resolved_path']):
            raise ValueError(f"Unable to reference {asset['id']}")
        UsdGeom.Xformable(root).AddScaleOp().Set(Gf.Vec3f(*[item['scale']] * 3))
    else:
        size = item['size_m']
        kind = asset['kind']
        if kind == 'cube':
            shape = UsdGeom.Cube.Define(stage, path + '/Geometry')
            shape.CreateSizeAttr(1.0)
        elif kind == 'cylinder':
            shape = UsdGeom.Cylinder.Define(stage, path + '/Geometry')
            shape.CreateRadiusAttr(0.5)
            shape.CreateHeightAttr(1.0)
            shape.CreateAxisAttr('Z')
        else:
            shape = UsdGeom.Sphere.Define(stage, path + '/Geometry')
            shape.CreateRadiusAttr(0.5)
        shape.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
        xf = UsdGeom.Xformable(shape)
        xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, size[2] / 2))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        material = UsdShade.Material.Define(stage, path + '/Look')
        shader = UsdShade.Shader.Define(stage, path + '/Look/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        color = np.asarray(asset['color_rgb'])
        linear = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear.tolist()))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.65)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
    (low, high) = world_bounds(stage, path)
    (position, radius) = (np.asarray(item['position_xyz_m']), item['footprint_radius_m'])
    if abs(low[2] - position[2]) > 0.003 or abs(high[2] - position[2] - item['size_m'][2]) > 0.003 or np.any(low[:2] < position[:2] - radius - 0.003) or np.any(high[:2] > position[:2] + radius + 0.003):
        raise ValueError(f"Actual distractor bounds disagree with placement: {asset['id']}")
    item['actual_bounds_world_m'] = [low.tolist(), high.tolist()]
