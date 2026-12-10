"""Load visually registered Hard layouts without changing the shared scene.

Call after create_official_scene/reset_official_scene, before recording. Clutter
is static visual geometry; this loader does not certify an expert trajectory.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
import numpy as np
PRIM_ROOT = '/World/ICL057ReferenceClutter'
_HASH_CACHE = {}

def load_layout(path):
    layout = _public_loads(Path(path).read_text())
    validate_layout(layout)
    return layout

def native_layout(layout):
    """Native LayoutManager treats unknown top-level keys as physics groups."""
    return {key: value for (key, value) in layout.items() if key != 'ReferenceClutter'}

def create_reference_scene(repo, task_name, gpu, seed, app, layout, **kwargs):
    from core.common.official_scene import create_official_scene
    from .scene import ROOT, local_assets
    if task_name != 'play_Xylophone':
        raise ValueError('ICL057 reference layouts require play_Xylophone')
    validate_layout(layout)
    assets = {name: str(ROOT / f'assets/objects/{name}/00000/object.usdz') for name in ['mallet', 'xylophone']}
    with local_assets(assets):
        (env, cfg, visuals) = create_official_scene(repo, task_name, gpu, seed, app, native_layout(layout), **kwargs)
    try:
        visuals['reference_clutter'] = apply_reference_clutter(env, layout)
    except BaseException:
        env.close()
        raise
    return (env, cfg, visuals)

def reset_reference_scene(env, layout, seed, **kwargs):
    from core.common.official_scene import reset_official_scene
    from .scene import ROOT, local_assets
    validate_layout(layout)
    clear_reference_clutter(env)
    assets = {name: str(ROOT / f'assets/objects/{name}/00000/object.usdz') for name in ['mallet', 'xylophone']}
    with local_assets(assets):
        visuals = reset_official_scene(env, native_layout(layout), seed, **kwargs)
    visuals['reference_clutter'] = apply_reference_clutter(env, layout)
    return visuals

def validate_layout(layout):
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    from core.common.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M
    extension = layout.get('ReferenceClutter')
    if extension is None:
        return None
    if extension.get('schema_version') != 1 or extension.get('coordinate_frame') != 'world_xyz_m':
        raise ValueError('Unsupported ReferenceClutter schema/frame')
    expected = _public_loads(json.dumps(asdict(DEFAULT_SCENE_PROFILE.camera)))
    if extension.get('camera_profile') != expected:
        raise ValueError('Layout camera differs from the current shared camera; regenerate the layouts')
    if abs(extension['tabletop_z_m'] - OFFICIAL_TABLETOP_HEIGHT_M) > 1e-06:
        raise ValueError('Layout tabletop differs from the shared runtime')
    names = [item['name'] for item in extension['objects']]
    if not names or len(names) != len(set(names)):
        raise ValueError('Clutter names must be nonempty and unique')
    for item in extension['objects']:
        if not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', item['name']):
            raise ValueError('Invalid clutter prim name')
        for (key, shape) in [('position_xyz_m', (3,)), ('quaternion_wxyz', (4,)), ('scale_xyz', (3,))]:
            value = np.asarray(item[key], dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key}: {item['name']}")
        if np.any(np.asarray(item['scale_xyz']) <= 0) or not np.isclose(np.linalg.norm(item['quaternion_wxyz']), 1.0, atol=1e-05):
            raise ValueError('Invalid scale or quaternion')
        path = Path(item['usd_path']).resolve(strict=True)
        stat = path.stat()
        cache_key = (str(path), stat.st_size, stat.st_mtime_ns)
        if cache_key not in _HASH_CACHE:
            _HASH_CACHE[cache_key] = hashlib.sha256(path.read_bytes()).hexdigest()
        if _HASH_CACHE[cache_key] != item['asset_sha256']:
            raise ValueError(f'Asset checksum changed: {path}')
        item['collision_mode'] = 'static_convex_hull'
        item['physics_material'] = dict(static_friction=0.65, dynamic_friction=0.5, restitution=0.03)
    return extension

def clear_reference_clutter(env_or_stage):
    stage = getattr(getattr(env_or_stage, 'scene_manager', None), 'stage', env_or_stage)
    if stage.GetPrimAtPath(PRIM_ROOT):
        stage.RemovePrim(PRIM_ROOT)

def _set_surface_roughness(stage, root_path, roughness):
    from pxr import Sdf, Usd, UsdShade
    seen = set()
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        (material, _) = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material or material.GetPath() in seen:
            continue
        seen.add(material.GetPath())
        output = material.GetSurfaceOutput()
        source = output.GetConnectedSource() if output else None
        if source:
            shader = UsdShade.Shader(source[0])
            if shader and shader.GetIdAttr().Get() == 'UsdPreviewSurface':
                shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)

def apply_reference_clutter(env_or_stage, layout):
    """Apply exact world poses/scales, then check composed USD bounds and FOV.

    Input may be a native task environment or pxr.Usd.Stage. Returns a plain
    JSON audit. Calling this twice replaces only this loader's own subtree.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdLux, UsdShade
    from core.common.hard_scene_usd import world_bounds
    from core.common.task_hard import head_rectangle, require_in_frame
    extension = validate_layout(layout)
    stage = getattr(getattr(env_or_stage, 'scene_manager', None), 'stage', env_or_stage)
    clear_reference_clutter(stage)
    if extension is None:
        return dict(applied=False, objects=[])
    records = []
    try:
        UsdGeom.Xform.Define(stage, PRIM_ROOT)
        physics_material = UsdShade.Material.Define(stage, PRIM_ROOT + '/PhysicsMaterial')
        physics_api = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
        physics_api.CreateStaticFrictionAttr(0.65)
        physics_api.CreateDynamicFrictionAttr(0.5)
        physics_api.CreateRestitutionAttr(0.03)
        for item in extension['objects']:
            path = PRIM_ROOT + '/' + item['name']
            root = UsdGeom.Xform.Define(stage, path)
            root.AddTranslateOp().Set(Gf.Vec3d(*item['position_xyz_m']))
            q = item['quaternion_wxyz']
            root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
            root.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*item['scale_xyz']))
            asset = stage.DefinePrim(path + '/Asset', 'Xform')
            if not asset.GetReferences().AddReference(item['usd_path']):
                raise ValueError(f"Cannot compose {item['name']}")
            for prim in Usd.PrimRange(asset):
                if prim.IsA(UsdGeom.Camera) or prim.HasAPI(UsdLux.LightAPI):
                    raise ValueError('Reference assets must not add cameras or lights')
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                if prim.IsA(UsdGeom.Mesh):
                    collision = UsdPhysics.CollisionAPI.Apply(prim)
                    collision.CreateCollisionEnabledAttr(True)
                    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(prim)
                    mesh_collision.CreateApproximationAttr().Set('convexHull')
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics_material, materialPurpose='physics')
            (low, high) = world_bounds(stage, path)
            expected = np.asarray(item['world_bounds_m'])
            if np.any(low < expected[0] - 0.002) or np.any(high > expected[1] + 0.002):
                raise ValueError(f"Composed mesh exceeds fitted bounds: {item['name']}")
            if abs(low[2] - extension['tabletop_z_m']) > 0.003:
                raise ValueError(f"Object is not supported by the tabletop: {item['name']}")
            table = layout['Table']
            if isinstance(table, dict) and 'default_pos' in table:
                (center, size) = (np.asarray(table['default_pos']), np.asarray(table['scale']))
                if np.any(low[:2] < center[:2] - size[:2] / 2 - 0.001) or np.any(high[:2] > center[:2] + size[:2] / 2 + 0.001):
                    raise ValueError(f"Object outside tabletop: {item['name']}")
            rect = head_rectangle(low, high)
            require_in_frame(rect, item['name'])
            records.append(dict(name=item['name'], prim_path=path, world_bounds_m=[low.tolist(), high.tolist()], projected_bbox_xyxy_norm=rect.tolist(), collision_mode='static_convex_hull', physics_material=dict(static_friction=0.65, dynamic_friction=0.5, restitution=0.03)))
    except BaseException:
        clear_reference_clutter(stage)
        raise
    from .layout_safety import validate_scene, clearance_issues
    if hasattr(env_or_stage, 'scene_manager'):
        try:
            safety = validate_scene(env_or_stage, records)
        except BaseException:
            clear_reference_clutter(stage)
            raise
    else:
        from core.common.task_hard import rendered_bounds
        actual = {o['name']: np.asarray(rendered_bounds(stage, o['prim_path'])).tolist() for o in records}
        issues = clearance_issues(actual, {})
        if issues:
            clear_reference_clutter(stage)
            raise ValueError('ICL057 clutter clearance rejected: ' + repr(issues))
        safety = dict(status='passed', scope='clutter pairs only; full environment validation required')
    return dict(applied=True, schema_version=1, object_count=len(records), objects=records, source_video=extension['source_video'], metric_calibrated=False, clearance_validation=safety)
