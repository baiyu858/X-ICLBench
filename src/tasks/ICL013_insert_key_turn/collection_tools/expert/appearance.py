"""Task-local plastic appearance, preserving geometry and camera parameters."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def srgb_to_linear(rgb):
    import numpy as np
    rgb = np.asarray(rgb, dtype=float)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).tolist()

def apply_key_plastic(stage, root):
    from pxr import Gf, Sdf, UsdShade
    material = UsdShade.Material.Define(stage, '/World/T13Looks/KeyPlastic')
    shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    for (name, kind, value) in [('diffuseColor', Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*srgb_to_linear((0.28, 0.46, 0.58)))), ('metallic', Sdf.ValueTypeNames.Float, 0.0), ('roughness', Sdf.ValueTypeNames.Float, 0.58), ('ior', Sdf.ValueTypeNames.Float, 1.46), ('opacity', Sdf.ValueTypeNames.Float, 1.0)]:
        shader.CreateInput(name, kind).Set(value)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    prim = stage.GetPrimAtPath(root)
    if not prim.IsValid():
        raise RuntimeError('Missing key visual root: ' + str(root))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    return dict(key_material=str(material.GetPath()), key_reference_srgb=[0.28, 0.46, 0.58], key_albedo_linear_rgb=srgb_to_linear((0.28, 0.46, 0.58)), metallic=0.0, roughness=0.58, geometry_preserved=True, camera_parameters_changed=False)

def audit_plastics(stage, roots):
    from pxr import Usd, UsdGeom, UsdShade
    checked = []
    for root in roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Gprim):
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            (material, _) = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            source = material.GetSurfaceOutput().GetConnectedSource() if material else None
            if not source:
                raise RuntimeError('Missing plastic material at ' + str(prim.GetPath()))
            shader = UsdShade.Shader(source[0].GetPrim())
            metallic = shader.GetInput('metallic').Get()
            roughness = shader.GetInput('roughness').Get()
            if metallic is None or abs(float(metallic)) > 1e-06 or roughness is None or (float(roughness) < 0.3):
                raise RuntimeError('Non-plastic effective material at ' + str(prim.GetPath()))
            checked.append(str(prim.GetPath()))
    if not checked:
        raise RuntimeError('Plastic audit found no visible geometry')
    return dict(passed=True, checked_prims=checked, policy='effective USD bindings, metallic zero, roughness >=0.3')
