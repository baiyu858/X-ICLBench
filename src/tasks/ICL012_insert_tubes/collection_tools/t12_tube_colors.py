"""Distinct seeded tube colors without changing layout, geometry, or physics."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
PALETTE_SRGB = {'blue': (0.12, 0.36, 0.9), 'green': (0.12, 0.7, 0.3), 'yellow': (0.96, 0.8, 0.08), 'red': (0.9, 0.12, 0.12), 'pink': (0.96, 0.38, 0.65), 'purple': (0.58, 0.22, 0.82)}

def sample_tube_colors(seed):
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 121206]))
    selected = rng.choice(list(PALETTE_SRGB), size=3, replace=False)
    return {f'tube{i}': {'name': str(name), 'srgb': list(PALETTE_SRGB[str(name)])} for (i, name) in enumerate(selected)}

def apply_tube_colors(stage, objects, seed):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    selected = sample_tube_colors(seed)
    checked = {}
    for (label, color) in selected.items():
        root = stage.GetPrimAtPath(objects[label].prim_path)
        if not root.IsValid():
            raise RuntimeError('Missing T12 tube visual root: ' + label)
        rgb = np.asarray(color['srgb'])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        material = UsdShade.Material.Define(stage, '/World/T12TubeLooks/' + label)
        shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.5)
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(1.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(root).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        visible = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Gprim) or 'collision' in str(prim.GetPath()).lower():
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            (bound, _) = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if not bound or bound.GetPath() != material.GetPath():
                raise RuntimeError('T12 tube color binding did not reach ' + str(prim.GetPath()))
            visible.append(str(prim.GetPath()))
        if not visible or not np.allclose(shader.GetInput('diffuseColor').Get(), linear):
            raise RuntimeError('T12 tube color readback failed: ' + label)
        checked[label] = dict(color, linear_rgb=linear.tolist(), material=str(material.GetPath()), checked_visual_prims=visible)
    return dict(policy='three_distinct_of_six_v1', seed=int(seed), palette_srgb={k: list(v) for (k, v) in PALETTE_SRGB.items()}, tubes=checked, passed=True, geometry_and_physics_unchanged=True)
