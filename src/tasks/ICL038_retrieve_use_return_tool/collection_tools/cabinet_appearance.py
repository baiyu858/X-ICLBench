"""Override cabinet visuals without changing the collision asset."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def apply_cabinet_appearance(stage, root_path, appearance, output_dir):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    from core.common.table_appearance import apply_table_appearance
    two_tone = appearance.get('kind') == 'two_tone'
    base = {**appearance, 'kind': 'solid'} if two_tone else appearance
    report = apply_table_appearance(stage, root_path, base, output_dir)
    base_material = UsdShade.Material.Get(stage, root_path + '/Ego2SimTableAppearance')
    handle_visuals = {'link_1': {7, 8, 9}, 'link_2': {7, 8, 9}, 'link_3': {8, 9, 10}}
    panel_visuals = {'link_1': 0, 'link_2': 0, 'link_3': 1}
    accent_material = handle_material = panel_material = border_material = None
    if two_tone:

        def flat_material(name, rgb):
            path = root_path + '/' + name
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, path + '/Surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in rgb]
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear))
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.6)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            return material
        accent_material = flat_material('KN_CoffeeTop', appearance['top_inset_color_rgb'])
        handle_material = flat_material('KN_DarkCoffeeHandles', appearance['handle_color_rgb'])
        panel_material = flat_material('KN_WarmWhiteDrawers', appearance['drawer_color_rgb'])
        border_material = flat_material('KN_WhiteTopBorder', appearance['top_border_color_rgb'])
    (bound, handle_bound, panel_bound, uninstanced) = ([], [], [], [])
    for name in ('link_0', 'link_1', 'link_2', 'link_3'):
        visuals = stage.GetPrimAtPath(f'{root_path}/{name}/visuals')
        if not visuals.IsValid():
            raise ValueError(f'Missing cabinet visuals: {name}')
        while True:
            instances = [p for p in Usd.PrimRange(visuals) if p.IsInstance()]
            if not instances:
                break
            for prim in instances:
                prim.SetInstanceable(False)
                uninstanced.append(str(prim.GetPath()))
        for prim in Usd.PrimRange(visuals):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
                continue
            path = str(prim.GetPath())
            is_handle = two_tone and any((f'/visual_{i}/' in path for i in handle_visuals.get(name, ())))
            is_panel = two_tone and name in panel_visuals and (f'/visual_{panel_visuals[name]}/' in path)
            is_top_border = two_tone and name == 'link_0' and ('/visual_7/' in path)
            material = handle_material if is_handle else panel_material if is_panel else border_material if is_top_border else base_material
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            for purpose in (UsdShade.Tokens.allPurpose, UsdShade.Tokens.preview, UsdShade.Tokens.full):
                binding.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose=purpose)
            bound.append(path)
            if is_handle:
                handle_bound.append(path)
            if is_panel:
                panel_bound.append(path)
    if not bound:
        raise RuntimeError('No cabinet visual meshes were recolored')
    if two_tone and (not all((any((f'/{name}/visuals/visual_{i}/' in path for path in handle_bound)) for (name, indices) in handle_visuals.items() for i in indices))):
        raise RuntimeError('Could not identify every cabinet handle visual mesh')
    if two_tone and (not all((any((f'/{name}/visuals/visual_{i}/' in path for path in panel_bound)) for (name, i) in panel_visuals.items()))):
        raise RuntimeError('Could not identify every cabinet front panel')
    top_inset_path = None
    if two_tone:
        parent = f'{root_path}/link_0/visuals/visual_7/World'
        mesh = UsdGeom.Mesh.Get(stage, parent + '/mesh')
        points = mesh.GetPointsAttr().Get() if mesh else None
        if not points:
            raise RuntimeError('Could not locate cabinet top mesh')
        (xmin, xmax) = (min((p[0] for p in points)), max((p[0] for p in points)))
        (ymin, ymax) = (min((p[1] for p in points)), max((p[1] for p in points)))
        (zmin, zmax) = (min((p[2] for p in points)), max((p[2] for p in points)))
        margin = 0.045
        if xmax - xmin <= 2 * margin or zmax - zmin <= 2 * margin or ymax - ymin > 0.1:
            raise RuntimeError('Unexpected cabinet top dimensions')
        top_inset_path = parent + '/kn_coffee_top_inset'
        inset = UsdGeom.Cube.Define(stage, top_inset_path)
        inset.CreateSizeAttr(1.0)
        transform = UsdGeom.Xformable(inset)
        transform.AddTranslateOp().Set(Gf.Vec3d((xmin + xmax) / 2, ymax + 0.004, (zmin + zmax) / 2))
        transform.AddScaleOp().Set(Gf.Vec3f(xmax - xmin - 2 * margin, 0.004, zmax - zmin - 2 * margin))
        binding = UsdShade.MaterialBindingAPI.Apply(inset.GetPrim())
        for purpose in (UsdShade.Tokens.allPurpose, UsdShade.Tokens.preview, UsdShade.Tokens.full):
            binding.Bind(accent_material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose=purpose)
    report.update(binding_policy='explicit_visual_mesh_and_subset_v1', bound_visual_prims=bound, uninstanced_visuals=uninstanced)
    if two_tone:
        report.update(style=appearance['style'], policy=appearance['policy'], base_color_rgb=appearance['base_color_rgb'], drawer_color_rgb=appearance['drawer_color_rgb'], top_border_color_rgb=appearance['top_border_color_rgb'], top_inset_color_rgb=appearance['top_inset_color_rgb'], handle_color_rgb=appearance['handle_color_rgb'], handle_visual_prims=handle_bound, drawer_panel_visual_prims=panel_bound, top_inset_visual_prim=top_inset_path, top_border_local_width_m=margin)
    return report
