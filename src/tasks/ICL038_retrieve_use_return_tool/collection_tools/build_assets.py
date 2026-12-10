"""Build task-local metre/Z-up USD assets from the preserved source models."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import json
import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
ROOT = Path(__file__).resolve().parents[1]

def material(stage, path, rgb, texture=None):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    color = shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f)
    color.Set(Gf.Vec3f(*rgb))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.72)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
    if texture:
        uv = UsdShade.Shader.Define(stage, path + '/UV')
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        tex = UsdShade.Shader.Define(stage, path + '/Texture')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
        tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
        tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        color.ConnectToSource(tex.ConnectableAPI(), 'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat

def mesh(stage, path, vertices, faces):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(np.asarray(vertices, np.float32).tolist())
    m.CreateFaceVertexCountsAttr([3] * len(faces))
    m.CreateFaceVertexIndicesAttr(np.asarray(faces).reshape(-1).tolist())
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateDoubleSidedAttr(True)
    return m

def build_legacy_teal_cabinet_overlay():
    """Author only appearance and the existing mass fixes, never source layers."""
    target = ROOT / 'assets/usd/three_drawer_cabinet.usda'
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim('/Cabinet', 'Xform')
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root.GetReferences().AddReference(str(ROOT / 'assets/three_drawer_cabinet/object.usd'))
    stage.OverridePrim('/Cabinet/base/visuals').SetMetadata('references', Sdf.ReferenceListOp.CreateExplicit([]))
    palette = {'Body': ([0.055, 0.17, 0.2], 0.56, 0.0), 'DrawerFront': ([0.12, 0.3, 0.34], 0.58, 0.0), 'Interior': ([0.3, 0.35, 0.36], 0.74, 0.0), 'Hardware': ([0.32, 0.35, 0.38], 0.28, 0.82)}
    mats = {}
    for (name, (rgb, roughness, metallic)) in palette.items():
        mat = material(stage, '/Cabinet/RuntimeLooks/' + name, rgb)
        shader = UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath()) + '/Surface'))
        shader.GetInput('roughness').Set(roughness)
        shader.GetInput('metallic').Set(metallic)
        mats[name] = mat
    assignments = []
    for link in range(4):
        path = f'/Cabinet/link_{link}/visuals'
        stage.OverridePrim(path).SetInstanceable(False)
        visual = stage.GetPrimAtPath(path)
        for part in visual.GetChildren():
            if not part.GetName().startswith('visual_'):
                continue
            number = int(part.GetName().split('_')[-1])
            if link == 0:
                role = 'Body'
            else:
                handles = (8, 9, 10) if link == 3 else (7, 8, 9)
                rails = (3, 11) if link == 3 else (10, 11)
                front = 1 if link == 3 else 0
                role = 'Hardware' if number in handles + rails else 'DrawerFront' if number == front else 'Interior'
            UsdShade.MaterialBindingAPI.Apply(part).Bind(mats[role], bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            assignments.append(dict(path=str(part.GetPath()), material=role))
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MassAPI):
            UsdPhysics.MassAPI(prim).CreateMassAttr(1.0 if prim.GetName() in ('base', 'link_0') else 0.25)
    text = stage.GetRootLayer().ExportToString().replace('@' + str(ROOT / 'assets/three_drawer_cabinet/object.usd') + '@', '@../three_drawer_cabinet/object.usd@')
    target.write_text(text)
    report = dict(source_original_color_available=False, cause='Source textures replaced by uniform RGB180 gray; previous root strong gray binding flattened all parts.', appearance='task-local teal body and drawer fronts, neutral interior, brushed metal handles and rails', original_assets_modified=False, geometry_physics_joints_modified=False, palette_linear_rgb={name: rgb for (name, (rgb, _, _)) in palette.items()}, visual_assignments=assignments)
    (target.parent / 'cabinet_material_report.json').write_text(json.dumps(report, indent=2) + '\n')
    build_report = target.parent / 'build_report.json'
    if build_report.exists():
        existing = _public_loads(build_report.read_text())
        existing['cabinet_overlay_changes'] = ['empty dummy base visual reference override', 'per-part teal body/front, neutral interior and metallic hardware materials', 'visual hierarchies deinstanced for per-part material bindings', 'explicit stable body masses (unchanged by material repair)']
        existing['cabinet_material_report'] = 'cabinet_material_report.json'
        build_report.write_text(json.dumps(existing, indent=2) + '\n')
    return report

def build_cabinet_overlay():
    """Reference the complete frozen ICL053 asset; bind appearance on load."""
    target = ROOT / 'assets/usd/three_drawer_cabinet_coffee_white_contrast.usda'
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim('/Cabinet', 'Xform')
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    source = ROOT / 'assets/t04_solid_v1/object.usd'
    root.GetReferences().AddReference(str(source))
    stage.OverridePrim('/Cabinet/base/visuals').SetMetadata('references', Sdf.ReferenceListOp.CreateExplicit([]))
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MassAPI):
            UsdPhysics.MassAPI(prim).CreateMassAttr(1.0 if prim.GetName() in ('base', 'link_0') else 0.25)
    target.write_text(stage.GetRootLayer().ExportToString().replace('@' + str(source) + '@', '@../t04_solid_v1/object.usd@'))
    report = dict(source='assets/t04_solid_v1/object.usd', runtime_overlay=str(target.relative_to(ROOT)), appearance='coffee_white_contrast; apply_cabinet_appearance on loaded root prim', original_assets_modified=False, source_directory_dependencies_preserved=True, scale_xyz=[0.22, 0.22, 0.16], physical_overlay='existing ICL038 stable masses; source geometry and joints preserved')
    (target.parent / 'cabinet_coffee_white_contrast_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def main(eraser_only=False):
    out = ROOT / 'assets/usd'
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'whiteboard_eraser.usda'
    if target.exists():
        target.unlink()
    stage = Usd.Stage.CreateNew(str(target))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/Eraser').GetPrim()
    stage.SetDefaultPrim(root)
    meta = _public_loads((ROOT / 'assets/whiteboard_eraser/model_data0.json').read_text())
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    scenes = {kind: trimesh.load(ROOT / f'assets/whiteboard_eraser/{kind}/base0.glb', force='scene') for kind in ('visual', 'collision')}
    transformed = {}
    for (kind, scene) in scenes.items():
        meshes = []
        for node in scene.graph.nodes_geometry:
            (tf, key) = scene.graph[node]
            g = scene.geometry[key].copy()
            g.apply_transform(tf)
            g.vertices = g.vertices * np.asarray(meta['scale']) @ rotation.T
            meshes.append(g)
        transformed[kind] = meshes
    collision = trimesh.util.concatenate(transformed['collision'])
    collision = collision.convex_hull
    transformed['collision'] = [collision]
    points = np.vstack([g.vertices for g in transformed['collision']])
    (low, high) = (points.min(0), points.max(0))
    offset = np.r_[(low[:2] + high[:2]) / 2, low[2]]
    for (kind, parts) in transformed.items():
        for (index, g) in enumerate(parts):
            g.vertices -= offset
            m = mesh(stage, f'/Eraser/{kind}_{index}', g.vertices, g.faces)
            if kind == 'collision':
                UsdGeom.Imageable(m).CreateVisibilityAttr('invisible')
                UsdPhysics.CollisionAPI.Apply(m.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
            else:
                source = getattr(g.visual, 'material', None)
                texture = getattr(source, 'baseColorTexture', None)
                texture_path = None
                if texture is not None:
                    name = f'eraser_base_color_{index}.png'
                    texture.convert('RGB').save(out / name)
                    texture_path = './' + name
                factor = getattr(source, 'baseColorFactor', None)
                rgb = [float(x) / 255 for x in factor[:3]] if factor is not None else [0.18] * 3
                mat = material(stage, f'/Eraser/Looks/Visual{index}', rgb, texture_path)
                UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
                if hasattr(g.visual, 'uv') and g.visual.uv is not None:
                    UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(np.asarray(g.visual.uv, np.float32).tolist())
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.12)
    stage.GetRootLayer().Save()
    eraser_size = (high - low).tolist()
    cabinet_report = _public_loads((out / 'cabinet_coffee_white_contrast_report.json').read_text()) if eraser_only else build_cabinet_overlay()
    report = dict(eraser_scale=meta['scale'], eraser_size_xyz_m=eraser_size, eraser_mass_kg=0.12, glb_to_z_up=rotation.tolist(), collision_bottom_center_offset_m=offset.tolist(), eraser_working_face=dict(source_axis='+Y', runtime_normal_local=[0.0, 0.0, -1.0], appearance='black face', backing='gray source -Y face', visual_and_collision_rotated_together=True), eraser_collision='source collision mesh convex hull; native convexHull cooking', cabinet_overlay_changes=['dummy base broken visual reference cleared', 'preserve complete ICL053 t04_solid_v1 directory; bind coffee_white_contrast on load', 'explicit stable body masses'], cabinet_profile=cabinet_report, original_assets_modified=False)
    (out / 'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
if __name__ == '__main__':
    if '--cabinet-only' in __import__('sys').argv:
        print(json.dumps(build_cabinet_overlay()), flush=True)
    else:
        main(eraser_only='--eraser-only' in __import__('sys').argv)
