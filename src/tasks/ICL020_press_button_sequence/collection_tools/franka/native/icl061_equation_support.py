"""Match yanting ICL061's single white equation sheet on the shared table.

Visual construction and dimensions follow
/data0/yanting/ICL061_solve_equation/tools/equation_support.py
(SHA-256 498df859b9c023c222190ad7e1288170567c8e8c1ae6e327c95a563888e2cc28).
The official pad prims remain in place for collisions and reward labels.
"""
import hashlib
from pathlib import Path

SOURCE_SHA256 = '498df859b9c023c222190ad7e1288170567c8e8c1ae6e327c95a563888e2cc28'


def apply_support(stage, geometry, output, *, source_tabletop_z, target_tabletop_z):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    output = Path(output)
    asset = output / 'equation_support.usd'
    support = Usd.Stage.CreateNew(str(asset))
    UsdGeom.SetStageUpAxis(support, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(support, 1.)
    root = UsdGeom.Xform.Define(support, '/EquationSupport')
    support.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(support, '/EquationSupport/Sheet')
    count = len([name for name in geometry if name.startswith('mat')])
    if count not in (5, 6):
        raise ValueError(f'Expected five or six equation pads, got {count}')
    half_width = ((count - 1) * .085 + .10) / 2
    z = .7702 + (target_tabletop_z - source_tabletop_z)
    mesh.CreatePointsAttr([(-half_width, -.16, z), (half_width, -.16, z),
                           (half_width, .04, z), (-half_width, .04, z)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    material = UsdShade.Material.Define(support, '/EquationSupport/White')
    shader = UsdShade.Shader.Define(support, '/EquationSupport/White/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.87, .90, .92))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.95)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    support.GetRootLayer().Save()
    stage.DefinePrim('/World/EquationSupport').GetReferences().AddReference(str(asset.resolve()))
    for name, obj in geometry.items():
        if name.startswith('mat'):
            UsdGeom.Imageable(stage.GetPrimAtPath(str(obj.prim_path))).MakeInvisible()
    return dict(file=asset.name, sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
                source_code_sha256=SOURCE_SHA256,
                official_pad_colliders_retained=True, hidden_pad_count=count,
                visual_width_m=half_width * 2, visual_depth_m=.20,
                visual_z_m=z, visual_y_bounds_m=[-.16, .04])
