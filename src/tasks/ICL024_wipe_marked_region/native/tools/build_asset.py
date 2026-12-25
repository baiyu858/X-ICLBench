"""Build a blue folded-cloth USD with a rounded fold and compliant contact pads."""
from itertools import product
import json
from math import cos, exp, sin
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1] / "assets/objects/Rigid/clean_cloth_soft/00000"
SIZE = (.21, .17, .034)


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(ROOT / "object.usd"))
    root = UsdGeom.Xform.Define(stage, "/Cloth")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(.046)
    root.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
    root.GetPrim().CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
    material = UsdShade.Material.Define(stage, "/Cloth/Fabric")
    shader = UsdShade.Shader.Define(stage, "/Cloth/Fabric/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.016, .064, .255))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.96)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    mesh = UsdGeom.Mesh.Define(stage, "/Cloth/FoldedFabric")
    n = 31
    points = []
    for j, i in product(range(n), repeat=2):
        u, v = 2*i/(n-1)-1, 2*j/(n-1)-1
        x = .105 * u * (1-.065*v**8) + .003 * sin(2.9*v)
        y = .085 * v * (1-.025*u**6) + .0025 * sin(4.7*u)
        ridge = .026 * exp(-(v/.22)**2) * exp(-(u/.82)**6)
        z = .006 + ridge + .0022 * sin(11*u+3*v)*cos(10*v) + .0014 * cos(7*v-2*u)
        points.append(Gf.Vec3f(x,y,z))
    quads = [[j*n+i, j*n+i+1, (j+1)*n+i+1, (j+1)*n+i]
             for j, i in product(range(n-1), repeat=2)]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4]*len(quads))
    mesh.CreateFaceVertexIndicesAttr([j for quad in quads for j in quad])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    for name, size, z in (("Pad", (.199, .159, .007), .0035),
                          ("PinchFold", (.157, .022, .026), .020)):
        cube = UsdGeom.Cube.Define(stage, "/Cloth/" + name)
        cube.CreateSizeAttr(1)
        cube.AddTranslateOp().Set(Gf.Vec3d(0,0,z))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        cube.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        cube.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001)
    stage.GetRootLayer().Save()
    verts = [[a*.105,b*.085,c*.034] for a,b,c in product((-1,1),(-1,1),(0,1))]
    bbox = {"vertices": verts, "extents": SIZE}
    (ROOT / "metadata.json").write_text(json.dumps({
        "physics": {"mass": .046, "friction": .65, "compliant_contact_stiffness": 2400., "compliant_contact_damping": 8.},
        "geometry": {"aligned_bbox": bbox, "oriented_bbox": bbox},
    }, indent=2))
    (ROOT / "description.json").write_text(json.dumps({
        "description": ["Folded blue wiping cloth with compliant contact"],
        "caption": "Blue cloth",
    }, indent=2))


if __name__ == "__main__":
    build()
