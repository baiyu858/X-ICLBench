"""Build the fixed toolbox articulation and candidate task props as native USD."""
from pathlib import Path
import hashlib
import itertools
import uuid
import sys

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spec import HINGE, LID, OPEN_DEG, ROOT, SHELL, TARGETS, save

ROOT_DIR = ROOT / "assets/Object/RoboDojo"
ROBOTWIN = Path("/data0/ouziyi/assets_external/robotwin_od/2.0-2025-10-13/raw/objects")


def stage_for(kind, name):
    directory = ROOT_DIR / kind / name / "00000"
    directory.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(directory / "object.usda"))
    root = UsdGeom.Xform.Define(stage, "/Object")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    return stage, root, directory


def surface(stage, name, color):
    material = UsdShade.Material.Define(stage, f"/Object/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"/Object/Looks/{name}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.42)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def collider(prim):
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False).Set(.001)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False).Set(0.)


def cube(stage, path, center, size, material=None):
    cube_prim = UsdGeom.Cube.Define(stage, path)
    cube_prim.CreateSizeAttr(1)
    cube_prim.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube_prim.AddScaleOp().Set(Gf.Vec3f(*size))
    prim = cube_prim.GetPrim()
    collider(prim)
    if material is None:
        cube_prim.CreateVisibilityAttr("invisible")
    else:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def rigid(prim, mass):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)


def mesh_geometry(stage, path, mesh, material):
    geo = UsdGeom.Mesh.Define(stage, path)
    geo.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices])
    geo.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    geo.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist())
    geo.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(material)
    return geo


def write_asset(stage, directory, metadata):
    stage.GetRootLayer().Save()
    stage.GetRootLayer().Export(str(directory / "object.usd"))
    save(directory / "provenance.json", metadata)
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(
        stage.GetDefaultPrim()).ComputeAlignedRange()
    low, high = list(bbox.GetMin()), list(bbox.GetMax())
    vertices = list(itertools.product(*zip(low, high)))
    label = directory.parent.name
    slots = {}
    if label == "toolbox":
        for name, item in TARGETS.items():
            x = item["slot_x"]
            slots[f"{name}_slot"] = {"base_link": "Base", "frame": [
                [a, b, .008, 1., 0., 0., 0.]
                for a, b in itertools.product((x - .037, x + .037), (-.063, .063))
            ]}
        slots["lid_joint"] = {"parent_joint": "Hinge"}
    save(directory / "metadata.json", {
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, "robodojo/icl034/" + label)),
        "physics": {"mass": .55 if slots else .035, "friction": .72},
        "geometry": {"aligned_bbox": {"vertices": vertices, "extents": np.subtract(high, low).tolist()},
                     "radius": float(np.max(np.linalg.norm(vertices, axis=1)))},
        "active": {"functional": {}},
        "passive": {"functional": slots, "support": {}},
    })
    save(directory / "description.json", {"names": [label.replace("_", " ")]})


def toolbox():
    stage, root, directory = stage_for("Articulation", "toolbox")
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    case = UsdGeom.Xform.Define(stage, "/Object/Base")
    lid = UsdGeom.Xform.Define(stage, "/Object/Lid")
    lid.AddTranslateOp().Set(Gf.Vec3d(*HINGE))
    lid.AddRotateXOp().Set(-OPEN_DEG)
    rigid(case.GetPrim(), .55)
    rigid(lid.GetPrim(), .075)
    base_mat = surface(stage, "TealBody", (.027, .225, .203))
    lid_mat = surface(stage, "TealLid", (.035, .31, .273))
    handle_mat = surface(stage, "Handle", (.09, .116, .116))
    for name, (center, size) in SHELL.items():
        cube(stage, f"/Object/Base/{name}", center, size, base_mat)
    for name, (center, size) in LID.items():
        cube(stage, f"/Object/Lid/{name}", center, size, lid_mat if name == "panel" else handle_mat)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Object/Hinge")
    hinge.CreateBody0Rel().SetTargets([case.GetPath()])
    hinge.CreateBody1Rel().SetTargets([lid.GetPath()])
    hinge.CreateAxisAttr("X")
    hinge.CreateLocalPos0Attr(Gf.Vec3f(*HINGE))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0))
    hinge.CreateLowerLimitAttr(-OPEN_DEG)
    hinge.CreateUpperLimitAttr(0.)
    hinge.CreateCollisionEnabledAttr(False)
    hinge.GetPrim().AddAppliedSchema("PhysxJointAPI")
    hinge.GetPrim().CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float, custom=False).Set(.015)
    drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    drive.CreateStiffnessAttr(0)
    drive.CreateDampingAttr(.009)
    write_asset(stage, directory, {"source": "ICL036 reference silhouette and RoboDojo toolbox compartment concept",
        "original_geometry": True, "hinge_limits_deg": [-OPEN_DEG, 0.], "drive_stiffness": 0.})


def prop(label, size, color, source=None):
    stage, root, directory = stage_for("Rigid", label)
    material = surface(stage, "Prop", color)
    if source is None:
        mesh = trimesh.creation.annulus(r_min=.012, r_max=size[0] / 2, height=size[2], sections=48)
        provenance = {"source": "tape-roll geometry based on reference"}
    else:
        source = ROBOTWIN / source
        mesh = trimesh.load(source, force="scene").to_geometry()
        # Lay the principal bounding axis flat, in the same direction as its compartment.
        order = np.argsort(mesh.extents)
        vertices = mesh.vertices[:, [order[1], order[2], order[0]]].copy()
        if np.linalg.det(np.eye(3)[:, [order[1], order[2], order[0]]]) < 0:
            vertices[:, 0] *= -1
        vertices -= (vertices.max(axis=0) + vertices.min(axis=0)) / 2
        mesh.vertices = vertices * (np.asarray(size) / np.ptp(vertices, axis=0))
        provenance = {"source": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "visual": "source mesh, calibrated dimensions and clean material"}
    mesh_geometry(stage, "/Object/Visible", mesh, material)
    cube(stage, "/Object/Collider", (0, 0, 0), size)
    write_asset(stage, directory, provenance)


if __name__ == "__main__":
    toolbox()
    prop("tape_roll", TARGETS["tape_roll"]["size"], (.55, .31, .10))
    prop("glue_stick", TARGETS["glue_stick"]["size"], (.08, .52, .49), "095_glue/visual/base0.glb")
    prop("stamp", TARGETS["stamp"]["size"], (.74, .56, .14), "100_seal/visual/base0.glb")
