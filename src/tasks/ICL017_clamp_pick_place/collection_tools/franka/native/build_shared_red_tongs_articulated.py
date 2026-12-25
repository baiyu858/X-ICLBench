"""Turn shared_runtime's static red food tongs into a hinged USD derivative.

Run with USD's pxr Python bindings. The source asset is read only; the output
has three rigid bodies (hub and two rails), two revolute joints, and opening
drives that represent a spring. The curved source mesh remains visual geometry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = Path(
    "/autodl-fs/data/ouziyi/workspace/robodojo/"
    "shared_runtime/assets/distractors/complete_t02/red_tongs/object.usda"
)
DEFAULT_OUTPUT = HERE / "assets" / "red_food_tongs_articulated.usda"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source_path = args.source.resolve()
    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    source = Usd.Stage.Open(str(source_path))
    if source is None:
        raise FileNotFoundError(source_path)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Tongs")
    stage.SetDefaultPrim(root.GetPrim())

    looks = UsdGeom.Scope.Define(stage, "/Tongs/Looks")
    red = UsdShade.Material.Define(stage, "/Tongs/Looks/Red")
    shader = UsdShade.Shader.Define(stage, "/Tongs/Looks/Red/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.72, 0.025, 0.04))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
    red.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    friction = UsdShade.Material.Define(stage, "/Tongs/Looks/Friction")
    physics_material = UsdPhysics.MaterialAPI.Apply(friction.GetPrim())
    physics_material.CreateStaticFrictionAttr(1.5)
    physics_material.CreateDynamicFrictionAttr(1.2)
    physics_material.CreateRestitutionAttr(0.0)

    masses = {"Hub": 0.025, "LeftRail": 0.035, "RightRail": 0.035}
    for name, mass in masses.items():
        prim = UsdGeom.Xform.Define(stage, f"/Tongs/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)

    counts = {"Hub": 0, "LeftRail": 0, "RightRail": 0}
    for i in range(20):
        # Meshes 0/1 and 2/3 are the two handles and tips. The remaining
        # source meshes form the curved spring end, which is the rigid hub.
        body = "RightRail" if i in (0, 1) else "LeftRail" if i in (2, 3) else "Hub"
        for kind in ("Visual", "Collision"):
            original = UsdGeom.Mesh(source.GetPrimAtPath(f"/Asset/{kind}_{i}"))
            if not original.GetPrim().IsValid():
                raise RuntimeError(f"Missing source mesh: {kind}_{i}")
            mesh = UsdGeom.Mesh.Define(stage, f"/Tongs/{body}/{kind}_{i}")
            # Source long axis is X. Rotate it 90 degrees into +Y and shift
            # its curved pivot to the origin. Center 12 mm thickness on Z=0.
            mesh.CreatePointsAttr().Set(
                [Gf.Vec3f(-p[1], p[0] + 0.09, p[2] - 0.006) for p in original.GetPointsAttr().Get()]
            )
            mesh.CreateFaceVertexCountsAttr().Set(original.GetFaceVertexCountsAttr().Get())
            mesh.CreateFaceVertexIndicesAttr().Set(original.GetFaceVertexIndicesAttr().Get())
            mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
            if kind == "Visual":
                mesh.CreateDisplayColorAttr().Set([Gf.Vec3f(0.72, 0.025, 0.04)])
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(red)
            else:
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                    friction, materialPurpose="physics"
                )
                mesh.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            counts[body] += 1

    for name, target, lower, upper in (
        ("LeftRail", 20.0, 0.0, 25.0),
        ("RightRail", -20.0, -25.0, 0.0),
    ):
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Tongs/{name}Hinge")
        joint.CreateBody0Rel().SetTargets(["/Tongs/Hub"])
        joint.CreateBody1Rel().SetTargets([f"/Tongs/{name}"])
        joint.CreateAxisAttr(UsdPhysics.Tokens.z)
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
        joint.CreateLowerLimitAttr(lower)
        joint.CreateUpperLimitAttr(upper)
        joint.CreateCollisionEnabledAttr(False)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr(UsdPhysics.Tokens.force)
        drive.CreateTargetPositionAttr(target)
        drive.CreateStiffnessAttr(0.02)
        drive.CreateDampingAttr(0.003)
        drive.CreateMaxForceAttr(0.5)

    UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath("/Tongs/LeftRail")).CreateFilteredPairsRel().AddTarget(
        "/Tongs/RightRail"
    )
    stage.GetRootLayer().Save()
    provenance = {
        "source": str(source_path),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "derivative": str(out_path),
        "method": "split_source_meshes_into_two_hinged_rigid_rails_and_curved_hub",
        "physical_model": "revolute_joints_with_opening_drives; curved strip is visual, not FEM deformable",
        "mesh_counts": counts,
    }
    out_path.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
