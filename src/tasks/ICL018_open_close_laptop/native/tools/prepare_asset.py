"""Prepare a local, nearly closed variant of the official laptop articulation."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = Path("/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets/Object/RoboDojo")
SOURCE = OFFICIAL / "Articulation/laptop/00000"
INITIAL_ANGLE_DEG = -5.0
ASSET_SCALE = .32 / .17933


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-angle", type=float, default=INITIAL_ANGLE_DEG)
    parser.add_argument("--variant", choices=("standard", "dark_rubber_feet", "matte_lid_grip",
                                            "closed_lid", "closed_lid_grip", "closed_lid_weighted",
                                            "closed_lid_supported", "closed_lid_antislip"), default="closed_lid")
    args = parser.parse_args()
    angle = 0. if args.variant.startswith("closed_lid") else args.initial_angle
    variant_root = ROOT / "assets"
    if args.variant != "standard":
        variant_root = variant_root / "variants" / args.variant
    target = variant_root / "objects/Articulation/laptop/00000"
    if not -12. <= angle <= 0.:
        parser.error("initial hinge angle must be in [-12, 0] degrees")
    target.mkdir(parents=True, exist_ok=True)
    archive = SOURCE / "object.usdz"
    with ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if not name.startswith("SubUSDs/textures/"):
                continue
            texture = target / name
            texture.resolve().relative_to(target)
            texture.parent.mkdir(parents=True, exist_ok=True)
            texture.write_bytes(bundle.read(name))
        (target / "object.usd").write_bytes(bundle.read("main.usdc"))
    for name in ("metadata.json", "description.json"):
        (target / name).write_bytes((SOURCE / name).read_bytes())
    stage = Usd.Stage.Open(str(target / "object.usd"))
    lid = stage.GetPrimAtPath("/root/E_displayer_5")
    joint = UsdPhysics.RevoluteJoint.Get(stage, lid.GetPath().AppendChild("RevoluteJoint_computer_9_up"))
    base = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
    base_transform = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(0)
    pivot = base_transform.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
    frame = Gf.Quatd(joint.GetLocalRot0Attr().Get())
    hinge_rotation = Gf.Rotation(Gf.Vec3d(1, 0, 0), angle).GetQuat()
    orient = frame * hinge_rotation
    for op in UsdGeom.Xformable(lid).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(pivot)
        elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            op.Set(orient)
    joint.GetPrim().GetAttribute("state:angular:physics:position").Set(angle)
    drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), "angular")
    drive.GetTargetPositionAttr().Set(angle)
    # Bake the scale below the links so RoboDojo can reset the base
    # transform without resetting one link's geometry scale.
    for link in (base, lid):
        xform = UsdGeom.Xformable(link)
        translation = next(op for op in xform.GetOrderedXformOps()
                           if op.GetOpType() == UsdGeom.XformOp.TypeTranslate)
        translation.Set(translation.Get() * ASSET_SCALE)
        for child in link.GetChildren():
            geometry = UsdGeom.Xformable(child)
            if not geometry or child.IsA(UsdPhysics.Joint):
                continue
            order = geometry.GetOrderedXformOps()
            scale_op = geometry.AddScaleOp(opSuffix="icl018Asset")
            scale_op.Set(Gf.Vec3f(ASSET_SCALE))
            geometry.SetXformOpOrder([scale_op, *order], geometry.GetResetXformStack())
    for anchor in (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr()):
        anchor.Set(anchor.Get() * ASSET_SCALE)
    if args.variant in ("closed_lid_weighted", "closed_lid_supported", "closed_lid_antislip"):
        UsdPhysics.MassAPI.Apply(base).CreateMassAttr(1.5)
        UsdPhysics.MassAPI.Apply(lid).CreateMassAttr(.35)
    # Author report schemas before PhysX creates its articulation views.
    for link in (base, lid):
        schemas = link.GetMetadata("apiSchemas")
        schemas = Sdf.TokenListOp.CreateExplicit([*schemas.GetAppliedItems(), "PhysxContactReportAPI"])
        link.SetMetadata("apiSchemas", schemas)
        link.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
    if args.variant != "standard":
        exterior = stage.GetPrimAtPath("/root/materials/mat_278924/PBRShader")
        exterior.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(.16, .18, .21))
        material = UsdShade.Material.Define(stage, "/root/ICL018_RubberFeet")
        friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        friction.CreateStaticFrictionAttr(.95)
        friction.CreateDynamicFrictionAttr(.80)
        friction.CreateRestitutionAttr(0.)
        foot, = [prim for prim in Usd.PrimRange(base)
                 if prim.IsA(UsdGeom.Mesh) and prim.GetParent().GetName() == "E_foot_mat_4"]
        binding = UsdShade.MaterialBindingAPI.Apply(foot)
        binding.Bind(material, materialPurpose="physics")
        if args.variant == "closed_lid_antislip":
            # The shell overlaps the low rubber feet in the cooked contact
            # geometry. Use the same friction on the underside and feet.
            friction.GetStaticFrictionAttr().Set(1.25)
            friction.GetDynamicFrictionAttr().Set(1.1)
            material.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(
                ["PhysicsMaterialAPI", "PhysxMaterialAPI"]))
            for attribute, value in (("frictionCombineMode", "max"),
                                     ("restitutionCombineMode", "min")):
                material.GetPrim().CreateAttribute(
                    f"physxMaterial:{attribute}", Sdf.ValueTypeNames.Token).Set(value)
            for collider in Usd.PrimRange(base):
                if (collider.HasAPI(UsdPhysics.CollisionAPI)
                        and collider.GetParent().GetName() == "E_Group_2"):
                    UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, materialPurpose="physics")
        if args.variant == "closed_lid_supported":
            # Keep the rubber pads below the lowest shell collider when
            # contact offsets and mesh approximation are taken into account.
            foot_group = UsdGeom.Xformable(foot.GetParent())
            order = foot_group.GetOrderedXformOps()
            offset = foot_group.AddTranslateOp(opSuffix="icl018Support")
            offset.Set(Gf.Vec3d(0., 0., -.0015))
            foot_group.SetXformOpOrder([offset, *order], foot_group.GetResetXformStack())
    if args.variant == "matte_lid_grip":
        exterior.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(.065, .075, .09))
        screen = stage.GetPrimAtPath("/root/materials/mat_278932/PBRShader")
        diffuse = screen.GetAttribute("inputs:diffuseColor")
        diffuse.ClearConnections()
        diffuse.Set(Gf.Vec3f(.008, .009, .011))
        emissive = screen.GetAttribute("inputs:emissiveColor")
        if emissive.IsValid():
            emissive.ClearConnections()
            emissive.Set(Gf.Vec3f(0.))
    if args.variant in ("matte_lid_grip", "closed_lid_grip"):
        material = UsdShade.Material.Define(stage, "/root/ICL018_LidFriction")
        friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        friction.CreateStaticFrictionAttr(.85)
        friction.CreateDynamicFrictionAttr(.7)
        friction.CreateRestitutionAttr(0.)
        for prim in Usd.PrimRange(lid):
            if prim.IsA(UsdGeom.Mesh) and prim.GetParent().GetName() == "lid":
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()
    (variant_root / "laptop_provenance.json").write_text(json.dumps({
        "variant": args.variant, "source": str(archive), "source_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "asset": str((target / "object.usd").relative_to(ROOT)),
        "asset_sha256": hashlib.sha256((target / "object.usd").read_bytes()).hexdigest(),
        "uniform_asset_scale": ASSET_SCALE, "initial_joint_position_deg": angle, "base": str(base.GetPath()),
        "lid": str(lid.GetPath()), "hinge_pivot_local_m": list(pivot),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
