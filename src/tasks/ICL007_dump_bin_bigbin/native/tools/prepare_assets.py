"""Prepare local USD variants from the official RoboDojo bowl and fluid."""
import hashlib
import argparse
import io
import json
from pathlib import Path
import zipfile
import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = Path("/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets/Object/RoboDojo")
LOCAL = ROOT / "assets/Object/RoboDojo"


def ceramic(stage, rgb):
    root = stage.GetDefaultPrim()
    path = root.GetPath().AppendChild("ICL007Ceramic")
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path.AppendChild("Preview"))
    shader.CreateIdAttr("UsdPreviewSurface")
    linear = tuple(((value + 0.055) / 1.055)**2.4 for value in rgb)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    binding = UsdShade.MaterialBindingAPI.Apply(root)
    binding.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)


def convert(kind, source_asset, category, rgb=None):
    source = OFFICIAL / kind / source_asset / "object.usdz"
    source_data = source.read_bytes()
    folder = LOCAL / kind / category / "00000"
    folder.mkdir(parents=True, exist_ok=True)
    asset = folder / "object.usd"
    with zipfile.ZipFile(io.BytesIO(source_data)) as archive:
        if any(Path(name).is_absolute() or ".." in Path(name).parts
               for name in archive.namelist()):
            raise ValueError(f"Unexpected archive path in {source}")
        root_name = archive.namelist()[0]
        (folder / "object.usd").write_bytes(archive.read(root_name))
        for name in archive.namelist()[1:]:
            archive.extract(name, folder)
    stage = Usd.Stage.Open(str(asset))
    if not stage or not stage.GetDefaultPrim() or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError(f"Invalid metric USD {asset}")
    if rgb is not None:
        collision = next((prim for prim in stage.Traverse()
                          if prim.HasAPI(UsdPhysics.CollisionAPI)), None)
        if collision is None:
            raise ValueError(f"Expected the official bowl collider in {asset}")
        ceramic(stage, rgb)
    stage.GetRootLayer().Save()
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(asset))
    if unresolved:
        raise ValueError(f"Unresolved dependencies in {asset}: {unresolved}")
    data = json.loads(source.with_name("metadata.json").read_text())
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    data["icl007_source"] = str(source)
    data["icl007_usd_sha256"] = digest
    (folder / "metadata.json").write_text(json.dumps(data, indent=2) + "\n")
    return {
        "category": category,
        "kind": kind,
        "model_index": 0,
        "usd": str(asset.relative_to(ROOT)),
        "sha256": digest,
        "source": str(source),
        "source_sha256": hashlib.sha256(source_data).hexdigest(),
        "extents_m": data["geometry"]["aligned_bbox"]["extents"],
        "ceramic_srgb": rgb,
        "status": "usd_validated_pending_physx",
    }


def add_grip_band(record, category):
    """Add an invisible annular collision band around the source bowl exterior."""
    asset = LOCAL / "Rigid" / category / "00000/object.usd"
    stage = Usd.Stage.Open(str(asset))
    root = stage.GetDefaultPrim()
    mesh = UsdGeom.Mesh.Define(stage, "/root/collision/icl007_grip_band")
    points = []
    faces = []
    segments = 48
    inner, outer = .074, .086
    z0, z1 = .004, .017
    for z in (z0, z1):
        for radius in (inner, outer):
            points.extend([
                (radius * math.cos(2 * math.pi * i / segments),
                 radius * math.sin(2 * math.pi * i / segments), z)
                for i in range(segments)
            ])
    # index layer = z * 2 * segments + radius * segments
    for i in range(segments):
        j = (i + 1) % segments
        faces.extend([
            [i, j, 2 * segments + j, 2 * segments + i],
            [segments + i, 3 * segments + i, 3 * segments + j, segments + j],
            [2 * segments + i, 2 * segments + j, 3 * segments + j, 3 * segments + i],
            [i, segments + i, segments + j, j],
        ])
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexDecomposition")
    UsdGeom.Imageable(mesh).MakeInvisible()
    stage.GetRootLayer().Save()
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    record["sha256"] = digest
    record["grip_band"] = {"inner_radius_m": inner, "outer_radius_m": outer,
                           "z_range_m": [z0, z1], "visual": "invisible_collision_only"}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rim-bowl", action="store_true")
    parser.add_argument("--cup-source", action="store_true")
    parser.add_argument("--grasp-tab", action="store_true")
    options = parser.parse_args()
    if options.grasp_tab:
        records = []
        for appearance, color in (("ivory", (.84, .75, .68)), ("green", (.52, .71, .61))):
            category = f"icl007_{appearance}_tab_bowl"
            record = convert("Rigid", "bowl/00014", category, color)
            asset = ROOT / record["usd"]
            stage = Usd.Stage.Open(str(asset))
            tab = UsdGeom.Cube.Define(stage, "/root/grasp_tab")
            tab.CreateSizeAttr(1.)
            tab.AddTranslateOp().Set(Gf.Vec3d(0., -.094, .017))
            tab.AddScaleOp().Set(Gf.Vec3f(.034, .052, .026))
            UsdPhysics.CollisionAPI.Apply(tab.GetPrim())
            stage.GetRootLayer().Save()
            record["sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
            meta_path = asset.with_name("metadata.json")
            meta = json.loads(meta_path.read_text())
            meta["icl007_usd_sha256"] = record["sha256"]
            meta["icl007_grasp_tab_local_m"] = [0., -.102, .022]
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")
            records.append(record)
        (ROOT / "assets/tab_bowl_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
        return
    if options.cup_source:
        source = OFFICIAL / "Rigid/cup/00007/object.usdz"
        metadata = json.loads((source.parent / "metadata.json").read_text())
        records = []
        for appearance in ("ivory", "green"):
            category = f"icl007_{appearance}_source_cup"
            folder = LOCAL / "Rigid" / category / "00000"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "object.usdz").write_bytes(source.read_bytes())
            item = dict(metadata)
            item["icl007_source"] = str(source)
            item["icl007_usd_sha256"] = hashlib.sha256((folder / "object.usdz").read_bytes()).hexdigest()
            (folder / "metadata.json").write_text(json.dumps(item, indent=2) + "\n")
            records.append({"category": category, "kind": "Rigid", "model_index": 0,
                            "usd": str((folder / "object.usdz").relative_to(ROOT)),
                            "sha256": item["icl007_usd_sha256"], "source": str(source),
                            "status": "official_usdz_reused"})
        (ROOT / "assets/cup_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
        return
    if options.rim_bowl:
        records = [
            add_grip_band(convert("Rigid", "bowl/00007", "icl007_ivory_rim_bowl", (0.84, 0.75, 0.68)), "icl007_ivory_rim_bowl"),
            add_grip_band(convert("Rigid", "bowl/00007", "icl007_green_rim_bowl", (0.52, 0.71, 0.61)), "icl007_green_rim_bowl"),
        ]
        (ROOT / "assets/rim_bowl_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
        return
    records = [
        convert("Rigid", "bowl/00014", "icl007_ivory_bowl", (0.84, 0.75, 0.68)),
        convert("Rigid", "bowl/00014", "icl007_green_bowl", (0.52, 0.71, 0.61)),
        convert("Fluid", "wuliangye/00000", "icl007_liquid"),
    ]
    (ROOT / "assets/manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Validated {len(records)} local USD assets")


if __name__ == "__main__":
    main()
