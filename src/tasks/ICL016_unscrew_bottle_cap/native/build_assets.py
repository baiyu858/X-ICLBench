"""Split the reviewed ICL060 bottle mesh into two independent native assets."""
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parent
SOURCE = Path("/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo/"
              "task_packages/ICL060_put_bottles_into_dustbin/assets/usd/bottle_left.usda")
CAP_CENTER_Z = .104
ASSETS = ROOT / "assets/Object/RoboDojo/Rigid"


def material(stage, name, color, roughness, opacity=1.):
    path = "/root/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def mesh(stage, path, points, counts, indices):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype="float32")))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.asarray(counts, dtype="int32")))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(indices, dtype="int32")))
    m.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])
    return m


def hull(stage, rings):
    segments = 24
    angle = np.arange(segments) * 2 * np.pi / segments
    points = np.concatenate([np.column_stack((r * np.cos(angle), r * np.sin(angle),
                                               np.full(segments, z))) for z, r in rings])
    faces = [list(reversed(range(segments))), list(range(len(points) - segments, len(points)))]
    for layer in range(len(rings) - 1):
        for i in range(segments):
            a, b = layer * segments + i, layer * segments + (i + 1) % segments
            faces.append([a, b, b + segments, a + segments])
    collider = mesh(stage, "/root/collision/model", points, list(map(len, faces)),
                    np.concatenate(faces))
    collider.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr("convexHull")


def build(source, role, points, counts, index_blocks, selected, rings, mass, subsets):
    folder = ASSETS / ("icl016_" + role) / "00000"
    folder.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/root/visual")
    UsdGeom.Xform.Define(stage, "/root/collision")
    ids = np.unique(np.concatenate([index_blocks[i] for i in selected]))
    vertices = points[ids].copy()
    if role == "cap":
        vertices[:, 2] -= CAP_CENTER_Z
    materials = {
        "Plastic": material(stage, "Plastic", (.69, .72, .74), .24, .43),
        "Red": material(stage, "Red", (.53, .018, .027), .36),
        "Black": material(stage, "Black", (.019, .022, .02), .38),
    }
    groups = [("model", "Black", selected)]
    if role == "body":
        # Keep opaque label faces out of the transparent shell's RTX draw pass.
        red = np.intersect1d(selected, subsets["Red"])
        groups = [("model", "Plastic", np.setdiff1d(selected, red)), ("label", "Red", red)]
    for part, name, face_ids in groups:
        corners = np.concatenate([index_blocks[i] for i in face_ids])
        used, indices = np.unique(corners, return_inverse=True)
        coords = vertices[np.searchsorted(ids, used)]
        visual = mesh(stage, "/root/visual/" + part, coords, counts[face_ids], indices)
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(materials[name])
    hull(stage, rings)
    output = folder / "object.usd"
    if not stage.GetRootLayer().Export(str(output)):
        raise OSError(output)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    extent = (high - low).tolist()
    physics = dict(type="rigid", mass=mass, size=extent, static_friction=.9,
                   dynamic_friction=.65, restitution=0.)
    metadata = dict(geometry=dict(aligned_bbox=dict(extents=extent,
                    vertices=list(product(*zip(low.tolist(), high.tolist()))))),
                    visual={}, physics=physics, source=str(source))
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(path=str(output.relative_to(ROOT)), sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                visible_bounds_m=[low.tolist(), high.tolist()], mass_kg=mass)


def main():
    src = Usd.Stage.Open(str(SOURCE))
    visual = UsdGeom.Mesh.Get(src, "/Bottle/visual/model")
    points = np.asarray(visual.GetPointsAttr().Get()) * [1.1111112, 1.1111112, .8979592]
    counts = np.asarray(visual.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(visual.GetFaceVertexIndicesAttr().Get())
    blocks = np.split(indices, np.cumsum(counts)[:-1])
    cap = np.array(UsdGeom.Subset.Get(src, visual.GetPath().AppendChild("Cap")).GetIndicesAttr().Get())
    red = np.array(UsdGeom.Subset.Get(src, visual.GetPath().AppendChild("RedBand")).GetIndicesAttr().Get())
    body = np.setdiff1d(np.arange(len(counts)), cap)
    records = {
        "body": build(SOURCE, "body", points, counts, blocks, body,
                      [(-.109, .031), (-.100, .034), (.045, .034), (.073, .024),
                       (.093, .012)], .048, {"Red": red}),
        "cap": build(SOURCE, "cap", points, counts, blocks, cap,
                     [(-.0075, .0161), (.0057, .0161)], .006, {}),
    }
    (ROOT / "assets/manifest.json").write_text(json.dumps(
        dict(source=str(SOURCE), cap_axis="+Z", capped_center_local_z_m=CAP_CENTER_Z,
             parts=records), indent=2) + "\n")
    print(json.dumps(records))


if __name__ == "__main__":
    main()
