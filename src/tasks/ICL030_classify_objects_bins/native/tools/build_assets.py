"""Task-local USD wrappers around the official classify_objects asset library."""
from xiclbench.paths import expand_path
from pathlib import Path
import hashlib, json, math, uuid
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(expand_path('${ROBODOJO_ASSET_ROOT}/Object/RoboDojo'))

def bounds(stage, prim):
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(prim).ComputeAlignedRange()
    return (np.asarray(box.GetMin()), np.asarray(box.GetMax()))

def build(kind, category, index, rotation=(0, 0, 0), scale=1.0, color=None):
    source = SOURCE / kind / category / f'{index:05d}' / 'object.usdz'
    folder = ROOT / 'assets/Object/RoboDojo' / kind / category / f'{index:05d}'
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / 'object.usd'
    if destination.exists():
        return json.loads((folder / 'metadata.json').read_text())['icl030_asset']
    stage = Usd.Stage.CreateNew(str(destination))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, '/Object')
    stage.SetDefaultPrim(root.GetPrim())
    child = UsdGeom.Xform.Define(stage, '/Object/Model')
    child.GetPrim().GetReferences().AddReference(str(source))
    for prim in Usd.PrimRange(child.GetPrim()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    xf = UsdGeom.Xformable(child)
    xf.ClearXformOpOrder()
    translate = xf.AddTranslateOp()
    translate.Set(Gf.Vec3d(0, 0, 0))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
    xf.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    low, high = bounds(stage, child.GetPrim())
    translate.Set(Gf.Vec3d(*-(low + high) / 2))
    if kind == 'Rigid':
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateRigidBodyEnabledAttr(True)
    if color is not None:
        mat = UsdShade.Material.Define(stage, '/Object/Looks/Color')
        shader = UsdShade.Shader.Define(stage, '/Object/Looks/Color/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.5)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    low, high = bounds(stage, root.GetPrim())
    ext = high - low
    colliders = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.IsA(UsdGeom.Mesh) else 'primitive'
            colliders.append({'path': str(prim.GetPath()), 'approximation': approximation})
    if not colliders:
        raise RuntimeError('No official colliders: ' + str(source))
    stage.GetRootLayer().Save()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    asset = {'kind': kind, 'category': category, 'index': index, 'usd': str(destination.relative_to(ROOT)), 'source': str(source), 'source_sha256': source_hash, 'rotation_xyz_deg': list(rotation), 'uniform_scale': scale, 'extents_m': ext.tolist(), 'low_m': low.tolist(), 'high_m': high.tolist(), 'colliders': colliders, 'license': 'inherited_official_asset; not republished', 'status': 'authored_pending_PhysX'}
    metadata = {'uuid': str(uuid.uuid5(uuid.NAMESPACE_URL, 'ICL030/' + kind + '/' + category + '/' + str(index))), 'physics': {'mass': 0.08 if category == 'figurine' else 0.035, 'friction': 0.6}, 'geometry': {'aligned_bbox': {'vertices': [[x, y, z] for x in (float(low[0]), float(high[0])) for y in (float(low[1]), float(high[1])) for z in (float(low[2]), float(high[2]))], 'extents': ext.tolist()}, 'radius': float(np.linalg.norm(ext[:2]) / 2)}, 'icl030_asset': asset}
    metadata['geometry']['oriented_bbox'] = dict(metadata['geometry']['aligned_bbox'])
    (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    desc = {'caption': {'name': [category]}, 'description': ['Official RoboDojo ' + category + ' reused for ICL030.']}
    (folder / 'description.json').write_text(json.dumps(desc, indent=2) + '\n')
    print('ASSET', category, index, ext.tolist(), colliders, flush=True)
    return asset

def main():
    assets = []
    for i, color in [(2, (0.92, 0.92, 0.88)), (3, (0.025, 0.05, 0.8)), (4, (0.88, 0.025, 0.025))]:
        assets.append(build('Geometry', 'basket', i, color=color))
    assets.append(build('Rigid', 'figurine', 0, rotation=(90, 0, 90), scale=0.8))
    assets.append(build('Rigid', 'pen', 0))
    assets.append(build('Rigid', 'watch', 1, rotation=(0, 90, 0)))
    assets.append(build('Rigid', 'small_cube', 0))
    (ROOT / 'assets/asset_manifest.json').write_text(json.dumps({'task_id': 'ICL030', 'source': 'official RoboDojo classify_objects family', 'geometry_policy': 'retain official visual/collision meshes; rigid approximation for doll/watch', 'assets': assets}, indent=2) + '\n')
if __name__ == '__main__':
    main()
