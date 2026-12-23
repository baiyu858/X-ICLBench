"""Apply and read back table appearance explicitly bound to each X5 source."""
import hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(env,row,out):
 from pxr import Usd,UsdGeom,UsdShade,Sdf
 spec=row['source_appearance'];stage=env.scene_manager.stage;table=env.scene_manager._tables[0];root=stage.GetPrimAtPath(table.prim_path)
 if spec['mode']=='source_usd':
  from source_equivalence import verify as verify_source
  return verify_source(env,row,out)
 mat,_=UsdShade.MaterialBindingAPI(root).ComputeBoundMaterial();assert mat,'Table has no bound material'
 shaders=[UsdShade.Shader(p) for p in Usd.PrimRange(mat.GetPrim()) if p.IsA(UsdShade.Shader)]
 values=[];colors=[];mdl_files=[]
 for shader in shaders:
  for attr in shader.GetPrim().GetAttributes():
   value=attr.Get()
   if attr.GetName()=='inputs:diffuseColor' and value is not None:colors.append(list(value))
   if attr.GetTypeName()==Sdf.ValueTypeNames.Asset and value and value.path:
    resolved=value.resolvedPath or value.path
    if str(resolved).endswith('.mdl'):
     path=Path(resolved);assert path.is_file();mdl_files.append(dict(path=str(path),sha256=sha(path)))
  values.append(dict(path=str(shader.GetPath()),id=shader.GetIdAttr().Get()))
 if spec['mode']=='solid_color':
  assert len(colors)==1 and np.allclose(colors[0],spec['color_rgb'],atol=1e-6),(colors,spec)
  assert any(s['id']=='UsdPreviewSurface' for s in values)
 else:
  # Verify the material actually bound in this scene against the frozen hash.
  assert spec['mode']=='native_material'
  assert any(x['sha256']==spec['native_mdl_sha256'] for x in mdl_files),(mdl_files,spec)
 meshes=[]
 for prim in Usd.PrimRange(root):
  if prim.IsA(UsdGeom.Gprim):
   bound,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial();assert bound and bound.GetPath()==mat.GetPath(),str(prim.GetPath())
   meshes.append(str(prim.GetPath()))
 assert meshes
 proof=dict(passed=True,source_episode=row['source_episode'],source_metadata_path=spec['source_metadata_path'],source_metadata_sha256=spec['source_metadata_sha256'],expected_mode=spec['mode'],expected_color_rgb=spec.get('color_rgb'),actual_diffuse_colors=colors,actual_mdl_files=mdl_files,material_path=str(mat.GetPath()),shaders=values,checked_geometry_prims=meshes,geometry_from_per_source_layout=True)
 (out/'table_appearance_validation.json').write_text(json.dumps(proof,indent=2)+'\n');return proof
def apply(env,row,out):
 spec=row['source_appearance'];assert row['split']=='clean'
 local=Path(__file__).resolve().parents[1]/'source/x5'/row['split']/row['source_name']/Path(spec['source_metadata_path']).name
 assert sha(local)==spec['source_metadata_sha256']
 if spec['mode']=='solid_color':
  from shared_runtime.official_environment import apply_table_color
  table=env.scene_manager._tables[0];apply_table_color(env.scene_manager.stage,table.prim_path,spec['color_rgb'],table_object=table)
 else:assert spec['mode']=='native_material'
 return verify(env,row,out)
