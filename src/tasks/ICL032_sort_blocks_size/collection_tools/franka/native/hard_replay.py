"""Apply the frozen NAS hard scene without sampling any model or transform."""
from pathlib import Path
import copy,hashlib,json,shutil

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def source_uv_mapping(original):
 bounds=original['placement']['table_bounds_xy']
 return dict(policy='nas_world_xy_uv_v1',source_bounds_xy=bounds,uv_origin_world_xy=bounds[:2],uv_span_world_m=[bounds[2]-bounds[0],bounds[3]-bounds[1]],wrap='repeat',hardware_geometry_unchanged=True)

def apply_source_table_uv(env,source):
 """Preserve NAS texture world scale and phase on the canonical larger table."""
 from pxr import Gf,Sdf,Usd,UsdGeom,UsdShade
 import numpy as np
 original=json.loads(Path(source).read_text())
 if not original['table'].get('texture_file'):return None
 bounds=np.asarray(original['placement']['table_bounds_xy'],float)
 assert bounds.shape==(4,) and np.isfinite(bounds).all() and (bounds[2:]>bounds[:2]).all()
 stage=env.scene_manager.stage;table=str(env.scene_manager._tables[0].prim_path);cache=UsdGeom.XformCache()
 for prim in Usd.PrimRange(stage.GetPrimAtPath(table)):
  if not prim.IsA(UsdGeom.Mesh):continue
  points=UsdGeom.Mesh(prim).GetPointsAttr().Get();transform=cache.GetLocalToWorldTransform(prim)
  values=[tuple((np.asarray(transform.Transform(Gf.Vec3d(*p)))[:2]-bounds[:2])/(bounds[2:]-bounds[:2])) for p in points]
  UsdGeom.PrimvarsAPI(prim).CreatePrimvar('ego2sim_table_st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set(values)
 texture=UsdShade.Shader.Get(stage,table+'/Ego2SimTableAppearance/Texture')
 for axis in ('S','T'):texture.CreateInput('wrap'+axis,Sdf.ValueTypeNames.Token).Set('repeat')
 return source_uv_mapping(original)

def verify_exact_table_material(env,source,output,checkpoint='initial'):
 from pxr import Gf,Usd,UsdGeom,UsdShade
 import numpy as np
 source=Path(source);output=Path(output);original=json.loads(source.read_text());appearance=original['table']
 stage=env.scene_manager.stage;table=str(env.scene_manager._tables[0].prim_path)
 expected=table+'/Ego2SimTableAppearance';material=UsdShade.Material.Get(stage,expected)
 assert material,'Expected tablecloth material is absent'
 surface=material.GetSurfaceOutput().GetConnectedSource()
 assert surface and str(surface[0].GetPrim().GetPath())==expected+'/Surface','Wrong composed tabletop surface shader'
 shader=UsdShade.Shader.Get(stage,expected+'/Surface')
 assert shader.GetIdAttr().Get()=='UsdPreviewSurface'
 assert abs(shader.GetInput('roughness').Get()-appearance['roughness'])<1e-6
 color=shader.GetInput('diffuseColor');texture_name=appearance.get('texture_file');texture_sha=None
 if texture_name:
  connection=color.GetConnectedSource()
  assert connection and str(connection[0].GetPrim().GetPath())==expected+'/Texture','Frozen texture is not connected to composed diffuse color'
  texture=UsdShade.Shader.Get(stage,expected+'/Texture')
  path=Path(texture.GetInput('file').Get().path)
  texture_sha=sha(source.parent/texture_name)
  assert path.is_file() and sha(path)==texture_sha and sha(output/texture_name)==texture_sha,'Tablecloth texture bytes differ from NAS frozen source'
  assert texture.GetInput('sourceColorSpace').Get()=='sRGB'
  assert all(texture.GetInput('wrap'+axis).Get()=='repeat' for axis in ('S','T')),'NAS world-scale texture must repeat beyond original table bounds'
  reader=UsdShade.Shader.Get(stage,expected+'/UV')
  assert reader.GetInput('varname').Get()=='ego2sim_table_st'
  connection=texture.GetInput('st').GetConnectedSource()
  assert connection and str(connection[0].GetPrim().GetPath())==expected+'/UV'
 else:
  assert not color.HasConnectedSource(),'Solid NAS style unexpectedly has a texture'
  srgb=np.asarray(appearance['base_color_rgb'],float)
  linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
  assert np.allclose(color.Get(),linear,rtol=0,atol=1e-6),'Composed solid color differs from NAS source'
 geometry=[];cache=UsdGeom.XformCache();bounds=np.asarray(original['placement']['table_bounds_xy'],float)
 for prim in Usd.PrimRange(stage.GetPrimAtPath(table)):
  if not prim.IsA(UsdGeom.Gprim):continue
  bound,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
  assert bound and str(bound.GetPath())==expected,'Tablecloth binding shadowed on '+str(prim.GetPath())
  row=dict(prim_path=str(prim.GetPath()),bound_material=str(bound.GetPath()))
  if texture_name and prim.IsA(UsdGeom.Mesh):
   uv=UsdGeom.PrimvarsAPI(prim).GetPrimvar('ego2sim_table_st');values=uv.Get()
   assert values is not None and len(values)==len(UsdGeom.Mesh(prim).GetPointsAttr().Get()) and np.isfinite(np.asarray(values)).all(),'Missing or invalid tablecloth UVs'
   transform=cache.GetLocalToWorldTransform(prim);points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
   world=np.asarray([transform.Transform(Gf.Vec3d(*p)) for p in points])
   expected_uv=(world[:,:2]-bounds[:2])/(bounds[2:]-bounds[:2])
   error=float(np.max(np.abs(np.asarray(values)-expected_uv)))
   assert uv.GetInterpolation()=='vertex' and error<1e-6,'Tablecloth world scale or phase differs from NAS'
   row.update(uv_count=len(values),uv_interpolation=uv.GetInterpolation(),nas_world_uv_verified=True,max_uv_error=error,world_bounds_xy=[*world[:,:2].min(axis=0).tolist(),*world[:,:2].max(axis=0).tolist()],uv_bounds=[*np.asarray(values).min(axis=0).tolist(),*np.asarray(values).max(axis=0).tolist()])
  geometry.append(row)
 assert geometry,'No rendered tabletop geometry was checked'
 layer=env._icl032_exact_hard_layer
 assert layer.identifier in stage.GetSessionLayer().subLayerPaths,'Hard appearance must override root opinions through the session layer'
 path=output/'table_material_validation.json'
 record=json.loads(path.read_text()) if path.exists() else dict(source_hard_scene_sha256=sha(source),style=appearance['style'],kind=appearance['kind'],source_texture_sha256=texture_sha,override_location='session_sublayer',world_uv_mapping=source_uv_mapping(original) if texture_name else None,observations=[])
 record['observations'].append(dict(checkpoint=checkpoint,passed=True,geometry=geometry,geometry_count=len(geometry),expected_material=expected))
 record.update(passed=all(x['passed'] for x in record['observations']),verified_geometry_count=len(geometry))
 path.write_text(json.dumps(record,indent=2)+'\n')
 return record

def apply_exact_hard(env,source,output):
 from pxr import Sdf,Usd
 from shared_runtime.table_appearance import apply_table_appearance
 from shared_runtime.hard_scene_usd import spawn_distractor,verify_table_region
 from shared_runtime.hard_lighting import apply_icl053_lighting
 from collection_pipeline.resource_paths import expand_config
 source=Path(source);output=Path(output);original=json.loads(source.read_text())
 plan=expand_config(copy.deepcopy(original))
 stage=env.scene_manager.stage;table=env.scene_manager._tables[0].prim_path
 verify_table_region(stage,table,plan['placement']['table_bounds_xy'],plan['placement']['tabletop_z'])
 layer=Sdf.Layer.CreateAnonymous('icl032_exact_hard_replay.usda');stage.GetSessionLayer().subLayerPaths.insert(0,layer.identifier)
 env._icl032_exact_hard_layer=layer
 with Usd.EditContext(stage,layer):
  texture=plan['table'].get('texture_file')
  if texture:shutil.copy2(source.parent/texture,output/texture)
  plan['applied_table']=apply_table_appearance(stage,table,plan['table'],output,texture_path=(output/texture) if texture else None)
  plan['applied_table']['world_uv_mapping']=apply_source_table_uv(env,source)
  if texture:
   assert sha(output/texture)==sha(source.parent/texture),'Frozen table texture changed'
  material_check=verify_exact_table_material(env,source,output)
  plan['applied_table'].update(verified_geometry_count=material_check['verified_geometry_count'],composed_material_verified=True)
  if texture:plan['applied_table']['texture_sha256']=sha(output/texture)
  plan['lighting']=[apply_icl053_lighting(stage,plan['lighting_generalization'],[])]
  for item in plan['distractors']:
   # Paths are relocatable; model bytes, scale and world transforms remain frozen.
   spawn_distractor(stage,item)
 layer.Export(str(output/'hard_scene_overrides.usda'))
 shutil.copy2(source.parent/'distractor_catalog.json',output/'distractor_catalog.json')
 for before,after in zip(original['distractors'],plan['distractors']):
  for key in ('scale','size_m','position_xyz_m','yaw_deg','prim_path'):assert before[key]==after[key]
 plan.update(source_hard_scene_sha256=sha(source),overrides_file='hard_scene_overrides.usda',overrides_sha256=sha(output/'hard_scene_overrides.usda'),replay_policy='exact_frozen_models_transforms_table_and_lighting')
 (output/'hard_scene.json').write_text(json.dumps(plan,indent=2))
 (output/'hard_scene_correspondence.json').write_text(json.dumps(dict(passed=True,source_sha256=sha(source),distractors=len(plan['distractors']),models_and_layout_exact=True,table_texture_exact=True,composed_table_material_verified=True,override_location='session_sublayer'),indent=2))
 return plan
