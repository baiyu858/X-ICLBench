"""Restore source-authored hard appearance and read actual stage properties."""
import hashlib,json,re,os,os
from pathlib import Path
import numpy as np

T=Path(__file__).resolve().parents[1]
def apply_and_readback(env, layout, out, source_appearance=None):
 from pxr import Gf,Sdf,Usd,UsdGeom,UsdLux,UsdShade
 case=layout['icl001_layout']['reference_source']['case'];source=T/'source/x5'/case
 stage=env.scene_manager.stage;table=env.scene_manager._tables[0].prim_path
 record=dict(source_episode=case,passed=False)
 for old_visual in ['/World/SharedHardDistractors','/World/SharedHardICL053Light']:
  if stage.GetPrimAtPath(old_visual):stage.RemovePrim(old_visual)
 if case.startswith('hard/'):
  h=json.loads((source/'hard_scene.json').read_text());audit=__import__('collection_pipeline.resource_paths',fromlist=['expand_config']).expand_config(json.loads((T/'reports/hard_asset_audit.json').read_text()));assert audit['complete']
  mapping={r['source']:r for r in audit['resolved']};refs={}
  raw=(source/'hard_scene_overrides.usda').read_text()
  def localize(m):
   old=m.group(1)
   if old.endswith('/table_texture.png'):p=source/'table_texture.png'
   elif old.endswith('/Assets/Background/brown_photostudio_02_4k.hdr'):p=Path(os.environ['ROBODOJO_ASSET_ROOT'])/'Background/brown_photostudio_02_4k.hdr'
   else:
    row=mapping[old];p=Path(row['destination']);assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
   assert p.is_file(),p
   refs[old]=str(p.resolve());return '@'+str(p.resolve())+'@'
  raw=re.sub(r'@([^@]+)@',localize,raw)
  old=layout['Table']['prim_path'];raw=raw.replace(old,table).replace('over "'+old.rsplit('/',1)[-1]+'"','over "'+table.rsplit('/',1)[-1]+'"')
  layer=Sdf.Layer.CreateAnonymous('ICL001_source_'+case.replace('/','_')+'.usda');assert layer.ImportFromString(raw)
  # Merge only authored visual prims/properties. Adding a session sublayer
  # resyncs /World and invalidates the live PhysX articulation views.
  destination=stage.GetRootLayer()
  def merge(spec):
   path=spec.path;prim=stage.GetPrimAtPath(path)
   if not prim:
    Sdf.CreatePrimInLayer(destination,path.GetParentPath())
    assert Sdf.CopySpec(layer,path,destination,path);return
   for key in spec.ListInfoKeys():
    if key in ['specifier','typeName']:continue
    if key=='apiSchemas':
     values=spec.GetInfo(key).GetAddedOrExplicitItems()
     for value in values:
      prim.AddAppliedSchema(value)
    else:prim.SetMetadata(key,spec.GetInfo(key))
   for prop in spec.properties:assert Sdf.CopySpec(layer,prop.path,destination,prop.path)
   for child in spec.nameChildren:merge(child)
  for spec in layer.rootPrims:merge(spec)
  env._icl001_source_layer=layer
  layer.Export(str(out/'source_hard_overrides_localized.usda'))
  record.update(hard_source_sha256=hashlib.sha256((source/'hard_scene_overrides.usda').read_bytes()).hexdigest(),localized_references=refs)
  for light in h['lighting']:
   prim=stage.GetPrimAtPath(light['prim_path']);assert prim and prim.IsActive()
   api=UsdLux.LightAPI(prim)
   assert abs(float(api.GetIntensityAttr().Get())-light['actual_intensity'])<1e-4
   assert abs(float(api.GetExposureAttr().Get())-light['actual_exposure_ev'])<1e-4
   assert np.allclose(api.GetColorAttr().Get(),light['actual_color_rgb'],atol=1e-6)
   assert bool(api.GetEnableColorTemperatureAttr().Get())==light['actual_enable_color_temperature']
   for disabled in light.get('disabled_native_lights',[]):
    prim_disabled=stage.GetPrimAtPath(disabled['prim_path']);assert prim_disabled and not prim_disabled.IsActive()
   for preserved in light.get('preserved_native_lights',[]):
    actual_room=env.scene_manager._rooms[0].prim_path
    actual_path=preserved['prim_path'].replace(layout['Room']['prim_path'],actual_room)
    prim_preserved=stage.GetPrimAtPath(actual_path)
    assert prim_preserved and prim_preserved.IsActive(),dict(expected=preserved['prim_path'],actual_path=actual_path,available_lights=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)])
    record.setdefault('native_light_path_mapping',[]).append(dict(source=preserved['prim_path'],actual=actual_path))
    a=UsdLux.LightAPI(prim_preserved)
    assert abs(float(a.GetIntensityAttr().Get())-preserved['intensity'])<1e-4
    assert abs(float(a.GetExposureAttr().Get())-preserved['exposure_ev'])<1e-4
    assert np.allclose(a.GetColorAttr().Get(),preserved['color_rgb'],atol=1e-6)
  clutter=[]
  for item in h['distractors']:
   prim=stage.GetPrimAtPath(item['prim_path']);assert prim and prim.IsActive()
   ops={op.GetOpName():op.Get() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
   assert np.allclose(ops['xformOp:translate'],item['position_xyz_m'],atol=1e-7)
   assert abs(float(ops['xformOp:rotateZ'])-item['yaw_deg'])<1e-4
   assert np.allclose(ops['xformOp:scale'],[item['scale']]*3,atol=1e-6)
   clutter.append(dict(prim_path=item['prim_path'],asset_sha256=item['asset']['sha256'],position_xyz_m=list(ops['xformOp:translate']),yaw_deg=float(ops['xformOp:rotateZ']),scale=list(ops['xformOp:scale'])))
  record['source_clutter']=clutter
  material=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(table)).ComputeBoundMaterial()[0]
  assert 'Ego2SimTableAppearance' in str(material.GetPath())
  record['table_material']=str(material.GetPath())
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
 bbox=cache.ComputeWorldBound(stage.GetPrimAtPath(table)).ComputeAlignedRange()
 lo=np.array(bbox.GetMin());hi=np.array(bbox.GetMax());size=hi-lo;center=(hi+lo)/2
 assert np.allclose(size,layout['Table']['scale'],atol=1e-5),(size,layout['Table']['scale'])
 assert np.allclose(center,layout['Table']['default_pos'],atol=1e-5),(center,layout['Table']['default_pos'])
 record['table_geometry']=dict(prim_path=table,size_m=size.tolist(),center_m=center.tolist(),expected_size_m=layout['Table']['scale'],expected_center_m=layout['Table']['default_pos'])
 lights=[]
 for p in stage.Traverse():
  if not p.HasAPI(UsdLux.LightAPI):continue
  a=UsdLux.LightAPI(p);tex=p.GetAttribute('inputs:texture:file')
  lights.append(dict(path=str(p.GetPath()),type=p.GetTypeName(),active=p.IsActive(),intensity=a.GetIntensityAttr().Get(),exposure=a.GetExposureAttr().Get(),color_rgb=list(a.GetColorAttr().Get()),enable_color_temperature=a.GetEnableColorTemperatureAttr().Get(),color_temperature=a.GetColorTemperatureAttr().Get(),texture=str(tex.Get()) if tex else None,world_matrix=list(map(list,UsdGeom.XformCache().GetLocalToWorldTransform(p)))))
 if case.startswith('clean/'):
  background=layout['Background']
  matches=[light for light in lights if light['active'] and light['type']=='DomeLight' and background['category_name'] in (light.get('texture') or '') and abs(float(light['intensity'])-float(background['intensity']))<1e-4]
  assert matches,dict(reason='clean source HDR/intensity differs',expected=background,actual=lights)
  record['source_background_check']=dict(passed=True,expected=background,matched_paths=[light['path'] for light in matches])
 material=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(table)).ComputeBoundMaterial()[0]
 assert material,'Source table has no bound material'
 record['actual_table_material']=dict(path=str(material.GetPath()),asset_attributes=[dict(path=str(a.GetPath()),value=str(a.Get())) for p in Usd.PrimRange(material.GetPrim()) for a in p.GetAttributes() if isinstance(a.Get(),Sdf.AssetPath)])
 if case.startswith('clean/'):
  if source_appearance is None:
   from source_appearance import clean_table_appearance
   source_appearance=clean_table_appearance(case)
  expected=source_appearance
  shaders=[UsdShade.Shader(p) for p in Usd.PrimRange(material.GetPrim()) if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get()=='UsdPreviewSurface']
  assert len(shaders)==1,'Source requires a bound pure-color PreviewSurface, not the underlying layout MDL'
  diffuse=shaders[0].GetInput('diffuseColor');actual=list(diffuse.Get())
  assert not diffuse.HasConnectedSource(),'Unexpected texture overrides the source clean color'
  assert np.allclose(actual,expected['color_rgb'],rtol=0,atol=1e-7),(actual,expected)
  record['effective_table_appearance']=dict(passed=True,source=expected,material_path=str(material.GetPath()),shader_id='UsdPreviewSurface',diffuse_color_rgb=actual,diffuse_texture_connected=False)
 record.update(passed=True,lights=lights)
 (out/'source_scene_readback.json').write_text(json.dumps(record,indent=2))
 return record
