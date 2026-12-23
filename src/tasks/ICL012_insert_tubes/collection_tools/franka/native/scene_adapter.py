"""Apply frozen source visuals; never resample a source experiment."""
import copy,hashlib,json
from pathlib import Path
import numpy as np
from pxr import Gf,Sdf,Usd,UsdGeom,UsdShade,UsdLux,UsdPhysics
from shared_runtime.official_environment import apply_table_color

def _hash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _asset_receipt(c,asset):
 manifest=json.loads((c.TASK/'assets/shared/manifest.json').read_text())
 rows={str(c.TASK/'assets/shared'/row['runtime_path']):row for row in manifest['files']}
 record=rows[asset['resolved_path']];actual_hash=_hash(asset['resolved_path'])
 assert record['source_sha256']==asset['sha256'] and actual_hash==record['runtime_sha256'],('Localized asset source/runtime hash mismatch',asset['id'])
 return {'source_sha256':record['source_sha256'],'runtime_sha256':actual_hash,'runtime_matches_prepared_manifest':True}

def _native_lights(c):
 if not hasattr(c.env,'_icl012_native_lights'):
  c.env._icl012_native_lights={str(p.GetPath()):{'active':p.IsActive(),'intensity':UsdLux.LightAPI(p).GetIntensityAttr().Get(),'exposure':UsdLux.LightAPI(p).GetExposureAttr().Get(),'color':list(UsdLux.LightAPI(p).GetColorAttr().Get())} for p in c.stage.Traverse() if p.HasAPI(UsdLux.LightAPI)}
 return c.env._icl012_native_lights

def apply_source_visuals(c,effective):
 table=c.env.scene_manager._tables[0];native=_native_lights(c)
 # Remove only our previous visual-only distractors, never actors or robots.
 if c.stage.GetPrimAtPath('/World/SharedHardDistractors'):c.stage.RemovePrim('/World/SharedHardDistractors')
 if c.stage.GetPrimAtPath('/World/SharedHardICL053Light'):c.stage.RemovePrim('/World/SharedHardICL053Light')
 for path,base in native.items():
  prim=c.stage.GetPrimAtPath(path);prim.SetActive(base['active']);light=UsdLux.LightAPI(prim)
  light.CreateIntensityAttr(base['intensity']);light.CreateExposureAttr(base['exposure']);light.CreateColorAttr(Gf.Vec3f(*base['color']))
 if effective['case'].startswith('clean/'):
  apply_table_color(c.stage,table.prim_path,effective['source_table_color_rgb'],table_object=table)
  return
 hard=copy.deepcopy(effective['runtime_hard_scene'])
 from shared_runtime.table_appearance import apply_table_appearance
 appearance=apply_table_appearance(c.stage,table.prim_path,hard['table'],c.RUNTIME,texture_path=effective.get('runtime_table_texture'))
 for spec in hard['lighting']:
  assert spec['type']=='dome'
  for row in spec.get('disabled_native_lights',[]):
   prim=c.stage.GetPrimAtPath(row['prim_path']);assert prim and prim.IsA(UsdLux.DomeLight)
   UsdLux.LightAPI(prim).CreateIntensityAttr(0.);prim.SetActive(False)
  for row in spec.get('preserved_native_lights',[]):
   prim=c.stage.GetPrimAtPath(row['prim_path']);assert prim and prim.HasAPI(UsdLux.LightAPI)
   light=UsdLux.LightAPI(prim);assert np.allclose(light.GetColorAttr().Get(),row['color_rgb']) and np.isclose(light.GetIntensityAttr().Get(),row['intensity']) and np.isclose(light.GetExposureAttr().Get(),row['exposure_ev'])
  light=UsdLux.DomeLight.Define(c.stage,spec['prim_path'])
  light.CreateIntensityAttr(spec['actual_intensity']);light.CreateExposureAttr(spec['actual_exposure_ev']);light.CreateColorAttr(Gf.Vec3f(*spec['actual_color_rgb']));light.CreateEnableColorTemperatureAttr(spec.get('actual_enable_color_temperature',False))
  texture=effective['asset_bindings'][spec['texture']];assert _hash(texture)==spec['texture_sha256']
  light.CreateTextureFileAttr(Sdf.AssetPath(texture))
 UsdGeom.Xform.Define(c.stage,'/World/SharedHardDistractors')
 for index,item in enumerate(hard['distractors']):
  asset=item['asset'];assert asset['kind']=='usd';_asset_receipt(c,asset)
  path=item['prim_path'];assert path.startswith('/World/SharedHardDistractors/')
  root=UsdGeom.Xform.Define(c.stage,path);root.AddTranslateOp().Set(Gf.Vec3d(*item['position_xyz_m']));root.AddRotateZOp().Set(float(item['yaw_deg']));root.AddScaleOp().Set(Gf.Vec3f(*([item['scale']]*3)))
  child=c.stage.DefinePrim(path+'/Asset','Xform');assert child.GetReferences().AddReference(asset['resolved_path'])
  deps=asset.get('local_dependencies',{})
  for relative,local in deps.items():assert _hash(local)==asset['dependencies'][relative]
  for prim in Usd.PrimRange(child):
   assert not prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(UsdPhysics.CollisionAPI),'Source distractor must remain visual only'
   for attr in prim.GetAttributes():
    if attr.GetTypeName()!=Sdf.ValueTypeNames.Asset:continue
    value=attr.Get()
    if not value or not value.path:continue
    matches=[local for relative,local in deps.items() if Path(relative).name==Path(value.path).name]
    if matches:
     assert len(set(matches))==1;attr.Set(Sdf.AssetPath(matches[0]))
    else:assert value.resolvedPath and str(Path(value.resolvedPath).resolve()) in {str(Path(local).resolve()) for local in deps.values()},('Unregistered source distractor dependency',value.path)
 # Replacing visual-only data does not reset physics; cross one normal physics
 # boundary before any next layout pose mutation / rendering, then health check.
 import torch
 c.env.sim_step(render=False);torch.cuda.synchronize();c.health()

def readback(c,effective):
 table=c.env.scene_manager._tables[0];prim=c.stage.GetPrimAtPath(table.prim_path)
 material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial();surface=material.ComputeSurfaceSource()[0]
 diffuse=surface.GetInput('diffuseColor');tex=material.GetPrim().GetPath().AppendChild('Texture')
 texture=c.stage.GetPrimAtPath(tex);texture_file=UsdShade.Shader(texture).GetInput('file').Get() if texture and diffuse.HasConnectedSource() else None
 result={'bound_table_material':str(material.GetPath()),'table_diffuse':list(diffuse.Get()) if diffuse.Get() is not None else None,'table_roughness':surface.GetInput('roughness').Get(),'table_texture_path':texture_file.path if texture_file else None,'table_texture_sha256':_hash(texture_file.resolvedPath or texture_file.path) if texture_file else None,'distractors':[],'lights':[]}
 for p in c.stage.TraverseAll():
  if p.HasAPI(UsdLux.LightAPI):
   light=UsdLux.LightAPI(p);tex=light.GetPrim().GetAttribute('inputs:texture:file').Get()
   result['lights'].append({'path':str(p.GetPath()),'type':p.GetTypeName(),'active':p.IsActive(),'intensity':light.GetIntensityAttr().Get(),'exposure':light.GetExposureAttr().Get(),'color':list(light.GetColorAttr().Get()),'texture_sha256':_hash(tex.resolvedPath or tex.path) if tex and Path(tex.resolvedPath or tex.path).is_file() else None})
 if effective['case'].startswith('hard/'):
  from shared_runtime.hard_scene_usd import world_bounds
  for item in effective['runtime_hard_scene']['distractors']:
   path=item['prim_path'];p=c.stage.GetPrimAtPath(path);assert p
   low,high=world_bounds(c.stage,path)
   result['distractors'].append({'path':path,'asset_sha256':_asset_receipt(c,item['asset'])['source_sha256'],'runtime_asset_receipt':_asset_receipt(c,item['asset']),'world_matrix':np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T.tolist(),'bounds':[low.tolist(),high.tolist()],'physics_api_count':sum(q.HasAPI(UsdPhysics.RigidBodyAPI) or q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(p))})
 return result
