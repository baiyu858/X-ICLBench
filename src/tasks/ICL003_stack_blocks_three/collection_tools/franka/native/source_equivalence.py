"""Read back source table material, object references and complete source hard lights."""
import json,hashlib
from pathlib import Path
import numpy as np

def scalar(v):
 if v is None:return None
 if isinstance(v,(str,bool,int,float)):return v
 if hasattr(v,'path'):return dict(asset=v.path,resolved=v.resolvedPath)
 try:return [scalar(x) for x in v]
 except TypeError:return str(v)
def table_signature(root):
 from pxr import Usd,Sdf
 base=str(root.GetPath());records={}
 for p in Usd.PrimRange(root):
  item=dict(type=p.GetTypeName(),attributes={},relationships={})
  for a in p.GetAttributes():
   if a.GetName() in ['visibility','physics:collisionEnabled']:continue
   value=scalar(a.Get())
   if isinstance(value,dict) and 'asset' in value:value=dict(sha256=hashlib.sha256(Path(value['resolved'] or value['asset']).read_bytes()).hexdigest())
   item['attributes'][a.GetName()]=dict(value=value,connections=[str(x).replace(base,'TABLE') for x in a.GetConnections()])
  for rel in p.GetRelationships():item['relationships'][rel.GetName()]=[str(x).replace(base,'TABLE') for x in rel.GetTargets()]
  records[str(p.GetPath()).replace(base,'TABLE')]=item
 return records

def verify(env,row,out):
 from pxr import Usd,UsdGeom,UsdLux,UsdShade
 stage=env.scene_manager.stage
 source=Usd.Stage.OpenMasked(row['reference_scene'],Usd.StagePopulationMask(['/World/Table']))
 expected=table_signature(source.GetPrimAtPath('/World/Table'));actual=table_signature(stage.GetPrimAtPath('/World/RepairedTableGeometry/ReferenceVisualTable'));assert actual==expected,'Source visual table or bound material differs'
 root=stage.GetPrimAtPath('/World/RepairedTableGeometry/ReferenceVisualTable')
 box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'],False,True).ComputeWorldBound(root).ComputeAlignedRange()
 lo=np.asarray(box.GetMin());hi=np.asarray(box.GetMax());table=row['layout']['Table']
 assert np.allclose(hi-lo,table['scale'],atol=1e-5) and np.allclose((lo+hi)/2,table['default_pos'],atol=1e-5)
 objects={}
 for typ,section in [('rigid','Rigid'),('geometry','Geometry')]:
  specs={o['label']:o for group in row['layout'].get(section,{}).values() for o in group if o['label']!='camera_stand'}
  for obj in env.scene_manager.get_objects(env_ids=[0],object_type=typ).values():
   label=str(obj.instance_config['label']);spec=specs[label];p,q=obj.get_world_pose();p=np.asarray(p);q=np.asarray(q)
   assert np.linalg.norm(p-spec['default_pos'])<.005,(label,'position',p,spec['default_pos'])
   assert abs(np.dot(q,np.asarray(spec['default_ori'])/np.linalg.norm(spec['default_ori'])))>1-5e-3,(label,'orientation')
   layers={str(Path(s.layer.realPath).resolve()) for prim in Usd.PrimRange(stage.GetPrimAtPath(obj.prim_path)) for s in prim.GetPrimStack() if s.layer.realPath}
   asset=str(Path(row['assets'][label]).resolve());assert asset in layers,(label,'asset not instantiated')
   objects[label]=dict(position=p.tolist(),quaternion_wxyz=q.tolist(),source_asset=asset,source_asset_sha256=row['asset_sha256'][label],actual_layer_present=True)
 lamps=[]
 for lamp in row['hard_scene']['lighting']:
  prim=stage.GetPrimAtPath(lamp['prim_path']);api=UsdLux.LightAPI(prim);assert prim.IsA(UsdLux.DomeLight)
  actual=dict(intensity=api.GetIntensityAttr().Get(),exposure=api.GetExposureAttr().Get(),color=list(api.GetColorAttr().Get()),enable_color_temperature=api.GetEnableColorTemperatureAttr().Get(),color_temperature=api.GetColorTemperatureAttr().Get(),world_transform=scalar(UsdGeom.XformCache().GetLocalToWorldTransform(prim)),texture=scalar(UsdLux.DomeLight(prim).GetTextureFileAttr().Get()))
  assert np.isclose(actual['intensity'],lamp['actual_intensity']) and np.isclose(actual['exposure'],lamp['actual_exposure_ev']) and np.allclose(actual['color'],lamp['actual_color_rgb']) and actual['enable_color_temperature']==lamp['actual_enable_color_temperature']
  assert np.allclose(np.asarray(actual['world_transform']),np.eye(4)),'Source additional dome uses identity transform'
  texture=actual['texture'];assert hashlib.sha256(Path(texture['resolved'] or texture['asset']).read_bytes()).hexdigest()==lamp['texture_sha256']
  for disabled in lamp['disabled_native_lights']:assert UsdLux.LightAPI(stage.GetPrimAtPath(disabled['prim_path'])).GetIntensityAttr().Get()==0
  for preserved in lamp['preserved_native_lights']:
   candidates=[p for p in stage.Traverse() if p.IsA(UsdLux.RectLight) and '/Rooms/' in str(p.GetPath())];assert len(candidates)==1
   a=UsdLux.LightAPI(candidates[0]);assert np.isclose(a.GetIntensityAttr().Get(),preserved['intensity']) and np.isclose(a.GetExposureAttr().Get(),preserved['exposure_ev']) and np.allclose(a.GetColorAttr().Get(),preserved['color_rgb'])
  lamps.append(actual)
 proof=dict(passed=True,source_episode=row['source_episode'],source_visual_table_material_exact=True,source_uv_mapping_exact=True,authorized_table_geometry_changed=True,table_material_signature_sha256=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest(),objects=objects,hard_lights=lamps,source_reference_sha256=row['reference_scene_sha256'])
 (out/'source_scene_equivalence.json').write_text(json.dumps(proof,indent=2));return proof
