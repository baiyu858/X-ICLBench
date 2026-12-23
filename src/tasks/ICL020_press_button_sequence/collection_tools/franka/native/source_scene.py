"""Preserve exact source table and complete source light policy, with stage readback."""
import json,copy,hashlib
from pathlib import Path
def write(p,d):p.write_text(json.dumps(d,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n')
def light_records(stage):
 from pxr import UsdLux,UsdGeom
 cache=UsdGeom.XformCache();out=[]
 for p in stage.Traverse():
  if not p.HasAPI(UsdLux.LightAPI):continue
  a=UsdLux.LightAPI(p)
  out.append(dict(path=str(p.GetPath()),type=p.GetTypeName(),intensity=float(a.GetIntensityAttr().Get() or 0),exposure=float(a.GetExposureAttr().Get() or 0),color=list(a.GetColorAttr().Get()),temperature_enabled=bool(a.GetEnableColorTemperatureAttr().Get()),transform=[list(r) for r in cache.GetLocalToWorldTransform(p)]))
 return out
def apply_source_scene(env,row,out):
 if row['split']=='hard':
  from core.common.franka.collection_tools.source_hard import replay_source_hard
  return replay_source_hard(env,row,out)
 from pxr import UsdLux,Gf,Sdf
 stage=env.scene_manager.stage;record=dict(source=row['source_episode'])
 if row['split']=='hard':
  # Reuse the verified cloth/clutter adapter while suppressing its Franka light override.
  import replay_hard
  previous=replay_hard.apply_shared_lighting
  replay_hard.apply_shared_lighting=lambda *a,**k:dict(policy='preserve_source_lights')
  try:record['hard']=replay_hard.replay_hard(env,row,out)
  finally:replay_hard.apply_shared_lighting=previous
  source=json.loads((Path(row['source_evidence'])/'hard_scene.json').read_text())
  for light in source['lighting']:
   assert light['type']=='dome' and light['policy_version']=='icl053_dome1000_preserve_room_v3',light
   for disabled in light.get('disabled_native_lights',[]):
    prim=stage.GetPrimAtPath(disabled['prim_path']);assert prim
    UsdLux.LightAPI(prim).CreateIntensityAttr(0.)
   dome=UsdLux.DomeLight.Define(stage,light['prim_path']);a=UsdLux.LightAPI(dome.GetPrim())
   a.CreateIntensityAttr(float(light['actual_intensity']));a.CreateExposureAttr(float(light['actual_exposure_ev']));a.CreateColorAttr(Gf.Vec3f(*light['actual_color_rgb']));a.CreateEnableColorTemperatureAttr(bool(light['actual_enable_color_temperature']))
   hdr=Path('/autodl-fs/data/kangning/icl020_franka_150_20261116/asset_registry/Background/brown_photostudio_02_4k.hdr').resolve()
   assert hashlib.sha256(hdr.read_bytes()).hexdigest()==light['texture_sha256']
   dome.CreateTextureFileAttr(Sdf.AssetPath(str(hdr)))
   rooms=[p for p in stage.Traverse() if p.IsA(UsdLux.RectLight) and '/Rooms/' in str(p.GetPath())]
   assert len(rooms)==len(light['preserved_native_lights'])==1
   expected=light['preserved_native_lights'][0];api=UsdLux.LightAPI(rooms[0])
   assert abs(float(api.GetIntensityAttr().Get())-expected['intensity'])<1e-5
   assert list(api.GetColorAttr().Get())==expected['color_rgb']
  record['source_lighting']=source['lighting']
 record['actual_lights']=light_records(stage);record['passed']=True
 write(out/'source_scene_validation.json',record);write(out/'lighting_used.json',record)
 return record
def verify_stage(env,row,layout,out):
 import numpy as np
 from pxr import UsdGeom,Usd
 table=env.scene_manager._tables[0];actual=table.instance_config if hasattr(table,'instance_config') else {}
 # LayoutManager creates exact scale/pose from the effective source configuration.
 manager=env.scene_manager.layout_manager
 source_table=row['selected_layout']['Table'];expected=layout['Table']
 errors=[];objects=env.scene_manager.get_objects(env_ids=[0],object_type='articulation').values()
 for o in objects:
  label=str(o.instance_config['label']);target=next(x for x in layout['Articulation']['SpringButton'] if x['label']==label)
  name=manager.get_instance_name(label=label,env_idx=0);p,q=manager.get_instance_pose(inst_name=name,env_idx=0)
  err=float(np.linalg.norm(np.asarray(p)-target['default_pos']));assert err<.003,(label,p,target)
  assert int(o.instance_config['category_idx'])==int(target['category_idx'])
  errors.append(dict(label=label,position_error_m=err,actual_position=list(p),actual_quaternion=list(q),source_asset_sha256=row['asset_sha256'][label]))
 # Full table world bounds include native scaled geometry, so save explicit stage transform.
 prim=env.scene_manager.stage.GetPrimAtPath(table.prim_path)
 assert np.allclose(table.scale,expected['scale']) and np.allclose(table.position,expected['default_pos'])
 record=dict(passed=True,table_source=source_table,table_expected=expected,table_measured_scale=list(table.scale),table_measured_position=list(table.position),table_actual_config=actual,table_prim=table.prim_path,table_stage_matrix=[list(r) for r in UsdGeom.XformCache().GetLocalToWorldTransform(prim)],buttons=errors,active_scene_count=1)
 write(out/'stage_validation.json',record);return record
