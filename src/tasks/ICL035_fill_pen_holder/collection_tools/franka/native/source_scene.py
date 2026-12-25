"""Source-specific scene appearance and live readback; no shared config edits."""
import copy,hashlib,json
from pathlib import Path
import numpy as np
def apply_source_lighting(env,row,out):
 if row['split']=='hard':
  from core.common.franka.collection_tools.source_hard import replay_source_hard
  return replay_source_hard(env,row,out)
 from pxr import Gf,Sdf,UsdGeom,UsdLux
 stage=env.scene_manager.stage
 if stage.GetPrimAtPath('/World/SharedHardICL053Light'):stage.RemovePrim('/World/SharedHardICL053Light')
 rects=[p for p in stage.Traverse() if p.IsA(UsdLux.RectLight) and '/Rooms/' in str(p.GetPath())]
 assert len(rects)==1
 native=UsdLux.LightAPI(rects[0]);native.CreateIntensityAttr(15000.);native.CreateExposureAttr(1.);native.CreateColorAttr(Gf.Vec3f(1,1,1));native.CreateEnableColorTemperatureAttr(False)
 background=UsdLux.LightAPI(stage.GetPrimAtPath('/World/background'));background.CreateIntensityAttr(1000.);background.CreateColorAttr(Gf.Vec3f(1,1,1));background.CreateExposureAttr(0.);background.CreateEnableColorTemperatureAttr(False)
 if row['split']=='hard':
  source=row['hard_scene']['lighting'];assert len(source)==1;spec=source[0]
  for preserved in spec.get('preserved_native_lights',[]):
   prim=stage.GetPrimAtPath(preserved['prim_path']);assert prim
   api=UsdLux.LightAPI(prim);api.CreateIntensityAttr(float(preserved['intensity']));api.CreateExposureAttr(float(preserved['exposure_ev']));api.CreateColorAttr(Gf.Vec3f(*preserved['color_rgb']))
  for disabled in spec.get('disabled_native_lights',[]):
   prim=stage.GetPrimAtPath(disabled['prim_path']);assert prim;UsdLux.LightAPI(prim).CreateIntensityAttr(0.)
  dome=UsdLux.DomeLight.Define(stage,spec['prim_path']);api=UsdLux.LightAPI(dome.GetPrim())
  texture=Path(spec['texture']);assert texture.is_file() and hashlib.sha256(texture.read_bytes()).hexdigest()==spec['texture_sha256']
  dome.CreateTextureFileAttr(Sdf.AssetPath(str(texture)))
  api.CreateIntensityAttr(float(spec['actual_intensity']));api.CreateExposureAttr(float(spec['actual_exposure_ev']));api.CreateColorAttr(Gf.Vec3f(*spec['actual_color_rgb']));api.CreateEnableColorTemperatureAttr(bool(spec['actual_enable_color_temperature']))
 records=[];cache=UsdGeom.XformCache()
 for p in stage.Traverse():
  if not p.HasAPI(UsdLux.LightAPI):continue
  api=UsdLux.LightAPI(p);intensity=float(api.GetIntensityAttr().Get() or 0.)
  records.append({'path':str(p.GetPath()),'type':p.GetTypeName(),'intensity':intensity,'exposure':float(api.GetExposureAttr().Get() or 0.),'color':list(api.GetColorAttr().Get()),'temperature_enabled':bool(api.GetEnableColorTemperatureAttr().Get()),'transform':[list(v) for v in cache.GetLocalToWorldTransform(p)]})
 record={'source':copy.deepcopy((row.get('hard_scene') or {}).get('lighting')),'lights':records,'policy':'X5 source lighting; canonical Franka camera and robot settings retained','passed':True}
 (out/'lighting_used.json').write_text(json.dumps(record,indent=2));return record
def audit_live_scene(env,row,layout,common,out):
 from pxr import UsdGeom
 table=env.scene_manager._tables[0];pos,ori=table.get_local_pose()
 def array(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
 pos=array(pos);ori=array(ori);scale=array(table.get_local_scale())
 expected=row['layout']['Table'];assert np.allclose(pos,expected['default_pos'],atol=1e-5),(pos,expected)
 assert np.allclose(scale,expected['scale'],atol=1e-5),(scale,expected)
 assert abs(float(np.dot(ori,expected['default_ori'])))>1-1e-6
 assert layout['Table']==expected
 report={'passed':True,'source_table':expected,'actual_table':{'position':pos.tolist(),'quaternion_wxyz':ori.tolist(),'scale':scale.tolist()},'active_scene_count':1,'physics_dt_s':env.dt,'canonical_hardware_sha256':common['_sha256'],'source_specific_table_override':True}
 (out/'scene_validation.json').write_text(json.dumps(report,indent=2));return report
