import json,math
from pathlib import Path

def snapshot(env,output):
 from pxr import UsdLux,UsdGeom,Usd
 import carb.settings
 def value(v):
  if v is None or isinstance(v,(str,int,float,bool)):return v
  if hasattr(v,'path'):return v.path
  try:return [value(x) for x in v]
  except TypeError:return str(v)
 lights=[];cameras=[];stage=env.scene_manager.stage
 for p in stage.Traverse():
  if p.HasAPI(UsdLux.LightAPI):
   api=UsdLux.LightAPI(p);r={'path':str(p.GetPath()),'type':p.GetTypeName(),'active':p.IsActive(),'visibility':str(UsdGeom.Imageable(p).ComputeVisibility())}
   for key,getter in [('intensity',api.GetIntensityAttr),('color_rgb',api.GetColorAttr),('exposure',api.GetExposureAttr),('normalize',api.GetNormalizeAttr),('enable_color_temperature',api.GetEnableColorTemperatureAttr),('color_temperature_k',api.GetColorTemperatureAttr)]:r[key]=value(getter().Get())
   for attr in ('inputs:texture:file','inputs:texture:format','inputs:width','inputs:height','inputs:radius','inputs:angle','inputs:diffuse','inputs:specular'):
    a=p.GetAttribute(attr)
    if a:r[attr]=value(a.Get())
   r['world_matrix_row_major']=value(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
   if r['intensity'] is not None:r['intensity_times_exposure']=r['intensity']*2**(r['exposure'] or 0)
   lights.append(r)
  if p.IsA(UsdGeom.Camera):
   r={'path':str(p.GetPath())}
   for name in ('exposure','shutter:open','shutter:close','fStop','focusDistance','focalLength'):
    a=p.GetAttribute(name);r[name]=value(a.Get()) if a else None
   cameras.append(r)
 settings=carb.settings.get_settings();paths=['/rtx/rendermode','/rtx/post/tonemap/op','/rtx/post/tonemap/filmIso','/rtx/post/tonemap/cameraShutter','/rtx/post/tonemap/fNumber','/rtx/post/tonemap/cm2Factor','/rtx/post/tonemap/exposureMode','/rtx/post/tonemap/exposureTime','/rtx/post/tonemap/exposureKey','/rtx/post/tonemap/whiteScale','/rtx/post/histogram/enabled','/rtx/post/histogram/tau','/rtx/post/histogram/whiteScale','/rtx/post/histogram/minEV','/rtx/post/histogram/maxEV','/rtx/post/aa/exposureMultiplier','/omni/replicator/RTSubframes']
 report={'scope':'read-only runtime replay of exact demo hardware snapshot and layout; no lighting/exposure writes','lights':lights,'cameras':cameras,'renderer_settings':{p:value(settings.get(p)) for p in paths},'missing_setting_note':'null means no value returned for this setting path; not proof of a disabled feature'}
 Path(output,'lighting_audit.json').write_text(json.dumps(report,indent=2)+'\n');return report
