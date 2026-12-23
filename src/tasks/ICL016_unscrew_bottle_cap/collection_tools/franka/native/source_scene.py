import json,hashlib,numpy as np
from pathlib import Path

def apply_source_lighting(env,row,out):
 if row['split']=='hard':
  from core.common.franka.collection_tools.source_hard import replay_source_hard
  return replay_source_hard(env,row,out)
 from pxr import UsdLux
 stage=env.scene_manager.stage
 material_mapping={'source':'current shared Franka camera stand','changes':[]}
 # Clean uses the unmodified native source room plus the same HDR background.
 lights=[]
 for p in stage.Traverse():
  if not p.HasAPI(UsdLux.LightAPI):continue
  a=UsdLux.LightAPI(p)
  record=dict(path=str(p.GetPath()),type=p.GetTypeName(),intensity=a.GetIntensityAttr().Get(),exposure=a.GetExposureAttr().Get(),color=list(a.GetColorAttr().Get()))
  if p.IsA(UsdLux.DomeLight):
   value=UsdLux.DomeLight(p).GetTextureFileAttr().Get();texture=Path(value.resolvedPath or value.path);assert texture.is_file(),str(texture);assert texture.name==row['layout']['Background']['category_name'];record.update(texture=str(texture),sha256=hashlib.sha256(texture.read_bytes()).hexdigest())
  lights.append(record)
 d=dict(lights=lights,stand_material_mapping=material_mapping,source='current NAS ICL016 native clean scene',passed=True)
 (out/'lighting_used.json').write_text(json.dumps(d,indent=2));return d

def audit_live_scene(env,row,layout,common,out):
 table=env.scene_manager._tables[0];p,q=table.get_local_pose();scale=table.get_local_scale()
 def arr(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
 expected=layout['Table'];assert np.allclose(arr(p),expected['default_pos'],atol=1e-5);assert np.allclose(arr(scale),expected['scale'],atol=1e-5)
 from pxr import Usd,UsdPhysics
 stage=env.scene_manager.stage;root=stage.GetPrimAtPath('/World/envs/env_0/rigid');bodies=[str(p.GetPath())for p in Usd.PrimRange(root)if p.HasAPI(UsdPhysics.RigidBodyAPI)];assert len(bodies)==2, bodies
 d=dict(passed=True,table=expected,active_scene_count=1,task_rigid_bodies=bodies,hardware_sha256=common['_sha256'],physics_dt_s=env.dt)
 (out/'scene_validation.json').write_text(json.dumps(d,indent=2));return d
