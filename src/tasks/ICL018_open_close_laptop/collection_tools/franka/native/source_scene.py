import json,hashlib,numpy as np
from pathlib import Path
def remove_stale_native_fixtures(env,out):
 stage=env.scene_manager.stage;removed=[];active={}
 for label,obj in [('room',env.scene_manager._rooms[0]),('table',env.scene_manager._tables[0])]:
  if obj is None:continue
  path=str(obj.prim_path);prim=stage.GetPrimAtPath(path);active[label]=path
  assert path.startswith('/World/envs/env_0/')and prim.IsValid()
  prefix=prim.GetName().rsplit('_',1)[0]
  for other in list(prim.GetParent().GetChildren()):
   if str(other.GetPath())==path or not other.GetName().startswith(prefix+'_'):continue
   removed.append(str(other.GetPath()));stage.RemovePrim(other.GetPath())
 evidence=dict(active=active,removed_stale_fixture_prims=removed,scope='task-private native stage only; retain current source room/table untouched')
 (out/'scene_reset_fixture_cleanup.json').write_text(json.dumps(evidence,indent=2))
 return evidence

def apply_source_lighting(env,row,out):
 from pxr import UsdLux
 cleanup=remove_stale_native_fixtures(env,out)
 mapping={'source':'current shared Franka camera stand','changes':[]}
 if row['split']=='hard':
  from core.common.franka.collection_tools.source_hard import replay_source_hard
  return replay_source_hard(env,row,out)
 lights=[]
 for p in env.scene_manager.stage.Traverse():
  if not p.HasAPI(UsdLux.LightAPI):continue
  a=UsdLux.LightAPI(p);r=dict(path=str(p.GetPath()),type=p.GetTypeName(),intensity=a.GetIntensityAttr().Get(),exposure=a.GetExposureAttr().Get(),color=list(a.GetColorAttr().Get()))
  if p.IsA(UsdLux.DomeLight):
   v=UsdLux.DomeLight(p).GetTextureFileAttr().Get();q=Path(v.resolvedPath or v.path);r.update(texture=str(q),sha256=hashlib.sha256(q.read_bytes()).hexdigest());assert r['sha256']=='368251c254a47dc7aaf532a515c0bd9ad3708ce5a3c5bb520b1628bcb9a37bc0'
  lights.append(r)
 assert len(lights)==2,('Native clean requires one room light and one source dome',lights)
 d=dict(lights=lights,stand_material_mapping=mapping,fixture_cleanup=cleanup,source=row['source_episode']);(out/'lighting_used.json').write_text(json.dumps(d,indent=2));return d
def audit_live_scene(env,row,layout,common,out):
 def arr(v):return v.detach().cpu().numpy()if hasattr(v,'detach')else np.asarray(v)
 table=env.scene_manager._tables[0];p,q=table.get_local_pose();scale=table.get_local_scale();assert np.allclose(arr(p),layout['Table']['default_pos'],atol=1e-5);assert np.allclose(arr(scale),layout['Table']['scale'],atol=1e-5)
 objects=env.scene_manager.get_objects(env_ids=[0],object_type='articulation');assert len(objects)==1;assert abs(env.dt-.004)<1e-10
 d=dict(table=layout['Table'],source=row['source_episode'],active_scene_count=1,hardware_sha256=common['_sha256'],physics_dt_s=env.dt,passed=True);(out/'scene_validation.json').write_text(json.dumps(d,indent=2));return d
