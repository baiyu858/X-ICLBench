"""Replay saved hard table texture, original light inputs and exact distractors."""
import copy,hashlib,json
from pathlib import Path
import numpy as np
T=Path(__file__).resolve().parents[1]
def apply(env,row,out):
 from pxr import Usd,UsdGeom,UsdShade,UsdLux,Gf
 from shared_runtime.hard_scene_usd import spawn_distractor,world_bounds
 from shared_runtime.table_appearance import apply_table_appearance
 stage=env.scene_manager.stage;hard=copy.deepcopy(row['hard_scene']);bindings=json.loads((T/'reports/hard_asset_migration.json').read_text())['records'];bysha={x['sha256']:x for x in bindings};distractors=[]
 for saved in hard['distractors']:
  item=copy.deepcopy(saved);a=item['asset'];rec=bysha[a['sha256']];a['resolved_path']=rec['runtime_path'];a['catalog_directory']=str(Path(rec['runtime_path']).parents[len(Path(a['path']).parts)-1])
  assert hashlib.sha256(Path(rec['runtime_path']).read_bytes()).hexdigest()==a['sha256']
  spawn_distractor(stage,item);lo,hi=world_bounds(stage,item['prim_path'])
  assert np.allclose(np.asarray([lo,hi]),saved['actual_bounds_world_m'],atol=.0005),(a['id'],'actual visible bounds differ')
  distractors.append(dict(id=a['id'],source_sha256=a['sha256'],runtime=rec['runtime_path'],actual_bounds_world_m=[lo.tolist(),hi.tolist()]))
 appearance=hard['table'];texture=None
 if appearance.get('texture_file'):
  texrec=next(x for x in json.loads((T/'reports/table_texture_migration.json').read_text())['records'] if x['path']==row['source_relative']+'/'+appearance['texture_file']);texture=texrec['runtime_path'];assert hashlib.sha256(Path(texture).read_bytes()).hexdigest()==texrec['sha256']
 result=apply_table_appearance(stage,env.scene_manager._tables[0].prim_path,appearance,out,texture_path=texture)
 lights=[]
 for saved in hard['lighting']:
  prim=stage.GetPrimAtPath(saved['prim_path'])
  if not prim and '/Rooms/' in saved['prim_path']:
   candidates=[p for p in stage.Traverse() if p.IsA(UsdLux.RectLight) and '/Rooms/' in str(p.GetPath())];assert len(candidates)==1;prim=candidates[0]
  assert prim and prim.HasAPI(UsdLux.LightAPI),saved['prim_path'];api=UsdLux.LightAPI(prim)
  api.CreateIntensityAttr(float(saved['actual_intensity']));api.CreateExposureAttr(float(saved['actual_exposure_ev']));api.CreateColorAttr(Gf.Vec3f(*saved['actual_color_rgb']));api.CreateEnableColorTemperatureAttr(bool(saved['actual_enable_color_temperature']));api.CreateColorTemperatureAttr(float(saved['base_temperature_k']))
  actual=dict(path=str(prim.GetPath()),intensity=api.GetIntensityAttr().Get(),exposure=api.GetExposureAttr().Get(),color=list(api.GetColorAttr().Get()),enable_color_temperature=api.GetEnableColorTemperatureAttr().Get(),local_transform=[list(x) for x in UsdGeom.Xformable(prim).GetLocalTransformation()])
  assert np.allclose(np.asarray(actual['local_transform']),saved['base_local_transform_row_major'],atol=1e-5)
  assert np.isclose(actual['intensity'],saved['actual_intensity']) and np.isclose(actual['exposure'],saved['actual_exposure_ev']) and np.allclose(actual['color'],saved['actual_color_rgb'])
  lights.append(actual)
 proof=dict(passed=True,source_episode=row['source_episode'],table=result,texture_runtime=texture,distractors=distractors,lights=lights)
 (out/'hard_scene_readback.json').write_text(json.dumps(proof,indent=2));return proof
