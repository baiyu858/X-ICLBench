"""Replay the actual X5 source's authored desktop, clutter and illumination."""
import json,re,hashlib
from pathlib import Path
import numpy as np


def apply(env, row, out, cache, common, asset_root, effective_table):
 from pxr import Sdf,Usd,UsdGeom,UsdShade
 repository_src=Path(__file__).resolve().parents[6]
 source=Path(row['source_hard_scene']).parent
 stage=env.scene_manager.stage
 for name,key in [('hard_scene.json','hard_scene_sha256'),('hard_scene_overrides.usda','hard_overrides_sha256')]:
  if hashlib.sha256((source/name).read_bytes()).hexdigest()!=row[key]:
   raise ValueError('Hard scene input changed: '+name)
 session=stage.GetSessionLayer();previous=cache.get('hard_layer')
 if previous:session.subLayerPaths=[x for x in session.subLayerPaths if x!=previous.identifier]
 h=json.loads((source/'hard_scene.json').read_text());raw=(source/'hard_scene_overrides.usda').read_text();references={}
 expected=row['hard_asset_sha256']
 def localize(match):
  old=match.group(1)
  if old.endswith('table_texture.png'):
   key='table_texture.png';new=source/key
  elif old.endswith('/Assets/Background/brown_photostudio_02_4k.hdr'):
   key='Background/brown_photostudio_02_4k.hdr';new=asset_root/key
  elif '/unified/' in old:
   key=old.split('/unified/',1)[1]
   new=repository_src/'assets/shared/distractors/unified'/key
  else:
   raise ValueError('Unmapped source asset '+old)
  if hashlib.sha256(new.read_bytes()).hexdigest()!=expected[key]:
   raise ValueError('Hard appearance asset changed: '+str(new))
  references[old]=str(new)
  return '@'+str(new)+'@'
 raw=re.sub(r'@([^@]+)@',localize,raw)
 oldtable=h['applied_table']['table_path'];actualtable=str(env.scene_manager._tables[0].prim_path)
 raw=raw.replace(oldtable,actualtable).replace('over "'+oldtable.rsplit('/',1)[-1]+'"','over "'+actualtable.rsplit('/',1)[-1]+'"')
 layer=Sdf.Layer.CreateAnonymous('ICL061_source_hard.usda');assert layer.ImportFromString(raw)
 layer.Export(str(out/'source_hard_overrides_localized.usda'));session.subLayerPaths.insert(0,layer.identifier);cache['hard_layer']=layer
 from core.common.hard_scene_usd import exact_visible_bounds, world_bounds
 items=[]
 for item in h['distractors']:
  prim=stage.GetPrimAtPath(item['prim_path']);assert prim and prim.IsActive()
  expectedbounds=np.asarray(item['actual_bounds_world_m'])
  exact=item['asset'].get('exact_support_geometry') or item['asset'].get('runtime_bounds_method')=='certified_mesh_vertices'
  method='exact_visible_mesh' if exact else 'world_bounds'
  bounds=np.asarray((exact_visible_bounds if exact else world_bounds)(stage,item['prim_path']))
  assert np.allclose(bounds,expectedbounds,atol=.0002),(item['prim_path'],bounds,expectedbounds)
  items.append(dict(prim_path=item['prim_path'],asset_id=item['asset']['id'],bounds_world_m=bounds.tolist(),bounds_method=method,source_bounds_agree=True))
 lights=[]
 for item in h['lighting']:
  p=stage.GetPrimAtPath(item['prim_path']);assert p and p.IsActive()
  actual={n:p.GetAttribute('inputs:'+n).Get() for n in ['intensity','exposure','color']}
  assert abs(actual['intensity']-item['actual_intensity'])<1e-4
  assert abs(actual['exposure']-item['actual_exposure_ev'])<1e-4
  assert np.allclose(actual['color'],item['actual_color_rgb'],atol=1e-6)
  actual['color']=list(actual['color']);lights.append(dict(prim_path=item['prim_path'],**actual))
 material=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(actualtable)).ComputeBoundMaterial()[0];assert 'Ego2SimTableAppearance' in str(material.GetPath())
 table=json.loads((source/'layout.json').read_text())['Table'];assert env.scene_manager._tables[0] is not None
 table_bounds=np.asarray(world_bounds(stage,actualtable));table_size=table_bounds[1]-table_bounds[0]
 assert np.allclose(table_size,effective_table['scale'],atol=.001),(table_size,effective_table['scale'])
 assert np.allclose(table_bounds.mean(0),effective_table['default_pos'],atol=.001)
 # Root-level USD recomposition invalidates native physics tensor views. Rebind
 # existing actors, retaining the same stage, planners and camera products.
 import builtins,torch,time
 started=time.perf_counter();identities=[id(x) for x in env.robot_manager.robot_key]
 products=[str(x) for x in env.capture_manager.tiled_render_products]
 env.sim.sim.reset()
 for actor in env.robot_manager.robot_key:
  actor._invalidate_initialize_callback(None);actor._initialize_callback(None)
 if builtins.ISAACLAB_CALLBACK_EXCEPTION is not None:
  error=builtins.ISAACLAB_CALLBACK_EXCEPTION;builtins.ISAACLAB_CALLBACK_EXCEPTION=None;raise error
 for kind in ['rigid','geometry']:
  for obj in env.scene_manager.get_objects(env_ids=[0],object_type=kind).values():obj.initialize()
 env.scene_manager.apply_saved_poses(env_idx_list=[0])
 from franka_config import apply_native_home
 apply_native_home(env,common,['left','right'])
 env.sim.sim.step(render=False);torch.cuda.synchronize();env.sim.scene.update(dt=.004);env.sim.sim.forward()
 for robot in env.robot_manager.robot_list:assert np.isfinite(env.robot_manager.get_joint(robot)[0]).all()
 # USD readback can be correct while RTX retains the native table's material.
 # Reauthor the exact source appearance through its native helper after the
 # physics rebind so Hydra receives the individual material/UV notices.
 from shared_runtime.table_appearance import apply_table_appearance
 with Usd.EditContext(stage,stage.GetRootLayer()):
  refresh=apply_table_appearance(stage,actualtable,h['table'],out,texture_path=(source/'table_texture.png') if h['table']['kind'] in ['wood','pattern'] else None)
 material=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(actualtable)).ComputeBoundMaterial()[0]
 verified=0
 def check_authored(path):
  nonlocal verified
  spec=layer.GetObjectAtPath(path)
  if isinstance(spec,Sdf.AttributeSpec) and spec.HasInfo('default'):
   actual=stage.GetAttributeAtPath(path);assert actual and str(actual.Get())==str(spec.default),(str(path),str(actual.Get()) if actual else None,str(spec.default));verified+=1
 layer.Traverse(Sdf.Path.absoluteRootPath,check_authored)
 recovery=dict(passed=True,same_actors=identities==[id(x) for x in env.robot_manager.robot_key],same_camera_products=products==[str(x) for x in env.capture_manager.tiled_render_products],wall_s=time.perf_counter()-started)
 assert recovery['same_actors'] and recovery['same_camera_products']
 proof=dict(passed=True,source_episode=source.name,source_table=table,actual_table_path=actualtable,actual_table_bounds_m=table_bounds.tolist(),distractors=items,lighting=lights,table_material=str(material.GetPath()),references=references,source_override_sha256=hashlib.sha256((source/'hard_scene_overrides.usda').read_bytes()).hexdigest(),physics_rebind=recovery,source_attributes_verified=verified,table_renderer_refresh=refresh)
 (out/'hard_source_readback.json').write_text(json.dumps(proof,indent=2))
 from inspect_sample_scene import validate_sensor_scene
 validate_sensor_scene(env, common, row, out)
 return proof
