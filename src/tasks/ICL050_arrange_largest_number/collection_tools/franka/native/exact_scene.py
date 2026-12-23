"""Source-bound appearance, scene readback, contact and physical observation."""
import copy,json,hashlib,math
from pathlib import Path
import numpy as np
T=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def apply_source_scene(env,row,out):
 from pxr import Gf,UsdLux,UsdGeom,Sdf
 from shared_runtime.hard_scene_usd import spawn_distractor,world_bounds,exact_visible_bounds
 from shared_runtime.table_appearance import apply_table_appearance
 stage=env.scene_manager.stage;records=[];lights=[]
 # Resolve the original package member to a byte-identical local package.
 binding=json.loads((T/'reports/cushion_original_texture_binding.json').read_text());assert binding['entries_match'] and binding['local_package_sha256']==binding['package_sha256'];assert sha(binding['local_package'])==binding['package_sha256']
 localized=[]
 for prim in stage.Traverse():
  for attr in prim.GetAttributes():
   if str(attr.GetTypeName())!='asset':continue
   value=attr.Get()
   if value and value.path.startswith(binding['package']+'['):
    new=binding['local_package']+value.path[len(binding['package']):];attr.Set(Sdf.AssetPath(new));localized.append(dict(attribute=str(attr.GetPath()),source=value.path,runtime=new,package_sha256=binding['package_sha256']))
 (out/'material_path_localization.json').write_text(json.dumps(dict(passed=True,changes=localized),indent=2))
 if row['split']=='hard':
  h=copy.deepcopy(row['hard_scene']);table=h['table'];tex=T/'assets/source_textures'/row['source_name']/table.get('texture_file','none')
  appearance=apply_table_appearance(stage,env.scene_manager._tables[0].prim_path,table,out,texture_path=str(tex) if tex.is_file() else None)
  for item in h['distractors']:
   a=item['asset'];assert sha(a['resolved_path'])==a['sha256']
   for m in a.get('runtime_shader_modules',{}).values():
    p=Path(m['path'].replace('/root/autodl-tmp/ouziyi/isaac51/',__import__('sys').prefix+'/'));assert p.is_file() and sha(p)==m['sha256'];m['path']=str(p)
   spawn_distractor(stage,item);lo,hi=world_bounds(stage,item['prim_path']);method='cached_extent'
   if not np.allclose([lo,hi],item['actual_bounds_world_m'],atol=.002):lo,hi=exact_visible_bounds(stage,item['prim_path']);method='visible_mesh_vertices'
   assert np.allclose([lo,hi],item['actual_bounds_world_m'],atol=.002),(a['id'],'source distractor bounds mismatch')
   records.append(dict(id=a['id'],source_sha256=a['sha256'],runtime_path=a['resolved_path'],bounds_method=method,bounds=[lo.tolist(),hi.tolist()]))
  for saved in h['lighting']:
   prim=stage.GetPrimAtPath(saved['prim_path'])
   if not prim:
    assert saved['type']=='dome';prim=UsdLux.DomeLight.Define(stage,saved['prim_path']).GetPrim()
   api=UsdLux.LightAPI(prim);api.CreateIntensityAttr(float(saved['actual_intensity']));api.CreateExposureAttr(float(saved['actual_exposure_ev']));api.CreateColorAttr(Gf.Vec3f(*saved['actual_color_rgb']));api.CreateEnableColorTemperatureAttr(bool(saved['actual_enable_color_temperature']))
   if saved.get('texture'):
    asset=T/'assets/shared/runtime_base/Background'/Path(saved['texture']).name;assert sha(asset)==saved['texture_sha256'];UsdLux.DomeLight(prim).CreateTextureFileAttr(Sdf.AssetPath(str(asset)))
   for disabled in saved.get('disabled_native_lights',[]):
    p=stage.GetPrimAtPath(disabled['prim_path']);assert p;UsdLux.LightAPI(p).CreateIntensityAttr(0.)
   for preserved in saved.get('preserved_native_lights',[]):
    p=stage.GetPrimAtPath(preserved['prim_path'])
    if not p:
     ps=[p for p in stage.Traverse() if p.IsA(UsdLux.RectLight) and '/Rooms/' in str(p.GetPath())];assert len(ps)==1;p=ps[0]
    pa=UsdLux.LightAPI(p);pa.CreateIntensityAttr(preserved['intensity']);pa.CreateExposureAttr(preserved['exposure_ev']);pa.CreateColorAttr(Gf.Vec3f(*preserved['color_rgb']))
  (out/'hard_scene.json').write_text(json.dumps(h,indent=2))
 else:appearance=dict(native_source_table_material=row['layout']['Table']['default'])
 for p in stage.Traverse():
  if p.HasAPI(UsdLux.LightAPI):
   a=UsdLux.LightAPI(p);lights.append(dict(path=str(p.GetPath()),type=p.GetTypeName(),intensity=a.GetIntensityAttr().Get(),exposure=a.GetExposureAttr().Get(),color=list(a.GetColorAttr().Get()),world_transform=[list(r) for r in UsdGeom.XformCache().GetLocalToWorldTransform(p)]))
 proof=dict(passed=True,source=row['source_episode'],table=appearance,distractors=records,lights=lights)
 (out/'source_scene_readback.json').write_text(json.dumps(proof,indent=2));return proof

def setup_evidence(env,row,out,report):
 from pxr import Usd,UsdGeom,UsdPhysics,PhysicsSchemaTools,UsdShade
 stage=env.scene_manager.stage;cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'],False,True)
 table=env.scene_manager._tables[0];box=cache.ComputeWorldBound(stage.GetPrimAtPath(table.prim_path)).ComputeAlignedRange();lo,hi=np.asarray(box.GetMin()),np.asarray(box.GetMax());want=row['layout']['Table']
 assert np.allclose(hi-lo,want['scale'],atol=.001) and np.allclose((hi+lo)/2,want['default_pos'],atol=.001),'Source table differs'
 objects={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()};specs={o['label']:o for g in row['layout']['Rigid'].values() for o in g};actual={}
 for label,obj in objects.items():
  p,q=obj.get_world_pose();p=np.asarray(p);q=np.asarray(q);spec=specs[label];assert np.linalg.norm(p-spec['default_pos'])<.008,(label,p,spec['default_pos']);assert abs(np.dot(q,spec['default_ori']))>.98
  layers={str(Path(x.layer.realPath).resolve()) for prim in Usd.PrimRange(stage.GetPrimAtPath(obj.prim_path)) for x in prim.GetPrimStack() if x.layer.realPath};assert str(Path(row['assets'][label]).resolve()) in layers,label
  actual[label]=dict(position=p.tolist(),quat=q.tolist(),asset_sha256=row['asset_sha256'][label])
 proof=dict(passed=True,table_size=(hi-lo).tolist(),table_center=((hi+lo)/2).tolist(),objects=actual);(out/'scene_readback.json').write_text(json.dumps(proof,indent=2));report['scene_readback']=proof
 counts={k:0 for k in objects};report['contacts']=counts;paths={k:o.prim_path for k,o in objects.items()}
 def label(n):
  p=str(PhysicsSchemaTools.intToSdfPath(n));return next((k for k,v in paths.items() if p==v or p.startswith(v+'/')),p)
 def callback(headers,data):
  for h in headers:
   ns=[label(h.actor0),label(h.actor1)]
   for k in objects:
    if k in ns and any('/robot' in x.lower() for x in ns):counts[k]+=1
 from omni.physx import get_physx_simulation_interface
 return get_physx_simulation_interface().subscribe_contact_report_events(callback)

def record_physics(env,row,out,report,frame,step,phase,robots,home,grips,common):
 objects={};lm=env.scene_manager.layout_manager
 for kind in ['Rigid','Geometry']:
  for group in row['layout'].get(kind,{}).values():
   for spec in group:
    label=spec['label']
    if label=='camera_stand':continue
    name=lm.get_instance_name(label=label,env_idx=0);p,q=lm.get_instance_pose(inst_name=name,env_idx=0);objects[label]=dict(position=list(map(float,p)),quaternion_wxyz=list(map(float,q)))
 rm=env.robot_manager;err=max(float(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))) for s in robots)
 fingers={s:list(map(float,rm.get_end_effector_real_val(rob)[0])) for s,rob in robots.items()}
 with (out/'physical_trace.jsonl').open('a') as f:f.write(json.dumps(dict(frame_idx=frame,step=step,timestamp=step*.004,phase=phase,objects=objects,home_error_rad=err,fingers=fingers,contacts=report['contacts']))+'\n')
