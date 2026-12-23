"""Exact source table, lights, objects, and physical contact evidence."""
import json,hashlib
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def apply_clean_lighting(env,row,out):
 # Table appearance is recorded outside layout.json for some clean episodes.
 # Apply that episode's record; never substitute one global clean color.
 from strict_table_appearance import apply
 appearance=apply(env,row,out)
 return {'source':'per-source clean appearance and original native lights','passed':appearance['passed'],'table_appearance':appearance}

def replay_hard(env,row,out):
 from pxr import Usd,UsdGeom,UsdLux,UsdPhysics,Gf,Sdf
 stage=env.scene_manager.stage;source=Path(row['reference_scene']);assert sha(source)==row['reference_scene_sha256']
 table=env.scene_manager._tables[0];UsdGeom.Imageable(stage.GetPrimAtPath(table.prim_path)).MakeInvisible()
 parent=UsdGeom.Xform.Define(stage,'/World/RepairedTableGeometry')
 root=stage.DefinePrim('/World/RepairedTableGeometry/ReferenceVisualTable');root.GetReferences().AddReference(str(source),'/World/Table')
 # The original visual cuboid and all material/UV attributes remain intact;
 # one outer transform changes only the authorized world geometry.
 box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'],False,True).ComputeWorldBound(root).ComputeAlignedRange()
 lo=np.asarray(box.GetMin());hi=np.asarray(box.GetMax());center=(lo+hi)/2
 expected=row['layout']['Table'];ratio=np.asarray(expected['scale'])/(hi-lo)
 transform=Gf.Matrix4d(1.)
 for i in range(3):transform[i,i]=float(ratio[i])
 transform.SetTranslateOnly(Gf.Vec3d(*(np.asarray(expected['default_pos'])-center*ratio)))
 parent.AddTransformOp().Set(transform)
 for prim in Usd.PrimRange(root):
  if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
 records=[]
 for lamp in row['hard_scene']['lighting']:
  for old in lamp.get('disabled_native_lights',[]):
   prim=stage.GetPrimAtPath(old['prim_path']);assert prim;UsdLux.LightAPI(prim).CreateIntensityAttr(0.)
  for old in lamp.get('preserved_native_lights',[]):
   candidates=[p for p in stage.Traverse() if p.IsA(UsdLux.RectLight) and '/Rooms/' in str(p.GetPath())];assert len(candidates)==1
   api=UsdLux.LightAPI(candidates[0]);api.CreateIntensityAttr(old['intensity']);api.CreateExposureAttr(old['exposure_ev']);api.CreateColorAttr(Gf.Vec3f(*old['color_rgb']))
  p=UsdLux.DomeLight.Define(stage,lamp['prim_path']);p.CreateIntensityAttr(lamp['actual_intensity']);p.CreateExposureAttr(lamp['actual_exposure_ev']);p.CreateColorAttr(Gf.Vec3f(*lamp['actual_color_rgb']));p.CreateEnableColorTemperatureAttr(lamp['actual_enable_color_temperature'])
  from core.common.franka.collection_tools.assets import require_asset
  texture=require_asset(lamp['texture'],Path(row['reference_scene']));assert sha(texture)==lamp['texture_sha256'];p.CreateTextureFileAttr(Sdf.AssetPath(str(texture)))
  records.append(dict(source=lamp,texture=str(texture)))
 return {'source_table_preserved':True,'source_clutter_preserved':True,'lighting':records,'reference_scene_sha256':sha(source)}


def setup(env,row,out,report,*,expected_table=None):
 from pxr import Usd,UsdGeom,UsdLux,UsdPhysics,PhysicsSchemaTools,PhysxSchema
 stage=env.scene_manager.stage
 objects={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
 table=env.scene_manager._tables[0];box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'],False,True).ComputeWorldBound(stage.GetPrimAtPath(table.prim_path)).ComputeAlignedRange();lo,hi=np.array(box.GetMin()),np.array(box.GetMax());source_table=row['layout']['Table']
 expected=source_table if expected_table is None else expected_table
 geometry_source='x5_source' if expected_table is None else 'public_franka'
 assert np.allclose(hi-lo,expected['scale'],atol=1e-4) and np.allclose((lo+hi)/2,expected['default_pos'],atol=1e-4), (geometry_source,(hi-lo).tolist(),((lo+hi)/2).tolist(),expected)
 lights=[];cache=UsdGeom.XformCache()
 for p in stage.Traverse():
  if p.HasAPI(UsdLux.LightAPI):
   api=UsdLux.LightAPI(p);lights.append(dict(path=str(p.GetPath()),type=p.GetTypeName(),intensity=api.GetIntensityAttr().Get(),exposure=api.GetExposureAttr().Get(),color=list(api.GetColorAttr().Get()),world_transform=[list(r) for r in cache.GetLocalToWorldTransform(p)]))
 actual={}
 for label,o in objects.items():
  p,q=o.get_world_pose();actual[label]=dict(position=np.asarray(p).tolist(),quaternion_wxyz=np.asarray(q).tolist(),source_asset_sha256=row['asset_sha256'][label])
 evidence=dict(table_actual_size=(hi-lo).tolist(),table_actual_center=((lo+hi)/2).tolist(),source_table=source_table,expected_table=expected,table_geometry_source=geometry_source,objects=actual,lights=lights,passed=True)
 from strict_table_appearance import verify as verify_table
 evidence['table_appearance']=verify_table(env,row,out)
 if row['split']=='hard':
  from source_equivalence import verify
  evidence['source_equivalence']=verify(env,row,out)
 (out/'scene_readback.json').write_text(json.dumps(evidence,indent=2));report['scene_readback']=evidence
 counts=dict(robot_blocks={k:0 for k in objects},block_pairs={});paths={k:o.prim_path for k,o in objects.items()}
 def label(n):
  p=str(PhysicsSchemaTools.intToSdfPath(n));return next((k for k,v in paths.items() if p==v or p.startswith(v+'/')),p)
 def contact(headers,data):
  for h in headers:
   ns=[label(h.actor0),label(h.actor1)]
   for k in counts['robot_blocks']:
    if k in ns and any('/robot' in n.lower() for n in ns):counts['robot_blocks'][k]+=1
   if all(n in objects for n in ns):
    key=':'.join(sorted(ns));counts['block_pairs'][key]=counts['block_pairs'].get(key,0)+1
 from omni.physx import get_physx_simulation_interface
 report['contacts']=counts
 return get_physx_simulation_interface().subscribe_contact_report_events(contact)
