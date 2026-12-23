"""Apply exact saved source appearance; read back scene and physical provenance."""
import hashlib,json,copy
from pathlib import Path
import numpy as np
T=Path(__file__).resolve().parents[1]
def apply_clean_lighting(env,row,out):
 from shared_runtime.official_environment import apply_table_color
 profile=json.loads(Path(row['source_profile']).read_text())
 assert hashlib.sha256(Path(row['source_profile']).read_bytes()).hexdigest()==row['source_files_sha256']['scene_profile.json']
 color=profile.get('color_rgb') or profile.get('scene_interface',{}).get('table_color_rgb')
 assert color is not None
 table=env.scene_manager._tables[0];result=apply_table_color(env.scene_manager.stage,table.prim_path,color,table_object=table)
 return dict(source_profile=row['source_profile'],source_color=color,applied=result)
def replay_hard(env,row,out):
 from hard_scene import apply
 return apply(env,row,out)
def setup(env,row,out,report,*,expected_table=None):
 from pxr import Usd,UsdGeom,UsdLux,UsdPhysics,PhysicsSchemaTools
 stage=env.scene_manager.stage;cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'],False,True)
 table=env.scene_manager._tables[0];b=cache.ComputeWorldBound(stage.GetPrimAtPath(table.prim_path)).ComputeAlignedRange();low,high=np.asarray(b.GetMin()),np.asarray(b.GetMax())
 source_table=row['layout']['Table']
 expected=source_table if expected_table is None else expected_table
 assert np.allclose(high-low,expected['scale'],atol=1e-4) and np.allclose((low+high)/2,expected['default_pos'],atol=1e-4),(expected,(high-low).tolist(),((low+high)/2).tolist())
 objects={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
 specs={o['label']:o for group in row['layout']['Rigid'].values() for o in group};actual={}
 for label,obj in objects.items():
  p,q=obj.get_world_pose();p=np.asarray(p);q=np.asarray(q);spec=specs[label]
  assert np.linalg.norm(p-spec['default_pos'])<.005,(label,p,spec['default_pos'])
  assert abs(np.dot(q,spec['default_ori']))>1-.005,(label,'orientation')
  layers={str(Path(x.layer.realPath).resolve()) for prim in Usd.PrimRange(stage.GetPrimAtPath(obj.prim_path)) for x in prim.GetPrimStack() if x.layer.realPath}
  assert str(Path(row['assets'][label]).resolve()) in layers
  assert not UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(obj.prim_path)).GetKinematicEnabledAttr().Get(),label
  actual[label]=dict(position=p.tolist(),quaternion_wxyz=q.tolist(),asset_sha256=row['asset_sha256'][label],dynamic=True,actual_source_layer_present=True)
 lights=[]
 for p in stage.Traverse():
  if p.HasAPI(UsdLux.LightAPI):
   a=UsdLux.LightAPI(p);lights.append(dict(path=str(p.GetPath()),type=p.GetTypeName(),intensity=a.GetIntensityAttr().Get(),exposure=a.GetExposureAttr().Get(),color=list(a.GetColorAttr().Get()),world_transform=[list(r) for r in UsdGeom.XformCache().GetLocalToWorldTransform(p)]))
 proof=dict(passed=True,source_episode=row['source_episode'],table_actual_size=(high-low).tolist(),table_actual_center=((low+high)/2).tolist(),table_source=source_table,table_expected=expected,objects=actual,lights=lights,source_asset_physics=env.asset_physics_report)
 (out/'scene_readback.json').write_text(json.dumps(proof,indent=2));report['scene_readback']=proof
 counts=dict(robot_blocks={k:0 for k in objects},block_pairs={});report['contacts']=counts;paths={k:o.prim_path for k,o in objects.items()}
 def label(n):
  p=str(PhysicsSchemaTools.intToSdfPath(n));return next((k for k,v in paths.items() if p==v or p.startswith(v+'/')),p)
 def callback(headers,data):
  for h in headers:
   ns=[label(h.actor0),label(h.actor1)]
   for k in objects:
    if k in ns and any('/robot' in x.lower() for x in ns):counts['robot_blocks'][k]+=1
   if all(x in objects for x in ns):
    key=':'.join(sorted(ns));counts['block_pairs'][key]=counts['block_pairs'].get(key,0)+1
 from omni.physx import get_physx_simulation_interface
 return get_physx_simulation_interface().subscribe_contact_report_events(callback)
