"""Pre-play USD collider overlay. Never writes official MJCF or changes inertia."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def enhance(stage,prefixes,enabled,output):
 from pxr import Usd,UsdGeom,UsdPhysics,Gf
 rows=json.loads((ROOT/'contact_geometry.json').read_text());changes=[]
 for row in rows:
  name=row['link'];side=row['side']
  if not ('finger' in name and name.endswith('link1')):continue
  candidates=[p for p in stage.Traverse() if str(p.GetPath()).startswith(prefixes[side]+'/') and p.GetName()==name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
  assert len(candidates)==1,(name,[str(p.GetPath()) for p in candidates]);body=candidates[0]
  lo=np.min([g['bbox_min_m'] for g in row['source_geometries']],axis=0);hi=np.max([g['bbox_max_m'] for g in row['source_geometries']],axis=0)
  before={a.GetName():str(a.Get()) for a in body.GetAttributes() if any(s in a.GetName().lower() for s in ('mass','inertia','centerofmass'))}
  path=str(body.GetPath())+'/stage3_5_proximal_collision'
  if enabled:
   cube=UsdGeom.Cube.Define(stage,path);cube.CreateSizeAttr(2.)
   xf=UsdGeom.XformCommonAPI(cube);xf.SetTranslate(Gf.Vec3d(*((lo+hi)/2)));xf.SetScale(Gf.Vec3f(*((hi-lo)/2)))
   cube.CreatePurposeAttr('guide');cube.CreateVisibilityAttr('invisible')
   UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
  after={a.GetName():str(a.Get()) for a in body.GetAttributes() if any(s in a.GetName().lower() for s in ('mass','inertia','centerofmass'))}
  assert before==after
  changes.append({'side':side,'link':name,'collider':path if enabled else None,'shape':'source visual-mesh AABB Box, no inflation','bbox_min_m':lo.tolist(),'bbox_max_m':hi.tolist(),'dimensions_m':(hi-lo).tolist(),'local_center_m':((lo+hi)/2).tolist(),'mass_attributes_unchanged':before==after})
 (output/'physical_variant.json').write_text(json.dumps({'enhanced':enabled,'changes':changes,'self_collision_enabled':False,'timing':'before sim.reset/play; no execution pose edits'},indent=2))
 return changes

def inventory(stage,output):
 from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
 shapes=[];bodies=[];filters=[]
 for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
  path=str(p.GetPath())
  if p.HasAPI(UsdPhysics.CollisionAPI):shapes.append({'path':path,'type':p.GetTypeName(),'local_transform':str(UsdGeom.Xformable(p).GetLocalTransformation()),'enabled':UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False,'attributes':{a.GetName():str(a.Get()) for a in p.GetAttributes() if any(s in a.GetName().lower() for s in ('collision','contact','restoffset','radius','height','size'))},'filtered_pairs':[str(t) for t in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets()] if p.HasAPI(UsdPhysics.FilteredPairsAPI) else []})
  if p.HasAPI(UsdPhysics.RigidBodyAPI):bodies.append({'path':path,'mass_inertia':{a.GetName():str(a.Get()) for a in p.GetAttributes() if any(s in a.GetName().lower() for s in ('mass','inertia','centerofmass'))},'joints':[]})
  if p.HasAPI(UsdPhysics.FilteredPairsAPI):filters.append({'path':path,'pairs':[str(t) for t in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets()]})
 (output/'live_physics_inventory.json').write_text(json.dumps({'shapes':shapes,'bodies':bodies,'filters':filters},indent=2))
