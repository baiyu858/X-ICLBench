"""Inspect live robot visual composition, including USD instance proxies."""
import json
import numpy as np

def materialize_visual_instances(env,out):
 from pxr import Usd
 stage=env.scene_manager.stage;changes=[]
 for index in range(2):
  root=stage.GetPrimAtPath(f'/World/envs/env_0/robot{index}')
  visuals=[p for p in Usd.PrimRange(root) if p.GetName()=='visuals' and p.IsInstance()]
  for p in visuals:
   changes.append(dict(path=str(p.GetPath()),previous_instanceable=p.IsInstanceable(),physics_modified=False))
   p.SetInstanceable(False)
 (out/'robot_visual_instance_mapping.json').write_text(json.dumps(dict(operation='materialize only visual instance roots for RTX; unchanged mesh and physics assets',changes=changes),indent=2))

def inspect(env,out):
 from pxr import Usd,UsdGeom,UsdShade
 stage=env.scene_manager.stage;cache=UsdGeom.XformCache();records=[]
 for index in range(2):
  root=stage.GetPrimAtPath(f'/World/envs/env_0/robot{index}')
  for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
   if not p.IsA(UsdGeom.Mesh):continue
   mesh=UsdGeom.Mesh(p);points=np.asarray(mesh.GetPointsAttr().Get());m=np.asarray(cache.GetLocalToWorldTransform(p)).T;world=points@m[:3,:3].T+m[:3,3]
   attrs={a.GetName():str(a.Get()) for a in p.GetAttributes() if any(k in a.GetName().lower() for k in ['visibility','purpose','opacity','primvars:display','rtx'])}
   records.append(dict(path=str(p.GetPath()),visibility=UsdGeom.Imageable(p).ComputeVisibility(),purpose=UsdGeom.Imageable(p).ComputePurpose(),world_min=world.min(0).tolist(),world_max=world.max(0).tolist(),matrix=m.tolist(),attributes=attrs,instance_proxy=p.IsInstanceProxy()))
 (out/'robot_visual_integrity.json').write_text(json.dumps(records,indent=2));return records
