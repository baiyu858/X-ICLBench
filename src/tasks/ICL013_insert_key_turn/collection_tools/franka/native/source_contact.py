"""Source T13 task-local contact policy; robot assets and actuators remain canonical."""
import json
from pxr import Usd,UsdPhysics,UsdShade,PhysxSchema
def author(stage,policy):
 material=UsdShade.Material.Define(stage,'/World/ICL013SourceGripperContact');physics=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
 physics.CreateStaticFrictionAttr(policy['static_friction']);physics.CreateDynamicFrictionAttr(policy['dynamic_friction']);physics.CreateRestitutionAttr(0.)
 paths=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI) and '/envs/' in str(p.GetPath()) and any('/'+x+'/' in str(p.GetPath()) for x in ['panda_leftfinger','panda_rightfinger'])]
 for path in paths:
  prim=stage.GetPrimAtPath(path)
  if prim.IsInstanceProxy():
   parent=prim.GetParent()
   while parent and not parent.IsInstance():parent=parent.GetParent()
   if not parent:raise RuntimeError('Missing task finger instance root')
   parent.SetInstanceable(False);prim=stage.GetPrimAtPath(path)
  UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
  api=PhysxSchema.PhysxCollisionAPI.Apply(prim);api.CreateTorsionalPatchRadiusAttr(policy['torsional_patch_radius_m']);api.CreateMinTorsionalPatchRadiusAttr(policy['min_torsional_patch_radius_m'])
 assert len(paths)>=4,paths
 return paths

def readback(rm,robots):
 import torch
 rows=[]
 for s,ro in robots.items():
  a=rm.robot_key[rm.robot_list.index(ro)];v=a.root_physx_view;paths=v.link_paths[0];counts=[a._physics_sim_view.create_rigid_body_view(path).max_shapes for path in paths];assert sum(counts)==v.max_shapes
  indices=[];offset=0
  for path,count in zip(paths,counts):
   if path.rsplit('/',1)[-1] in ['panda_leftfinger','panda_rightfinger']:indices.extend(range(offset,offset+count))
   offset+=count
  actual=v.get_material_properties()[0,indices];target=torch.tensor([.9,.8,0.],dtype=actual.dtype).expand_as(actual);assert indices and torch.allclose(actual,target,atol=1e-6),(s,actual)
  rows.append(dict(arm=s,shape_indices=indices,actual=actual.tolist()))
 return rows
