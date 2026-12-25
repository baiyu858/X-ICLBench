"""Native convex collision mesh check for Franka link2/link5 self contact."""
import numpy as np
from scipy.spatial import ConvexHull

class NativeLink25SelfClearance:
 def __init__(self,c):
  from pxr import Usd,UsdGeom,UsdPhysics
  if not hasattr(c,'pickup_rack_clearance'):
   from pickup_clearance import PickupRackClearance
   c.pickup_rack_clearance=PickupRackClearance(c)
  self.fk=c.pickup_rack_clearance;self.meshes={}
  stage=Usd.Stage.Open(str(c.TASK/'assets/shared/native/Robots/franka/Franka.usd'))
  matrix=lambda prim:np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
  for actor in stage.Traverse():
   if actor.GetName() not in ('panda_link2','panda_link5'):continue
   inverse=np.linalg.inv(matrix(actor));parts=[]
   for prim in Usd.PrimRange(actor,Usd.TraverseInstanceProxies()):
    if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
     points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get());points=(np.c_[points,np.ones(len(points))]@(inverse@matrix(prim)).T)[:,:3]
     hull=ConvexHull(points);edges=np.vstack([points[hull.simplices[:,a]]-points[hull.simplices[:,b]] for a,b in [(0,1),(1,2),(2,0)]])
     edges=edges[np.linalg.norm(edges,axis=1)>1e-9];edges/=np.linalg.norm(edges,axis=1)[:,None]
     parts.append((points[hull.vertices],np.unique(np.round(hull.equations[:,:3],7),axis=0),np.unique(np.round(edges,7),axis=0)))
   assert parts,'Missing native link collision mesh';self.meshes[actor.GetName()]=parts
  assert len(self.meshes)==2
 def collision(self,side,positions):
  for index,q in enumerate(positions):
   poses=self.fk.poses(side,q);T=np.linalg.inv(poses['panda_link2'])@poses['panda_link5'];R=T[:3,:3];t=T[:3,3]
   for av,an,ae in self.meshes['panda_link2']:
    for bv,bn,be in self.meshes['panda_link5']:
     points=bv@R.T+t
     margin=.0002
     if np.any(av.max(axis=0)+margin<points.min(axis=0)) or np.any(points.max(axis=0)+margin<av.min(axis=0)):continue
     # Most near but separated poses split on a hull face normal. Check
     # those first and avoid constructing all edge cross products.
     faces=np.vstack([an,bn@R.T]);pa=av@faces.T;pb=points@faces.T
     if np.any((pa.max(axis=0)+margin<pb.min(axis=0))|(pb.max(axis=0)+margin<pa.min(axis=0))):continue
     cross=np.cross(ae[:,None,:],(be@R.T)[None,:,:]).reshape(-1,3);cross=cross[np.linalg.norm(cross,axis=1)>1e-8];cross/=np.linalg.norm(cross,axis=1)[:,None]
     pa=av@cross.T;pb=points@cross.T
     if not np.any((pa.max(axis=0)+margin<pb.min(axis=0))|(pb.max(axis=0)+margin<pa.min(axis=0))):return {'links':['panda_link2','panda_link5'],'sample':index}
  return None
