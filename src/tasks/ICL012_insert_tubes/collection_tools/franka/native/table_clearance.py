"""Check the native link6 collision mesh, which differs from planner spheres."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

class NativeLink6TableClearance:
 def __init__(self,c):
  from pxr import Usd,UsdGeom,UsdPhysics
  root=ET.parse(c.TASK/'assets/shared/native/Robots/franka/panda.urdf').getroot()
  self.joints=[]
  for index in range(1,7):
   joint=root.find(f"joint[@name='panda_joint{index}']");origin=joint.find('origin')
   matrix=np.eye(4);matrix[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix();matrix[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
   self.joints.append((matrix,np.fromstring(joint.find('axis').get('xyz'),sep=' ')))
  self.points={};self.bases={}
  matrix=lambda prim:np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
  for index,(side,robot) in enumerate(c.robots.items()):
   actor=c.stage.GetPrimAtPath(f'/World/envs/env_0/robot{index}/panda_link6');assert actor
   local=[];inverse=np.linalg.inv(matrix(actor))
   for prim in Usd.PrimRange(actor,Usd.TraverseInstanceProxies()):
    if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
     points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
     local.append((np.c_[points,np.ones(len(points))]@(inverse@matrix(prim)).T)[:,:3])
   assert local,'Native link6 collision mesh missing'
   self.points[side]=np.vstack(local)
   base=np.asarray(robot.entity_origin_pose);M=np.eye(4);M[:3,:3]=Rotation.from_quat(base[[4,5,6,3]]).as_matrix();M[:3,3]=base[:3];self.bases[side]=M
  table=c.layout['Table'];self.table_position=np.asarray(table['default_pos']);self.table_rotation=Rotation.from_quat(np.asarray(table['default_ori'])[[1,2,3,0]]).as_matrix();self.half=np.asarray(table['scale'])/2

 def link_pose(self,side,q):
  matrix=self.bases[side].copy()
  for angle,(origin,axis) in zip(q,self.joints):
   rot=np.eye(4);rot[:3,:3]=Rotation.from_rotvec(axis*angle).as_matrix();matrix=matrix@origin@rot
  return matrix

 def minimum(self,side,positions):
  minimum=float('inf')
  for q in positions:
   transform=self.link_pose(side,q);world=self.points[side]@transform[:3,:3].T+transform[:3,3]
   local=(world-self.table_position)@self.table_rotation
   inside=np.all(np.abs(local[:,:2])<self.half[:2],axis=1)
   if np.any(inside):minimum=min(minimum,float(np.min(local[inside,2])-self.half[2]))
  return minimum
