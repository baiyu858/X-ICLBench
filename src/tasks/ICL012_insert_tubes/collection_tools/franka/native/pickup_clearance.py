"""Native gripper convex-mesh versus rack-box checks for pickup corridors."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

class PickupRackClearance:
 def __init__(self,c):
  from pxr import Usd,UsdGeom,UsdPhysics
  self.c=c;self.chain=[]
  root=ET.parse(c.TASK/'assets/shared/native/Robots/franka/panda.urdf').getroot()
  pending=list(root.findall('joint'));known={'panda_link0'}
  while pending:
   ready=[j for j in pending if j.find('parent').get('link') in known]
   assert ready,'Invalid URDF chain'
   for joint in ready:
    origin=joint.find('origin');T=np.eye(4)
    if origin is not None:T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix();T[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
    axis=joint.find('axis');axis=np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else np.zeros(3)
    child=joint.find('child').get('link');self.chain.append((joint.get('name'),joint.find('parent').get('link'),child,T,axis,joint.get('type')));known.add(child);pending.remove(joint)
  self.meshes={};stage=Usd.Stage.Open(str(c.TASK/'assets/shared/native/Robots/franka/Franka.usd'))
  matrix=lambda p:np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
  for actor in stage.Traverse():
   if actor.GetName() not in ('panda_hand','panda_leftfinger','panda_rightfinger'):continue
   pts=[];inverse=np.linalg.inv(matrix(actor))
   for prim in Usd.PrimRange(actor,Usd.TraverseInstanceProxies()):
    if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
     v=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get());pts.append((np.c_[v,np.ones(len(v))]@(inverse@matrix(prim)).T)[:,:3])
   if not pts:continue
   points=np.vstack(pts);hull=ConvexHull(points);vertices=points[hull.vertices]
   edges=np.vstack([points[hull.simplices[:,a]]-points[hull.simplices[:,b]] for a,b in [(0,1),(1,2),(2,0)]])
   edges=edges[np.linalg.norm(edges,axis=1)>1e-9];edges/=np.linalg.norm(edges,axis=1)[:,None]
   edges=np.unique(np.round(edges,7),axis=0);normals=np.unique(np.round(hull.equations[:,:3],7),axis=0)
   self.meshes[actor.GetName()]=(vertices,normals,edges)
  assert len(self.meshes)==3,'Native gripper collision geometry missing'
  self.boxes=[(x['prim_path'],np.asarray(x['center_local_m']),np.asarray(x['size_m'])/2) for x in c.rack_repair['static_collision_proxies']]

 def poses(self,side,q,finger_opening=None):
  robot=self.c.robots[side];base=np.asarray(robot.entity_origin_pose);T=np.eye(4);T[:3,:3]=Rotation.from_quat(base[[4,5,6,3]]).as_matrix();T[:3,3]=base[:3];poses={'panda_link0':T}
  if finger_opening is None and self.c.grips[side]<.01:
   key=(self.c.source_case,self.c.frames,side,self.c.grips[side])
   if not hasattr(self,'_measured_finger_cache'):self._measured_finger_cache={}
   if key not in self._measured_finger_cache:
    self._measured_finger_cache={key:np.asarray(self.c.rm.get_end_effector_real_val(self.c.robots[side])[0],dtype=float)}
   opening=self._measured_finger_cache[key]
  else:opening=np.repeat(self.c.grips[side] if finger_opening is None else float(finger_opening),2)
  values=dict(zip(('panda_joint'+str(i) for i in range(1,8)),q));values.update(panda_finger_joint1=opening[0],panda_finger_joint2=opening[1])
  for name,parent,child,origin,axis,kind in self.chain:
   A=np.eye(4)
   if kind=='prismatic':A[:3,3]=axis*values.get(name,0.)
   elif kind!='fixed':A[:3,:3]=Rotation.from_rotvec(axis*values.get(name,0.)).as_matrix()
   poses[child]=poses[parent]@origin@A
  return poses

 def collision(self,side,positions,finger_opening=None):
  for q in positions:
   poses=self.poses(side,q,finger_opening=finger_opening)
   for name,(vertices,normals,edges) in self.meshes.items():
    T=poses[name];R=self.c.slotR.T@T[:3,:3];t=self.c.slotR.T@(T[:3,3]-self.c.slotp)
    points=vertices@R.T+t;lo=points.min(axis=0);hi=points.max(axis=0)
    axes=None
    for path,center,half in self.boxes:
     # 0.5mm prediction margin; no intended gripper-rack contact in pickup.
     half=half+.0005
     if np.any(hi<center-half) or np.any(lo>center+half):continue
     if axes is None:
      cross=np.cross((edges@R.T)[:,None,:],np.eye(3)[None,:,:]).reshape(-1,3)
      cross=cross[np.linalg.norm(cross,axis=1)>1e-8];cross/=np.linalg.norm(cross,axis=1)[:,None]
      axes=np.vstack([np.eye(3),normals@R.T,cross]);projection=points@axes.T
      amin=projection.min(axis=0);amax=projection.max(axis=0)
     bcenter=axes@center;bradius=np.abs(axes)@half
     if not np.any((amax<bcenter-bradius)|(amin>bcenter+bradius)):
      return {'link':name,'rack_collider':path}
  return None

 def collision_table(self,side,positions):
  table=self.c.layout['Table'];center=np.asarray(table['default_pos']);half=np.asarray(table['scale'])/2
  rotation=Rotation.from_quat(np.asarray(table['default_ori'])[[1,2,3,0]]).as_matrix()
  worst=None
  for q in positions:
   poses=self.poses(side,q)
   for name,(vertices,_,_) in self.meshes.items():
    transform=poses[name];world=vertices@transform[:3,:3].T+transform[:3,3];points=(world-center)@rotation
    if np.all(points[:,0]<-half[0]) or np.all(points[:,0]>half[0]) or np.all(points[:,1]<-half[1]) or np.all(points[:,1]>half[1]):continue
    clearance=float(points[:,2].min()-half[2])
    if clearance<.001 and (worst is None or clearance<worst['native_table_clearance_m']):worst={'link':name,'native_table_clearance_m':clearance}
  return worst

 def _load_tube_meshes(self):
  from pxr import Usd,UsdGeom,UsdPhysics
  matrix=lambda prim:np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
  self.tube_meshes={}
  for label,obj in self.c.rigid.items():
   actor=self.c.stage.GetPrimAtPath(obj.prim_path);inverse=np.linalg.inv(matrix(actor));parts=[]
   for prim in Usd.PrimRange(actor,Usd.TraverseInstanceProxies()):
    if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
     raw=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get());points=(np.c_[raw,np.ones(len(raw))]@(inverse@matrix(prim)).T)[:,:3]
     hull=ConvexHull(points);edges=np.vstack([points[hull.simplices[:,a]]-points[hull.simplices[:,b]] for a,b in [(0,1),(1,2),(2,0)]])
     edges=edges[np.linalg.norm(edges,axis=1)>1e-9];edges/=np.linalg.norm(edges,axis=1)[:,None]
     parts.append((str(prim.GetPath()),points[hull.vertices],np.unique(np.round(hull.equations[:,:3],7),axis=0),np.unique(np.round(edges,7),axis=0)))
   assert parts,'Missing native tube collision geometry';self.tube_meshes[label]=parts

 def collision_other_tubes(self,side,positions,excluded_label,finger_opening=None):
  if not hasattr(self,'tube_meshes'):self._load_tube_meshes()
  others=[(label,*self.c.pose(label),parts) for label,parts in self.tube_meshes.items() if label!=excluded_label]
  margin=.0003
  for q in positions:
   poses=self.poses(side,q,finger_opening=finger_opening)
   for name,(vertices,normals,edges) in self.meshes.items():
    T=poses[name]
    for label,op,oR,parts in others:
     R=oR.T@T[:3,:3];t=oR.T@(T[:3,3]-op);points=vertices@R.T+t;lo=points.min(axis=0);hi=points.max(axis=0)
     for path,tube_points,tube_normals,tube_edges in parts:
      if np.any(hi+margin<tube_points.min(axis=0)) or np.any(tube_points.max(axis=0)+margin<lo):continue
      faces=np.vstack([normals@R.T,tube_normals]);a=points@faces.T;b=tube_points@faces.T
      if np.any((a.max(axis=0)+margin<b.min(axis=0))|(b.max(axis=0)+margin<a.min(axis=0))):continue
      cross=np.cross((edges@R.T)[:,None,:],tube_edges[None,:,:]).reshape(-1,3);cross=cross[np.linalg.norm(cross,axis=1)>1e-8];cross/=np.linalg.norm(cross,axis=1)[:,None]
      a=points@cross.T;b=tube_points@cross.T
      if not np.any((a.max(axis=0)+margin<b.min(axis=0))|(b.max(axis=0)+margin<a.min(axis=0))):return {'link':name,'other_tube':label,'tube_collider':path}
  return None
