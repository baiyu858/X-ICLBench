from pathlib import Path
import xml.etree.ElementTree as ET,json,numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
p=Path(__file__).resolve().parent.parent
stage=Usd.Stage.Open(str(p/'assets/shared/native/Robots/franka/Franka.usd'));root=ET.parse(p/'assets/shared/native/Robots/franka/panda.urdf').getroot();meshes={}
mat=lambda prim:np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
for actor in stage.Traverse():
 if not actor.HasAPI(UsdPhysics.RigidBodyAPI):continue
 points=[]
 for prim in Usd.PrimRange(actor,Usd.TraverseInstanceProxies()):
  if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
   ps=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get());points.append((np.c_[ps,np.ones(len(ps))]@(np.linalg.inv(mat(actor))@mat(prim)).T)[:,:3])
 if points:meshes[actor.GetName()]=np.vstack(points)
rows=[json.loads(x) for x in (p/'attempts/clean_episode_028_20261119T081303Z/task_trace.jsonl').read_text().splitlines()]
for ix in [450,524,561,600,620,690]:
 row=rows[ix];base=np.eye(4);base[:3,:3]=Rotation.from_quat([0,0,.70710678,.70710678]).as_matrix();base[:3,3]=[.35,-.45,.765];poses={'panda_link0':base}
 q=dict(zip(['panda_joint'+str(i) for i in range(1,8)],row['measured_arm_joints_rad']['right']));q.update(panda_finger_joint1=row['gripper_target_m']['right'],panda_finger_joint2=row['gripper_target_m']['right'])
 pending=list(root.findall('joint'))
 for _ in range(15):
  for joint in list(pending):
   parent=joint.find('parent').get('link');child=joint.find('child').get('link')
   if parent not in poses:continue
   origin=joint.find('origin');T=np.eye(4)
   if origin is not None:T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix();T[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
   axis=joint.find('axis');A=np.eye(4);value=q.get(joint.get('name'),0)
   if axis is not None:
    av=np.fromstring(axis.get('xyz'),sep=' ')
    if joint.get('type')=='prismatic':A[:3,3]=av*value
    elif joint.get('type')!='fixed':A[:3,:3]=Rotation.from_rotvec(av*value).as_matrix()
   poses[child]=poses[parent]@T@A;pending.remove(joint)
 clearances={name:float(np.min((points@poses[name][:3,:3].T+poses[name][:3,3])[:,2])-.765) for name,points in meshes.items() if name in poses and name not in ['panda_link0','panda_link1']}
 print(ix,clearances,flush=True)
 hand=poses['panda_hand'];relative=hand[:3,:3].T@(np.asarray(row['tubes']['tube1']['tip'])-hand[:3,3]);print('RELATIVE_GRIP',ix,relative.tolist(),flush=True)
