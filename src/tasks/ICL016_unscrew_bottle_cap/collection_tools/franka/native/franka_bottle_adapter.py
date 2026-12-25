"""Franka motor, FK, collision-finger and cuRobo interfaces for the source controller."""
import json,time,copy,xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
# Columns are source-controller virtual wrist axes expressed in panda_hand.
V=np.array([[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]])
def transform(p,r):
 m=np.eye(4);m[:3,3]=p;m[:3,:3]=r;return m

def arr(v):
 if hasattr(v,'detach'):v=v.detach().cpu().numpy()
 return np.asarray(v)

def collision_local_vertices(stage,root):
 from pxr import Usd,UsdGeom,UsdPhysics
 cache=UsdGeom.XformCache();inv=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(root)).T);parts=[]
 for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
  if not p.IsA(UsdGeom.Mesh) or not p.HasAPI(UsdPhysics.CollisionAPI):continue
  mesh=UsdGeom.Mesh(p);v=np.asarray(mesh.GetPointsAttr().Get());m=inv@np.asarray(cache.GetLocalToWorldTransform(p)).T;parts.append(v@m[:3,:3].T+m[:3,3])
 if not parts:raise RuntimeError('No actual collision vertices for '+str(root.GetPath()))
 return np.concatenate(parts)

class JointView:
 def __init__(self,c,side):
  self.c=c;self.side=side;self.robot=c.robots[side];self.key=c.rm.robot_key[list(c.arm_sides).index(side)];self.dof_names=list(self.key.joint_names)
 def get_joint_positions(self):return arr(self.key.data.joint_pos[0]).copy()
 def get_joint_velocities(self):return arr(self.key.data.joint_vel[0]).copy()

class Kinematics:
 def __init__(self,c,side):
  self.c=c;self.side=side;spec=c.r['arms'][side];self.base=transform(spec['base_pos'],Rotation.from_quat(np.roll(spec['base_quat_wxyz'],-1)).as_matrix())
  root=ET.parse(c.robot_urdf).getroot();self.chain=[]
  for name in [f'panda_joint{i}' for i in range(1,9)]+['panda_hand_joint']:
   j=next(x for x in root.findall('joint') if x.get('name')==name);o=j.find('origin');origin=transform(np.fromstring(o.get('xyz','0 0 0'),sep=' '),Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix());axis=j.find('axis')
   self.chain.append((j.get('type'),origin,np.fromstring(axis.get('xyz'),sep=' ')if axis is not None else None))
 def fk(self,q):
  m=self.base.copy();i=0
  for typ,o,a in self.chain:
   m=m@o
   if typ=='revolute':m=m@transform([0,0,0],Rotation.from_rotvec(a*q[i]).as_matrix());i+=1
  m[:3,:3]=m[:3,:3]@V;return m

class Arm:
 def __init__(self,c,index):
  self.c=c;self.index=index;self.side=c.arm_sides[index];self.native_robot=c.robots[self.side];self.robot=JointView(c,self.side);self.arm=[self.robot.dof_names.index(f'panda_joint{i}') for i in range(1,8)];self.grip=[self.robot.dof_names.index(f'panda_finger_joint{i}')for i in [1,2]];self.kine=Kinematics(c,self.side);self.phase='initial';self.target=None
  self.root_path=self.robot.key.root_physx_view.prim_paths[0]
  if not c.env.scene_manager.stage.GetPrimAtPath(self.root_path+'/panda_hand'):self.root_path=self.root_path.rsplit('/',1)[0]
 def pose(self):
  p,r=self.c.hand(self.side);return p,r@V
 def command(self,q,grip,velocity=None):
  self.c.targets[self.side]=np.asarray(q).copy();self.c.grips[self.side]=float(grip);self.c.velocities[self.side]=np.zeros(7) if velocity is None else np.asarray(velocity).copy()

class FingerGeometry:
 def __init__(self,arm):
  from pxr import Usd,UsdGeom,UsdPhysics
  stage=arm.c.env.scene_manager.stage;cache=UsdGeom.XformCache();hand=stage.GetPrimAtPath(arm.root_path+'/panda_hand');hp,hr=arm.c.hand(arm.side);inv=np.linalg.inv(transform(hp,hr));self.parts={};diagnostics={}
  key=arm.robot.key;poses=arr(key.data.body_link_pose_w[0]);names=list(key.body_names)
  for index,name in enumerate(['panda_leftfinger','panda_rightfinger']):
   root=stage.GetPrimAtPath(arm.root_path+'/'+name);triangles=[]
   for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
    if not p.IsA(UsdGeom.Mesh) or not p.HasAPI(UsdPhysics.CollisionAPI):continue
    mesh=UsdGeom.Mesh(p);points=np.asarray(mesh.GetPointsAttr().Get());relative=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(root)).T)@np.asarray(cache.GetLocalToWorldTransform(p)).T
    fp=poses[names.index(name)];finger_world=transform(fp[:3],Rotation.from_quat(np.roll(fp[3:],-1)).as_matrix());matrix=inv@finger_world@relative;points=points@matrix[:3,:3].T+matrix[:3,3];counts=mesh.GetFaceVertexCountsAttr().Get();indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());start=0
    for n in counts:
     face=indices[start:start+n];start+=n
     triangles.extend([[points[face[0]],points[face[k]],points[face[k+1]]]for k in range(1,n-1)])
   if not triangles:raise RuntimeError('No physical Panda finger mesh '+str(root.GetPath()))
   axis=np.array([0.,1. if index==0 else -1.,0.]);opening=arm.robot.get_joint_positions()[arm.grip[index]];verts=(np.asarray(triangles)-axis*opening)@V
   self.parts[name]=(verts,axis@V);diagnostics[name]=dict(closed_min=verts.min((0,1)).tolist(),closed_max=verts.max((0,1)).tolist(),measured_opening=float(opening),triangles=len(triangles))
  (arm.c.out/'finger_geometry.json').write_text(json.dumps(diagnostics,indent=2))
 def meshes(self,grip):
  values=np.broadcast_to(np.asarray(grip,float),(2,));return {n:vertices+axis*q for (n,(vertices,axis)),q in zip(self.parts.items(),values)}
 def check_pose(self,*a,**kw):
  from shared_runtime.x5_grasp_geometry import X5GripperGeometry
  return X5GripperGeometry.check_pose(self,*a,**kw)
 def check_path(self,path,fk,grip,boxes,table_z=.765,minimum_steps=12):
  path=np.asarray(path);qs=[path[0]]
  for p,q in zip(path[:-1],path[1:]):
   n=max(1,int(np.ceil(np.max(np.abs(q-p))/.04)));qs.extend(np.linspace(p,q,n+1)[1:])
  for q in qs:
   m=fk(q);self.check_pose(m[:3,3],m[:3,:3],grip,boxes,table_z=table_z)

class Planner:
 def __init__(self,episode):
  self.e=episode;self.c=episode.c;self.stage=episode.stage
  self.c.report['planner_backend']='native_curobo_franka_7dof'
  self.tables={}
  for s in self.c.arm_sides:
   self.tables[s]=copy.deepcopy(self.c.rm.planner[self.c.robots[s].robot_name].scene_model)
  self.initialized=set();self.link_bounds={}
 def scene(self,index,carried,phase):
  from pxr import Usd,UsdGeom
  c=self.c;side=c.arm_sides[index];base=self.e.arms[index].kine.base;model=copy.deepcopy(self.tables[side]);cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']);entries=[]
  for label,obj in c.rigid.items():
   if label==carried or (label=='cap' and carried=='body' and self.stage.GetPrimAtPath('/World/ICL016ThreadPilot').GetAttribute('physics:jointEnabled').Get()):continue
   low,high=c.bounds(obj);entries.append((label,(low+high)/2,np.eye(3),high-low))
  other=self.e.arms[1-index];key=other.robot.key;poses=arr(key.data.body_link_pose_w[0]);names=list(key.body_names)
  for name,pose in zip(names,poses):
   prim=self.stage.GetPrimAtPath(other.root_path+'/'+name)
   if not prim or name in ['panda_link0','panda_link8']:continue
   if name not in self.link_bounds:
    vertices=collision_local_vertices(self.stage,prim);self.link_bounds[name]=(vertices.min(axis=0),vertices.max(axis=0))
   low,high=self.link_bounds[name];rot=Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix();center=pose[:3]+rot@((low+high)/2);entries.append(('other/'+name,center,rot,high-low))
  from shared_runtime.curobo_planning import quaternion
  for i in range(24):
   if i<len(entries):
    n,p,r,size=entries[i];local=base[:3,:3].T@(p-base[:3,3]);rot=base[:3,:3].T@r
   else:n='unused';local=np.array([100.+i,100,100]);rot=np.eye(3);size=np.array([.001]*3)
   model.setdefault('cuboid',{})['dynamic_'+str(i)]={'dims':np.maximum(size,.0001).tolist(),'pose':local.tolist()+quaternion(rot),'_label':n}
  if phase=='cap_approach' and not (c.out/'cap_planning_world.json').exists():(c.out/'cap_planning_world.json').write_text(json.dumps(dict(arm=side,base=base.tolist(),world=model),indent=2))
  for item in model.get('cuboid',{}).values():item.pop('_label',None)
  return model
 def prepare(self,index,carried,phase):
  from curobo.scene import Scene
  c=self.c;side=c.arm_sides[index];p=c.rm.planner[c.robots[side].robot_name];world=self.scene(index,carried,phase)
  if index not in self.initialized:
   old=p.scene_model;p.scene_model=world;cfg=p._build_motion_planner_cfg(1);p.scene_model=old;previous=p.motion_planner;p.motion_planner=type(previous)(cfg);p.motion_planner.warmup(enable_graph=False,num_warmup_iterations=2);previous.destroy();self.initialized.add(index)
  p.motion_planner.update_world(Scene.create(world));return p
 def record(self,index,phase,result,t,goal):
  d=dict(arm=index,phase=phase,status=result.get('status'),goal=goal,elapsed_s=time.monotonic()-t,diagnostics=result.get('diagnostics'))
  with (self.c.out/'curobo_planner_calls.jsonl').open('a')as f:f.write(json.dumps(d,default=str)+'\n')
  self.c.report['current_phase']=phase;self.c.save()
  if result.get('status')!='Success':raise RuntimeError('Franka cuRobo failed '+json.dumps(d,default=str))
  path=np.asarray(result['position']);assert path.ndim==2 and path.shape[1]==7 and np.isfinite(path).all();return path
 def plan_pose(self,index,current,position,orientation,phase,carried=None):
  p=self.prepare(index,carried,phase);r=orientation@V.T;q=np.roll(Rotation.from_matrix(r).as_quat(),1).tolist();goal=np.asarray(position).tolist()+q;t=time.monotonic();result=p.plan_path(current,goal,self.c.robots[self.c.arm_sides[index]].entity_origin_pose)
  if result.get('status')!='Success' and phase=='cap_approach' and not(self.c.out/'cap_ik_diagnosis.json').exists():
   test=p.solve_ik_to_joint(current,goal,self.c.robots[self.c.arm_sides[index]].entity_origin_pose)
   (self.c.out/'cap_ik_diagnosis.json').write_text(json.dumps(dict(goal=goal,current=np.asarray(current).tolist(),table_only_ik=test,used_for_execution=False),default=lambda x:arr(x).tolist(),indent=2))
  return self.record(index,phase,result,t,goal)
 def plan_joints(self,index,current,goal,phase):
  p=self.prepare(index,None,phase);t=time.monotonic();result=p.plan_joint(current,goal);return self.record(index,phase,result,t,np.asarray(goal).tolist())

def run(c):
 from bottle_motion import run_motion
 from types import SimpleNamespace
 e=SimpleNamespace(c=c,native_env=c.env,manager=c.rm,physics_dt=c.env.dt,args=SimpleNamespace(output_dir=c.out),result={},stage=c.env.scene_manager.stage,native_objects={k:v for k,v in c.rigid.items()},configs=[dict(default_root_pos=c.r['arms'][s]['base_pos'],default_root_rot=c.r['arms'][s]['base_quat_wxyz'])for s in c.arm_sides],pending_controls={})
 e.arms=[Arm(c,i)for i in range(2)];e.robots=[a.robot for a in e.arms];e.geometry=FingerGeometry(e.arms[0])
 from pxr import PhysxSchema,PhysicsSchemaTools
 import omni.physx
 for a in e.arms:
  for name in a.robot.key.body_names:
   prim=e.stage.GetPrimAtPath(a.root_path+'/'+name)
   if prim:PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
 contact_seen=set()
 def contact_report(headers,data):
  for h in headers:
   if h.num_contact_data==0:continue
   pair=tuple(str(PhysicsSchemaTools.intToSdfPath(x))for x in [h.actor0,h.actor1])
   if pair in contact_seen:continue
   contact_seen.add(pair)
   with (c.out/'contact_pairs.jsonl').open('a') as f:f.write(json.dumps(dict(pair=pair,phase=[a.phase for a in e.arms],contacts=h.num_contact_data))+'\n')
 subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_report)
 c.tick('initial')
 diagnostics=[]
 for a in e.arms:
  p,r=a.pose();fk=a.kine.fk(a.robot.get_joint_positions()[a.arm]);diagnostics.append(dict(arm=a.side,position_error_m=float(np.linalg.norm(p-fk[:3,3])),orientation_error_deg=float(np.degrees(Rotation.from_matrix(r@fk[:3,:3].T).magnitude()))))
 (c.out/'franka_fk_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
 result=run_motion(e,c.out,c.row['holding_arm']=='right',True)
 c.report['source_controller_result']=result;c.save();return dict(passed=bool(result['success']),cap_turn_degrees=result['measured_cap_turn_degrees'],cap_lift_m=result['cap_lift_m'],cap_placement_error_m=result['cap_placement_error_m'])
