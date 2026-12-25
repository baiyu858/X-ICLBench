"""Compose the frozen source Hard layer; never resample table, lights or clutter."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Sdf,Usd,UsdGeom,UsdPhysics,UsdShade
def scalar(v):
 if isinstance(v,Sdf.AssetPath):return v.path
 if isinstance(v,(str,int,float,bool)) or v is None:return v
 try:return [scalar(x) for x in v]
 except TypeError:return str(v)
def select(g,effective):
 import carb
 carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
 import carb
 carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
 assert effective['hard_runtime_ready'];stage=g['stage'];session=stage.GetSessionLayer()
 previous=g.get('active_hard_layer')
 if previous and previous.identifier in session.subLayerPaths:session.subLayerPaths.remove(previous.identifier)
 path=Path(effective['hard_runtime_override']);text=path.read_text()
 import re
 def resolve_reference(match):
  value=match.group(1);asset=Path(value)
  if not asset.is_absolute():asset=path.parent/asset
  if not asset.is_file():raise FileNotFoundError(asset)
  return '@'+str(asset.resolve())+'@'
 text=re.sub(r'@([^@]+)@',resolve_reference,text)
 plan=json.loads((path.parent/'hard_scene_effective.json').read_text())
 source_table=plan['applied_table']['table_path'];table=g['env'].scene_manager._tables[0].prim_path
 text=text.replace(source_table,table)
 layer=Sdf.Layer.CreateAnonymous('ICL011_'+effective['source_episode'].replace('/','_')+'.usda')
 assert layer.ImportFromString(text)
 session.subLayerPaths.insert(0,layer.identifier);g['active_hard_layer']=layer
 root=stage.GetPrimAtPath('/World/SharedHardDistractors');assert root
 # Source scene explicitly declares visual-only clutter.
 assert plan['distractor_physics']=='visual_only_no_collisions'
 with Usd.EditContext(stage,layer):
  for p in Usd.PrimRange(root):
   if p.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
   if p.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
   if p.IsInstance():p.SetInstanceable(False)
 # Compare all frozen authored numeric/material/texture/light properties.
 checks=[]
 def check(path):
  spec=layer.GetObjectAtPath(path)
  if isinstance(spec,Sdf.AttributeSpec) and spec.HasDefaultValue():
   expected=spec.default;attr=stage.GetAttributeAtPath(path)
   if not attr:
    assert not stage.GetPrimAtPath(path.GetPrimPath()).IsActive();return
   actual=attr.Get();a,b=scalar(actual),scalar(expected)
   try:equal=bool(np.allclose(a,b,atol=1e-6,rtol=1e-6))
   except (TypeError,ValueError):equal=a==b
   assert equal,('Hard source stage mismatch',str(path),a,b)
   checks.append({'path':str(path),'expected':b,'actual':a})
 layer.Traverse('/',check)
 items=list(root.GetChildren());assert len(items)==len(plan['distractors'])
 for item in plan['distractors']:
  prim=stage.GetPrimAtPath(item['prim_path']);assert prim
  tf=UsdGeom.Xformable(prim).GetLocalTransformation()
  assert np.allclose(list(tf.ExtractTranslation()),item['position_xyz_m'],atol=1e-6)
 g['hard_stage_report']={'passed':True,'source_episode':effective['source_episode'],'source_override_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'distractor_count':len(items),'property_checks':checks,'table_source_path':source_table,'table_runtime_path':table,'physics':'visual_only_no_collisions'}
 g['hard_plan']=plan
 # USD composition invalidates PhysX tensor views; reinitialize views in the same stage/process.
 import torch
 g['env'].sim.sim.reset();g['env'].sim_step(render=False);torch.cuda.synchronize()
 g['hard_stage_report']['same_stage_physics_views_reinitialized']=True

class MeshGuard:
 """Actual visible triangle meshes checked at every physical step."""
 def __init__(self,c,plan):
  from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import visual_mesh,rigid_matrix,world_bounds
  self.c=c;self.meshes={};self.obstacles=[];self.pose_sources={o.prim_path:('task',name) for name,o in c.rigid.items()}
  for o in c.rigid.values():self.meshes[o.prim_path]=visual_mesh(c.stage,o.prim_path)[0]
  # Exclude separately moving child links when baking each link mesh.
  robot_paths=[str(p.GetPath()) for p in c.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False and '/robot' in str(p.GetPath()).lower()]
  for path in robot_paths:
   try:
    self.meshes[path]=visual_mesh(c.stage,path,excluded_roots=robot_paths)[0]
    matched=False
    for asset in c.rm.robot_key:
     if path in asset.root_physx_view.link_paths[0]:
      self.pose_sources[path]=('robot',asset,list(asset.root_physx_view.link_paths[0]).index(path));matched=True;break
    assert matched,('No measured articulation link for mesh',path)
   except ValueError as e:
    if 'No visible mesh geometry' not in str(e):raise
  for item in plan['distractors']:
   path=item['prim_path'];mesh=visual_mesh(c.stage,path)[0];mat=rigid_matrix(c.stage,path,UsdGeom.XformCache());self.obstacles.append((path,mesh,mat,world_bounds(mesh,mat)))
  self.report={'passed':True,'checked_frames':0,'checked_physics_steps':0,'mesh_intersections':0,'scope':'actual visible mesh intersections at every 250 Hz physics step using measured PhysX task and articulation link poses; not continuous collision proof'}
 def path_clear(self,side,points):
  """Nominal mesh precheck; measured 250Hz guard remains authoritative."""
  from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import world_bounds,mesh_intersection
  c=self.c;asset=c.rm.robot_key[c.rm.robot_list.index(c.robots[side])];base=np.asarray(c.robots[side].entity_origin_pose)
  finger_positions=np.asarray(c.rm.get_end_effector_real_val(c.robots[side])[0],dtype=float)
  def frames(q):return c.kinematics.link_transforms(q,base,finger_positions)
  if not hasattr(self,'fk_qualification'):self.fk_qualification={}
  if side not in self.fk_qualification:
   predicted=frames(np.asarray(c.rm.get_joint(c.robots[side])[0]));measured=asset.data.body_link_pose_w[0].detach().cpu().numpy();errors=[]
   for path,source in self.pose_sources.items():
    if source[0]!='robot' or source[1] is not asset:continue
    link=path.rsplit('/',1)[1]
    if link not in predicted:continue
    pose=measured[source[2]];rot=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix();tf=predicted[link]
    errors.append((float(np.linalg.norm(tf[:3,3]-pose[:3])),float(Rotation.from_matrix(tf[:3,:3]@rot.T).magnitude())))
   qualified=bool(errors and max(x[0] for x in errors)<.002 and max(x[1] for x in errors)<.01)
   self.fk_qualification[side]=qualified;self.report.setdefault('nominal_fk_qualification',{})[side]={'qualified':qualified,'link_count':len(errors),'max_position_error_m':max((x[0] for x in errors),default=None),'max_angle_error_rad':max((x[1] for x in errors),default=None)}
  if not self.fk_qualification[side]:return True
  # Add the measured parked arm and exact table to nominal route obstacles.
  # These are planning checks only; do not alter USD/PhysX collision settings.
  obstacles=list(self.obstacles)
  measured_poses={id(a):a.data.body_link_pose_w[0].detach().cpu().numpy() for a in c.rm.robot_key}
  for other_path,other_mesh in self.meshes.items():
   other_source=self.pose_sources[other_path]
   if other_source[0]!='robot' or other_source[1] is asset:continue
   pose=measured_poses[id(other_source[1])][other_source[2]];matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix().T;matrix[3,:3]=pose[:3]
   obstacles.append((other_path,other_mesh,matrix,world_bounds(other_mesh,matrix)))
  if not hasattr(self,'planning_table'):
   from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import visual_mesh,rigid_matrix
   table_path=c.env.scene_manager._tables[0].prim_path;mesh=visual_mesh(c.stage,table_path)[0];matrix=rigid_matrix(c.stage,table_path,UsdGeom.XformCache());self.planning_table=(table_path,mesh,matrix,world_bounds(mesh,matrix))
  obstacles.append(self.planning_table)
  points=np.asarray(points);indices=np.unique(np.linspace(0,len(points)-1,min(40,len(points))).astype(int))
  for idx in indices:
   predicted=frames(points[idx])
   for path,mesh in self.meshes.items():
    source=self.pose_sources[path]
    if source[0]!='robot' or source[1] is not asset:continue
    link=path.rsplit('/',1)[1]
    if link not in predicted:continue
    tf=predicted[link];mat=np.eye(4);mat[:3,:3]=tf[:3,:3].T;mat[3,:3]=tf[:3,3];bounds=world_bounds(mesh,mat)
    for other,ob,om,bb in obstacles:
     if other==self.planning_table[0] and link in ('panda_link0','panda_link1'):continue
     if np.any(bounds[0]>bb[1]) or np.any(bb[0]>bounds[1]):continue
     if mesh_intersection(mesh,mat,ob,om):
      self.report.setdefault('nominal_route_rejections',[]).append({'link':path,'clutter':other,'waypoint':int(idx)})
      return False
  return True
 def check(self):
  from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import rigid_matrix,world_bounds,mesh_intersection
  cache=UsdGeom.XformCache();poses={id(asset):asset.data.body_link_pose_w[0].detach().cpu().numpy() for asset in self.c.rm.robot_key}
  for path,mesh in self.meshes.items():
   source=self.pose_sources[path]
   if source[0]=='task':position,rotation=self.c.pose(source[1])
   else:
    pose=poses[id(source[1])][source[2]];position=pose[:3];rotation=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
   mat=np.eye(4);mat[:3,:3]=rotation.T;mat[3,:3]=position;bounds=world_bounds(mesh,mat)
   for other,ob,om,bb in self.obstacles:
    if np.any(bounds[0]>bb[1]) or np.any(bb[0]>bounds[1]):continue
    evidence=mesh_intersection(mesh,mat,ob,om)
    if evidence:
     self.report.update(passed=False,mesh_intersections=self.report['mesh_intersections']+1,object=path,obstacle=other,evidence=evidence,frame=self.c.frames,physics_step=self.c.step)
     raise RuntimeError('Hard visual clutter intersection: '+path+' / '+other)
  self.report['checked_physics_steps']+=1
