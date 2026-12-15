"""Approved native flat base on a level table; upper camera geometry is invariant."""
STYLE='level_table_native_flat_base'
def spawn_level_stand(stage,sim_utils,cfg,head,support_z):
 from pxr import Usd,UsdGeom,UsdPhysics,Gf
 from .icl010_head_stand import _spawn_legacy_camera_stand
 if stage.GetPrimAtPath('/World/CameraStand'):raise RuntimeError('Camera stand already exists')
 r=_spawn_legacy_camera_stand(stage,sim_utils,cfg,head)
 stage.RemovePrim('/World/CameraStandClamp')
 stand=stage.GetPrimAtPath('/World/CameraStand');cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
 def bbox(p):
  b=cache.ComputeWorldBound(p).ComputeAlignedRange();return b.GetMin()[2],b.GetMax()[2]
 bases=[];rail=None;upper=[]
 for q in Usd.PrimRange(stand):
  path=str(q.GetPath())
  if q.IsA(UsdGeom.Mesh):
   if path.endswith('/base/Mesh_1') or path.endswith('/Fixed_Mounting_Base/Mesh_0'):bases.append(q.GetParent())
   if q.GetName()=='Mesh_2':rail=q.GetParent()
   if '/camera_base/' in path or '/rsd455/' in path:upper.append((q,UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
 assert len(bases)==2 and rail is not None
 bottom=min(bbox(p)[0] for p in bases);table_top=support_z;lift=table_top-bottom
 def world_change(p,a):
  xf=UsdGeom.Xformable(p);world=xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default());parent=UsdGeom.Xformable(p.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default());xf.ClearXformOpOrder();xf.AddTransformOp().Set(world*a*parent.GetInverse())
 for p in bases:world_change(p,Gf.Matrix4d().SetTranslate(Gf.Vec3d(0,0,lift)))
 low,high=bbox(rail);ratio=(high-low-lift)/(high-low);assert ratio>0
 a=Gf.Matrix4d().SetScale(Gf.Vec3d(1,1,ratio));a.SetRow(3,Gf.Vec4d(0,0,high*(1-ratio),1));world_change(rail,a)
 assert all(Gf.IsClose(before,UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),1e-8) for q,before in upper)
 cache.Clear()
 base_bottom=min(bbox(p)[0] for p in bases)
 if abs(base_bottom-support_z)>1e-6:raise RuntimeError('Stand base does not touch support surface')
 disabled=0
 for p in Usd.PrimRange(stand):
  if p.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False);disabled+=1
  if p.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
 r.update(style=STYLE,native_prim='/World/CameraStand',extra_top_mount=False,extra_head_housing=False,added_clamp=False,base_lift_m=lift,rail_shortened_m=lift,support_surface_z_m=support_z,base_bottom_z_m=base_bottom,upper_camera_geometry_unchanged=True,head_sensor_pose_changed=False,disabled_source_colliders=disabled)
 return r

def ensure_level_head_camera_stand(stage,common,sim_utils=None):
 if sim_utils is None:
  import isaaclab.sim as sim_utils
 cfg=common['camera_stand'];table=common['table'];support=table['center_m'][2]+table['size_m'][2]/2
 return spawn_level_stand(stage,sim_utils,cfg,common['cameras']['head'],support)
