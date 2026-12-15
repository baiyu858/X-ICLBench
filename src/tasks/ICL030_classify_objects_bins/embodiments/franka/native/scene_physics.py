"""Reproduce the source episode's documented analytic basket / pen hull contacts."""
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
WALLS=[('bottom',[0,0,-.0355],[.252,.168,.006]),('left',[-.122,0,0],[.008,.168,.077]),('right',[.122,0,0],[.008,.168,.077]),('front',[0,-.08,0],[.236,.008,.077]),('back',[0,.08,0],[.236,.008,.077])]
def apply(stage,path,label):
 root=stage.GetPrimAtPath(path)
 if label.startswith('basket'):
  for p in Usd.PrimRange(root):
   if p.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
  for name,center,dims in WALLS:
   cube=UsdGeom.Cube.Define(stage,path+'/ICL030Collision/'+name);cube.CreateSizeAttr(1.);xf=UsdGeom.Xformable(cube);xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(*center));xf.AddScaleOp().Set(Gf.Vec3f(*dims));cube.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True);ph=PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim());ph.CreateContactOffsetAttr(.002);ph.CreateRestOffsetAttr(0.)
 elif label.startswith('cat'):
  props=PhysxSchema.PhysxRigidBodyAPI.Apply(root);props.CreateSolverPositionIterationCountAttr(32);props.CreateSolverVelocityIterationCountAttr(8)
  if label.startswith('cat1_'):
   for p in Usd.PrimRange(root):
    if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')
