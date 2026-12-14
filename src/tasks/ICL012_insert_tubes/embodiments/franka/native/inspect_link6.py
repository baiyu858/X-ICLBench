from pxr import Usd,UsdGeom,UsdPhysics
actor=c.stage.GetPrimAtPath('/World/envs/env_0/robot1/panda_link6')
for prim in Usd.PrimRange(actor,Usd.TraverseInstanceProxies()):
 print('LINK6_PRIM',str(prim.GetPath()),prim.GetTypeName(),prim.HasAPI(UsdPhysics.CollisionAPI),flush=True)
