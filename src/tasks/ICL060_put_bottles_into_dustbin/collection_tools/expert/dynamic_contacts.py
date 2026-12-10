"""Candidate native dynamic contacts; does not modify source layers or shaders."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def configure(stage, root_path, *, mass_kg=0.1, rest_offset_m=0.0, decomposition=True):
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    root = stage.GetPrimAtPath(root_path)
    shapes = []
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if not prim.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        supported = (UsdGeom.Mesh, UsdGeom.Cube, UsdGeom.Cylinder, UsdGeom.Sphere, UsdGeom.Capsule, UsdGeom.Cone)
        if not any((prim.IsA(kind) for kind in supported)):
            raise ValueError('Unsupported visible collision geometry: ' + str(prim.GetPath()))
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexDecomposition' if decomposition else 'convexHull')
            api = (PhysxSchema.PhysxConvexDecompositionCollisionAPI if decomposition else PhysxSchema.PhysxConvexHullCollisionAPI).Apply(prim)
            if decomposition:
                api.CreateMaxConvexHullsAttr(32)
                api.CreateVoxelResolutionAttr(400000)
                api.CreateShrinkWrapAttr(True)
            api.CreateHullVertexLimitAttr(64 if decomposition else 256)
            api.CreateMinThicknessAttr(0.0)
        contact = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        contact.CreateContactOffsetAttr(max(0.002, rest_offset_m + 0.002))
        contact.CreateRestOffsetAttr(rest_offset_m)
        shapes.append(str(prim.GetPath()))
    if not shapes:
        raise ValueError('No complete visible collision geometry: ' + root_path)
    body = UsdPhysics.RigidBodyAPI.Apply(root)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass_kg)
    solver = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
    solver.CreateSleepThresholdAttr(0.0)
    solver.CreateStabilizationThresholdAttr(0.0)
    solver.CreateSolverPositionIterationCountAttr(64)
    solver.CreateSolverVelocityIterationCountAttr(16)
    return dict(mode='dynamic_rigid_body', rigid_body=root_path, mass_kg=mass_kg, collision_shapes=shapes, approximation='convexDecomposition' if decomposition else 'convexHull', rest_offset_m=rest_offset_m, kinematic=False)
