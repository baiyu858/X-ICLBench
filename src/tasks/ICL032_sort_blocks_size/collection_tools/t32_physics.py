"""Explicit contact solver quality for centimetre-sized T32 blocks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def configure_block_contacts(stage, objects):
    from pxr import PhysxSchema, Usd, UsdPhysics
    report = {}
    for (name, obj) in objects.items():
        root = stage.GetPrimAtPath(obj.prim_path)
        if not root:
            raise RuntimeError(f'Missing physical T32 block: {name}')
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
        body.CreateSolverPositionIterationCountAttr(32)
        body.CreateSolverVelocityIterationCountAttr(8)
        body.CreateSleepThresholdAttr(5e-05)
        colliders = []
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            collider = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collider.CreateContactOffsetAttr(0.001)
            collider.CreateRestOffsetAttr(0.0)
            colliders.append(str(prim.GetPath()))
        if not colliders:
            raise RuntimeError(f'T32 block has no physical collider: {name}')
        report[name] = dict(solver_position_iterations=32, solver_velocity_iterations=8, sleep_threshold=5e-05, contact_offset_m=0.001, rest_offset_m=0.0, colliders=colliders, mass_friction_restitution_preserved=True)
    return report
