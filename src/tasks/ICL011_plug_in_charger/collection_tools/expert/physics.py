"""Prepare compound task bodies before the native loader starts stepping them."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager

def configure_compound_body(stage, root_path):
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError(f'Missing task rigid body: {root_path}')
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    disabled = []
    colliders = {}
    for prim in Usd.PrimRange(root):
        if prim != root and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid = UsdPhysics.RigidBodyAPI(prim)
            if rigid.GetRigidBodyEnabledAttr().Get() is not False:
                disabled.append(str(prim.GetPath()))
            rigid.CreateRigidBodyEnabledAttr(False)
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        colliders[str(prim.GetPath())] = {'approximation': approximation, 'sdf_resolution': prim.GetAttribute('physxSDFMeshCollision:sdfResolution').Get()}
    if not colliders:
        raise RuntimeError(f'Task rigid body has no enabled colliders: {root_path}')
    return {'root_body': str(root.GetPath()), 'disabled_descendant_bodies': disabled, 'enabled_rigid_body_count': 1, 'colliders': colliders, 'policy': 'one native wrapper body; preserve child transforms and enabled collision meshes'}

@contextmanager
def task_object_physics(result):
    from env.scene_manager.objects.rigid import RigidObject
    original = RigidObject.__init__

    def initialize(instance, *args, **kwargs):
        original(instance, *args, **kwargs)
        label = instance.instance_config.get('label')
        if label in ('charger', 'socket'):
            report = configure_compound_body(instance.stage, instance.prim_path)
            result.setdefault('task_body_initialization', {})[label] = report
    RigidObject.__init__ = initialize
    try:
        yield
    finally:
        RigidObject.__init__ = original
