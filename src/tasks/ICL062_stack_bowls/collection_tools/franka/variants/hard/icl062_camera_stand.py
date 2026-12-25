"""Current shared ICL010 native post and clamp; no added top bar or housing."""
from pathlib import Path

from franka_config import icl010_head_stand

SOURCE = Path(icl010_head_stand.__file__).resolve()

def spawn_stand(stage,common):
    if common.get('camera_stand',{}).get('mounting_style')=='level_table_native_flat_base':
        from franka_config.level_table_stand import ensure_level_head_camera_stand
        return ensure_level_head_camera_stand(stage,common)

    from pxr import Usd,UsdPhysics
    from franka_config.icl010_head_stand import ensure_icl010_head_camera_stand
    if any('/geometry/camera_stand/' in str(p.GetPath()) for p in stage.Traverse()):
        raise RuntimeError('Duplicate native camera stand detected')
    report=ensure_icl010_head_camera_stand(stage,common)
    roots=['/World/CameraStand','/World/CameraStandClamp']
    forbidden=['/World/CameraStandTopMount','/World/HeadCameraHousing',
               '/World/HeadCameraBoom','/World/HeadCameraBracket','/World/HeadCameraTableClamp']
    if any(stage.GetPrimAtPath(path) for path in forbidden):
        raise RuntimeError('Unexpected added head-camera bar or housing')
    active=[]
    for path in roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():active.append(str(prim.GetPath()))
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():active.append(str(prim.GetPath()))
    if active:raise RuntimeError('Stand introduced active physics: '+str(active))
    report.update(version='icl010_stand_post_clamp_no_top_mount_v2',source_code=str(SOURCE),
        prims=roots,extra_top_mount=False,active_physics_prims=active,sensor_configuration_changed=False)
    return report
