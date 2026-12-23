"""Reuse the immutable camera stand while reading its live stage state."""
def ensure_stand(stage, common):
    from pxr import Usd, UsdGeom, UsdPhysics
    from franka_config.icl010_head_stand import ensure_icl010_head_camera_stand
    stand = stage.GetPrimAtPath('/World/CameraStand')
    if not stand:
        return ensure_icl010_head_camera_stand(stage, common)
    assert common['camera_stand']['mounting_style'] == 'level_table_native_flat_base'
    for path in ['/World/CameraStandClamp', '/World/HeadCameraHousing',
                 '/World/HeadCameraBoom', '/World/CameraStandTopMount']:
        assert not stage.GetPrimAtPath(path), path
    bases = []
    colliders = 0
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
    for prim in Usd.PrimRange(stand):
        path = str(prim.GetPath())
        if prim.IsA(UsdGeom.Mesh) and (path.endswith('/base/Mesh_1') or path.endswith('/Fixed_Mounting_Base/Mesh_0')):
            bases.append(cache.ComputeWorldBound(prim.GetParent()).ComputeAlignedRange().GetMin()[2])
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            assert not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(), path
            colliders += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            assert not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get(), path
    assert len(bases) == 2
    support = common['table']['center_m'][2] + common['table']['size_m'][2] / 2
    assert abs(min(bases) - support) < 1e-6
    return dict(style=common['camera_stand']['mounting_style'], native_prim=str(stand.GetPath()),
                reused_existing=True, stage_readback_passed=True, base_bottom_z_m=min(bases),
                support_surface_z_m=support, disabled_source_colliders=colliders,
                extra_top_mount=False, extra_head_housing=False, added_clamp=False,
                head_sensor_pose_changed=False, usd=common['camera_stand']['usd'])
