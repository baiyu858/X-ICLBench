"""ICL010 current head stand: native post and table-edge clamp, no added top bar.

The source spawner below is retained verbatim. The shared adapter reads the
public hardware config, fits the clamp to this task's table, and disables source
colliders. It never creates a head-camera housing or changes camera optics.
"""
from pathlib import Path
import hashlib

REFERENCE_SOURCE_SHA256='abf308176833febb6015c55e818cac3a01696619776e2a5d38738756fe9f8b92'

def _spawn_legacy_camera_stand(stage,sim_utils,cfg,head):
 from pxr import UsdGeom,Gf
 anchor=cfg['anchor_pos_m'];top=head['pos'][2]+cfg['top_clearance_above_optical_center_m'];height=top-anchor[2]
 # Native local -Y becomes world +Z under the default RoboDojo -90 degree X rotation.
 scale=(1.,height/cfg['native_height_m'],1.)
 sp=sim_utils.UsdFileCfg(usd_path=cfg['usd'],scale=scale)
 sp.func('/World/CameraStand',sp,translation=tuple(anchor),orientation=tuple(cfg['quat_wxyz']))
 # Clamp bridges the rear of the native base to the table edge.
 clamp=sim_utils.CuboidCfg(size=(.12,.18,.025),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.045,.045,.045),roughness=.6))
 clamp.func('/World/CameraStandClamp',clamp,translation=(0.,-.60,.7775))
 return {'usd':cfg['usd'],'source':cfg['source'],'anchor_pos_m':anchor,'quat_wxyz':cfg['quat_wxyz'],'scale':list(scale),'extension':'native vertical rail adjusted to camera height; no added top mount','rail_top_z_m':top,'collision':'visual-only, matching default RoboDojo GeometryObject collision=False'}


def spawn_camera_stand(stage,sim_utils,cfg,head):
    if cfg.get('mounting_style')=='level_table_native_flat_base':
        from .level_table_stand import spawn_level_stand
        return spawn_level_stand(stage,sim_utils,cfg,head,cfg['support_surface_z_m'])
    return _spawn_legacy_camera_stand(stage,sim_utils,cfg,head)

def ensure_icl010_head_camera_stand(stage, common, sim_utils=None):
    if common.get('camera_stand',{}).get('mounting_style')=='level_table_native_flat_base':
        from .level_table_stand import ensure_level_head_camera_stand
        return ensure_level_head_camera_stand(stage,common,sim_utils)
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    cfg=common['camera_stand'];head=common['cameras']['head'];table=common['table']
    wrong=['/World/HeadCameraHousing','/World/HeadCameraBoom','/World/HeadCameraBracket','/World/CameraStandTopMount']
    if any(stage.GetPrimAtPath(path) for path in wrong):
        raise RuntimeError('Legacy head housing/boom geometry present; start a fresh ICL010-style scene')
    if stage.GetPrimAtPath('/World/CameraStand'):
        raise RuntimeError('ICL010-style stand already exists; do not create duplicate hardware')
    if sim_utils is None:
        import isaaclab.sim as sim_utils
    report=spawn_camera_stand(stage,sim_utils,cfg,head)
    # Match ICL010 exactly at the current common table; derive placement when a
    # different task changes its tabletop. Dimensions remain ICL010 appearance.
    clamp_size=[.12,.18,.025]
    clamp_pos=[head['pos'][0],table['center_m'][1]-table['size_m'][1]/2-.05,
               table['center_m'][2]+table['size_m'][2]/2+clamp_size[2]/2]
    clamp=UsdGeom.Xformable(stage.GetPrimAtPath('/World/CameraStandClamp'))
    translation=next(op for op in clamp.GetOrderedXformOps() if op.GetOpType()==UsdGeom.XformOp.TypeTranslate)
    translation.Set(Gf.Vec3d(*clamp_pos))
    disabled=0
    for root in ['/World/CameraStand','/World/CameraStandClamp']:
        prim=stage.GetPrimAtPath(root)
        if not prim:raise RuntimeError('Missing ICL010 stand component: '+root)
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False);disabled+=1
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr(False)
    report.update(style='icl010_native_post_clamp_no_added_top_mount',native_prim='/World/CameraStand',
        extra_top_mount=False,clamp_prim='/World/CameraStandClamp',
        clamp_pos_m=clamp_pos,clamp_size_m=clamp_size,extra_head_housing=False,
        disabled_source_colliders=disabled,collision='visual-only; source colliders explicitly disabled',
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reference_source_sha256=REFERENCE_SOURCE_SHA256)
    return report
