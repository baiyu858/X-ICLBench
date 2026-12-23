"""Use ICL010's authoritative stand appearance; no extra head-camera housing."""
from pathlib import Path
import hashlib
import importlib.util
import inspect

REFERENCE = Path(__file__).resolve().parents[1]/'native_tasks/icl010_shoebox_fast_v22/icl010_camera_stand.py'

def reference_function():
    spec=importlib.util.spec_from_file_location('icl005_icl010_stand_reference',REFERENCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.spawn_camera_stand

def stand_spec(common):
    if common.get('camera_stand',{}).get('mounting_style')=='level_table_native_flat_base':
        return {'variant':'level_table_native_flat_base','added_clamp':False,'native_flat_base':True,'support_surface_z_m':common['table']['center_m'][2]+common['table']['size_m'][2]/2,'head_sensor_pose_changed':False}

    stand=common['camera_stand'];head=common['cameras']['head'];table=common['table']
    top=head['pos'][2]+stand['top_clearance_above_optical_center_m']
    table_top=table['center_m'][2]+table['size_m'][2]/2
    edge=table['center_m'][1]-table['size_m'][1]/2
    return {'variant':'icl010_no_extra_bar_v2','source':str(REFERENCE),
        'source_function_sha256':hashlib.sha256(inspect.getsource(reference_function()).encode()).hexdigest(),
        'usd':stand['usd'],'asset_sha256':hashlib.sha256(Path(stand['usd']).read_bytes()).hexdigest(),
        'anchor_pos_m':stand['anchor_pos_m'],'quat_wxyz':stand['quat_wxyz'],
        'scale':[1.,(top-stand['anchor_pos_m'][2])/stand['native_height_m'],1.],
        'rail_top_z_m':top,'extra_top_mount':False,'clamp_center_m':[table['center_m'][0],edge-.05,table_top+.0125],
        'clamp_size_m':[.12,.18,.025],'extra_head_housing':False,
        'head_sensor_pose_changed':False}

def spawn_stand(stage,sim_utils,common):
    if common.get('camera_stand',{}).get('mounting_style')=='level_table_native_flat_base':
        from franka_config.level_table_stand import ensure_level_head_camera_stand
        return ensure_level_head_camera_stand(stage,common,sim_utils)

    from pxr import Usd,UsdGeom,UsdPhysics,Gf
    required=('/World/CameraStand','/World/CameraStandClamp')
    if any(stage.GetPrimAtPath(p) for p in required):raise RuntimeError('ICL010 stand already exists')
    if any('/geometry/camera_stand/' in str(p.GetPath()) for p in stage.Traverse()):
        raise RuntimeError('Remove the task-native camera_stand prop before spawning ICL010 stand')
    if any(stage.GetPrimAtPath('/World/'+p) for p in ('HeadCameraHousing','HeadCameraBoom','HeadCameraBracket','HeadCameraTableClamp','CameraStandTopMount')):
        raise RuntimeError('Legacy head-camera appearance must not coexist with the ICL010 stand')
    expected=stand_spec(common)
    from franka_config.icl010_head_stand import ensure_icl010_head_camera_stand
    record=ensure_icl010_head_camera_stand(stage,common,sim_utils=sim_utils)
    # Preserve ICL010 clamp dimensions/offsets while following this task's common table edge.
    clamp=UsdGeom.Xformable(stage.GetPrimAtPath('/World/CameraStandClamp'))
    translate=next(op for op in clamp.GetOrderedXformOps() if op.GetOpType()==UsdGeom.XformOp.TypeTranslate)
    translate.Set(Gf.Vec3d(*expected['clamp_center_m']))
    disabled=0
    for path in required:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False);disabled+=1
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    enabled=[str(p.GetPath()) for path in required for p in Usd.PrimRange(stage.GetPrimAtPath(path))
             if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    if enabled:raise RuntimeError('Stand has active collision shapes: '+str(enabled))
    return {**record,**expected,'prims':list(required),'disabled_source_colliders':disabled,
            'active_colliders':enabled,'collision':'visual-only; all instance colliders disabled',
            'gpu_visibility_validation':'pending'}
