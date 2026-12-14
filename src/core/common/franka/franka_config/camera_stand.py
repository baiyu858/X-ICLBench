"""Fit a full-size head camera to an extended native rail; accessories are visual-only."""
def align_camera_stand(stage, layout, common):
    if common.get('camera_stand',{}).get('mounting_style')=='level_table_native_flat_base':
        from .level_table_stand import ensure_level_head_camera_stand
        roots=[p for p in stage.Traverse() if '/geometry/camera_stand/' in str(p.GetPath()) and '/geometry/camera_stand/' not in str(p.GetParent().GetPath())]
        from pxr import Usd,UsdGeom,UsdPhysics
        for p in roots:
            UsdGeom.Imageable(p).CreateVisibilityAttr('invisible')
            for q in Usd.PrimRange(p):
                if q.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr(False)
                if q.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(q).CreateRigidBodyEnabledAttr(False)
        return ensure_level_head_camera_stand(stage,common)

    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import UsdGeom, Gf, Sdf
    head=common['cameras']['head'];eye=np.asarray(head['pos'],float);q=head['quat_wxyz']
    stand=common['camera_stand'];anchor=np.asarray(stand['anchor_pos_m'],float)
    mount_quat=stand['quat_wxyz']
    rail_top=float(eye[2]+stand['top_clearance_above_optical_center_m'])
    roots=[p for p in stage.Traverse() if '/geometry/camera_stand/' in str(p.GetPath())
           and '/geometry/camera_stand/' not in str(p.GetParent().GetPath())]
    if len(roots)!=1:raise RuntimeError('Expected one loaded native camera stand, got '+str(len(roots)))
    root=roots[0]
    xf=UsdGeom.Xformable(root);xf.ClearXformOpOrder()
    xf.AddTranslateOp(opSuffix='cameraAlignment').Set(Gf.Vec3d(*anchor))
    xf.AddOrientOp(opSuffix='cameraAlignment').Set(Gf.Quatf(mount_quat[0],*mount_quat[1:]))
    xf.AddScaleOp(opSuffix='cameraAlignment').Set(Gf.Vec3f(1.))
    # Source dimensions: only stretch the square rail, preserving base/camera proportions.
    shaft=stage.GetPrimAtPath(str(root.GetPath())+'/base_br/Camera_stand/第一视角铝方管_1')
    if not shaft:raise RuntimeError('Native camera stand rail not found')
    rail=UsdGeom.Xformable(shaft)
    # The original authored rail spans local Y [-.5875,-.002] after its .87 scale.
    rail_length=rail_top-anchor[2]-.002
    if rail_length<=.10:raise ValueError('Head camera rail is too short')
    rail.ClearXformOpOrder()
    rail.AddTranslateOp(opSuffix='railFit').Set(Gf.Vec3d(0,-.002,0))
    rail.AddScaleOp(opSuffix='railFit').Set(Gf.Vec3f(1.,.87*rail_length/.5855,1.))
    for suffix in ('/base_br/camera_base','/base_br/rsd455'):
        prim=stage.GetPrimAtPath(str(root.GetPath())+suffix)
        if prim:UsdGeom.Imageable(prim).CreateVisibilityAttr('invisible')
    # Remove the previous cube proxy so no second camera is displayed.
    if stage.GetPrimAtPath('/World/HeadCameraHousing'):stage.RemovePrim('/World/HeadCameraHousing')
    camera=UsdGeom.Xform.Define(stage,'/World/HeadCameraHousing')
    camera.GetPrim().GetReferences().AddReference(stand['usd'],Sdf.Path('/root/base_br/rsd455'))
    # Source housing uses X forward/Y left/Z up; USD sensors use -Z forward/Y up.
    sensor_rotation=Rotation.from_quat(np.roll(q,-1)).as_matrix()
    conversion=np.array([[0.,-1.,0.],[0.,0.,1.],[-1.,0.,0.]])
    camera_rotation=sensor_rotation@conversion
    cq=np.roll(Rotation.from_matrix(camera_rotation).as_quat(),1)
    cx=UsdGeom.Xformable(camera);cx.ClearXformOpOrder()
    cx.AddTranslateOp(opSuffix='opticalFit').Set(Gf.Vec3d(*eye))
    cx.AddOrientOp(opSuffix='opticalFit').Set(Gf.Quatf(float(cq[0]),Gf.Vec3f(*cq[1:].tolist())))
    rear=eye+sensor_rotation@np.array([0.,0.,.013])
    def cube(path,center,size):
        obj=UsdGeom.Cube.Define(stage,path);obj.CreateSizeAttr(1.)
        obj.CreateDisplayColorAttr([Gf.Vec3f(.045,.045,.045)])
        tr=UsdGeom.Xformable(obj);tr.ClearXformOpOrder()
        tr.AddTranslateOp().Set(Gf.Vec3d(*center));tr.AddScaleOp().Set(Gf.Vec3f(*size))
    cube('/World/HeadCameraBoom',[anchor[0],(anchor[1]+rear[1])/2,rail_top],
         [.025,abs(rear[1]-anchor[1])+.025,.025])
    cube('/World/HeadCameraBracket',[rear[0],rear[1],(rear[2]+rail_top)/2],
         [.020,.020,max(.020,rail_top-rear[2])])
    table=common['table'];top=table['center_m'][2]+table['size_m'][2]/2
    edge_y=table['center_m'][1]-table['size_m'][1]/2
    cube('/World/HeadCameraTableClamp',[anchor[0],(anchor[1]+edge_y)/2,top-.040],
         [.10,abs(edge_y-anchor[1])+.10,.04])
    # Disable source physics on both visual instances, including referenced camera meshes.
    from pxr import Usd,UsdPhysics
    disabled=0
    for inst in (root,camera.GetPrim()):
        for prim in Usd.PrimRange(inst):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False);disabled+=1
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    report=dict(version='rail_only_extension_single_camera_v2',native_prim=str(root.GetPath()),
        anchor_m=anchor.tolist(),scale=[1.,1.,1.],rail_length_m=rail_length,
        optical_center_m=eye.tolist(),optical_quat_wxyz=list(q),housing_prim=str(camera.GetPath()),
        housing_asset=stand['usd'],housing_source_prim='/root/base_br/rsd455',
        camera_size_preserved=True,hidden_native_camera=True,disabled_source_colliders=disabled,
        collision='visual only; source instance colliders explicitly disabled')
    for item in layout.setdefault('Geometry',{}).get('camera_stand',[]):
        item.update(default_pos=anchor.tolist(),default_ori=list(mount_quat),scale=[1.,1.,1.])
    return report


def ensure_head_camera_stand(stage, layout, common):
    if common.get('camera_stand',{}).get('mounting_style')=='level_table_native_flat_base':
        from .level_table_stand import ensure_level_head_camera_stand
        roots=[p for p in stage.Traverse() if '/geometry/camera_stand/' in str(p.GetPath()) and '/geometry/camera_stand/' not in str(p.GetParent().GetPath())]
        from pxr import Usd,UsdGeom,UsdPhysics
        for p in roots:
            UsdGeom.Imageable(p).CreateVisibilityAttr('invisible')
            for q in Usd.PrimRange(p):
                if q.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr(False)
                if q.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(q).CreateRigidBodyEnabledAttr(False)
        return ensure_level_head_camera_stand(stage,common)

    """Load and align the common head stand even when a task has no native prop.

    Keep the historical no-stand behavior only for snapshots without camera_stand.
    Geometry is visual-only; never alter the head sensor or robot physics.
    """
    from pxr import UsdGeom, UsdPhysics
    spec=common.get('camera_stand')
    if not spec:
        return None
    roots=[p for p in stage.Traverse() if '/geometry/camera_stand/' in str(p.GetPath())
           and '/geometry/camera_stand/' not in str(p.GetParent().GetPath())]
    created=not roots
    if created:
        root=UsdGeom.Xform.Define(stage,'/World/geometry/camera_stand/common')
        if not root.GetPrim().GetReferences().AddReference(spec['usd']):
            raise RuntimeError('Cannot load configured head-camera stand: '+spec['usd'])
    layout.setdefault('Geometry',{}).setdefault('camera_stand',[{
        'category':'camera_stand','category_idx':0,'label':'head_camera_stand',
        'usd_path':spec['usd'],'relative_plane':'Ground'}])
    report=align_camera_stand(stage,layout,common)
    # The source Geometry USD contains collision APIs. Disable them explicitly
    # on this instance so the visual accessory cannot change task physics.
    disabled=0
    root=stage.GetPrimAtPath(report['native_prim'])
    from pxr import Usd
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False);disabled+=1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    report.update(created=created,asset=spec['usd'],disabled_source_colliders=disabled,
                  collision='visual only; source instance colliders explicitly disabled')
    return report
