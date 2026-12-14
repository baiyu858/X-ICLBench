"""Procedural receiver geometry and finger-driven food tongs.
Tong jaws are collision shapes of the native finger rigid bodies, not teleporters.
"""
import math

def cube(stage,path,center,size,color,collision=True):
    from pxr import UsdGeom,UsdPhysics,Gf
    p=UsdGeom.Cube.Define(stage,path);p.CreateSizeAttr(1.)
    p.AddTranslateOp().Set(Gf.Vec3d(*center));p.AddScaleOp().Set(Gf.Vec3f(*size))
    p.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:UsdPhysics.CollisionAPI.Apply(p.GetPrim())
    return p

def install_tongs(stage,cfg):
    from pxr import UsdShade,UsdPhysics,PhysxSchema
    material=UsdShade.Material.Define(stage,'/World/Materials/TongContact')
    api=UsdPhysics.MaterialAPI.Apply(material.GetPrim());api.CreateStaticFrictionAttr(1.5);api.CreateDynamicFrictionAttr(1.2);api.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr('max')
    paths=[]
    for side in ('left','right'):
        for finger in ('panda_leftfinger','panda_rightfinger'):
            root=f'/World/Robot_{side}/{finger}'
            if not stage.GetPrimAtPath(root).IsValid():raise RuntimeError('Missing finger '+root)
            jaw=cube(stage,root+'/FoodTongJaw',cfg['jaw_center_local_m'],cfg['jaw_size_m'],(.75,.025,.045))
            UsdShade.MaterialBindingAPI.Apply(jaw.GetPrim()).Bind(material,materialPurpose='physics')
            paths.append(str(jaw.GetPath()))
    return {'mode':cfg['mode'],'jaw_prim_paths':paths,'object_attachment':False,
            'actuation':'native two finger joints','loose_tool_pickup':False,
            'planner_includes_tool':False,'geometry':cfg}

def create_receivers(stage,cfg,sim_utils):
    from pxr import UsdGeom,UsdPhysics,Gf
    top=cfg['table']['center'][2]+cfg['table']['size'][2]/2
    for side,r in cfg['receivers'].items():
        x,y=r['center_xy_m'];radius=r['radius_m'];col=r['color_rgb'];root='/World/Receiver_'+side
        cyl=UsdGeom.Cylinder.Define(stage,root+'/Base');cyl.CreateRadiusAttr(radius);cyl.CreateHeightAttr(.01)
        cyl.AddTranslateOp().Set(Gf.Vec3d(x,y,top+.005));cyl.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        # A single closed annular mesh removes the visible seams of the old 32 cubes.
        n=96;inner=radius-.012;outer=radius+.002;z0=top+.01;z1=z0+r['wall_height_m']
        points=[Gf.Vec3f(x+rr*math.cos(2*math.pi*i/n),y+rr*math.sin(2*math.pi*i/n),z)
                for z,rr in ((z0,inner),(z0,outer),(z1,inner),(z1,outer)) for i in range(n)]
        faces=[]
        for first,second in ((0,n),(n,3*n),(3*n,2*n),(2*n,0)):
            for i in range(n):
                j=(i+1)%n
                faces.extend((first+i,first+j,second+j,second+i))
        rim=UsdGeom.Mesh.Define(stage,root+'/SmoothRim')
        rim.CreatePointsAttr(points);rim.CreateFaceVertexCountsAttr([4]*(4*n));rim.CreateFaceVertexIndicesAttr(faces)
        rim.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        UsdPhysics.CollisionAPI.Apply(rim.GetPrim())
        if r.get('visual_usd'):
            asset=stage.DefinePrim(root+'/VisualAsset','Xform')
            if not asset.GetReferences().AddReference(r['visual_usd']):raise RuntimeError('Receiver visual USD unavailable: '+r['visual_usd'])
            xf=UsdGeom.Xformable(asset)
            xf.AddTranslateOp().Set(Gf.Vec3d(x,y,top+.01))
            s=float(r.get('visual_scale',2*radius/.15));xf.AddScaleOp().Set(Gf.Vec3f(s,s,s))
            rim.MakeInvisible();cyl.MakeInvisible()
