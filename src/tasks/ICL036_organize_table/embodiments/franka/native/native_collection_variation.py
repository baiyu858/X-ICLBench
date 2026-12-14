"""Task-only collection variations. Never override shared Franka hardware."""
import json, math
from pathlib import Path

STYLES=['red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue']
PALETTES={
 'red_white_diamond':([.62,.12,.12],[.94,.91,.84]),
 'sage_white_woven':([.40,.53,.40],[.88,.90,.82]),
 'yellow_white_woven':([.78,.63,.20],[.95,.92,.79]),
 'beige':([.72,.65,.51],[.84,.78,.65]),
 'purple':([.40,.22,.52],[.59,.40,.66]),
 'blue':([.15,.36,.59],[.32,.52,.72])}

def make_texture(style,path):
    from PIL import Image,ImageDraw
    a,b=PALETTES[style];a=tuple(round(x*255) for x in a);b=tuple(round(x*255) for x in b)
    im=Image.new('RGB',(512,512),a);d=ImageDraw.Draw(im)
    if style=='red_white_diamond':
        for x in range(-64,576,64):
            for y in range(-64,576,64):d.polygon([(x,y+32),(x+32,y),(x+64,y+32),(x+32,y+64)],fill=b)
    elif style.endswith('woven'):
        for x in range(0,512,16):d.line((x,0,x,512),fill=b,width=3)
        for y in range(0,512,16):d.line((0,y,512,y),fill=b,width=3)
    else:
        for y in range(0,512,8):d.line((0,y,512,y),fill=b,width=1)
    im.save(path)

def apply_variation(env,common,spec,out,visuals):
    """Author lights, material and static USD clutter, plus planner proxies."""
    if spec['split']=='clean':
        env._icl036_collection_clutter=[]
        return dict(split='clean',layout_only=True)
    import numpy as np
    from pxr import Usd,UsdGeom,UsdShade,UsdLux,UsdPhysics,Gf,Sdf
    stage=env.scene_manager.stage;root='/World/ICL036Collection'
    UsdGeom.Xform.Define(stage,root)
    style=spec['table_style'];tex=Path(spec['table_texture'])
    mat=UsdShade.Material.Define(stage,root+'/TableMaterial')
    shader=UsdShade.Shader.Define(stage,root+'/TableMaterial/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.7)
    image=UsdShade.Shader.Define(stage,root+'/TableMaterial/Texture');image.CreateIdAttr('UsdUVTexture')
    image.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex)))
    image.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    uv=UsdShade.Shader.Define(stage,root+'/TableMaterial/UV');uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    image.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(),'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    table_prim=stage.GetPrimAtPath(visuals['table_path'])
    if not table_prim.IsValid():raise RuntimeError('Native table material target not found')
    UsdShade.MaterialBindingAPI.Apply(table_prim).Bind(mat,UsdShade.Tokens.strongerThanDescendants)
    # Lighting changes are task appearance, not camera/robot settings.
    color=spec['light_rgb'];factor=spec['light_intensity_factor'];changed=[]
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdLux.LightAPI):
            api=UsdLux.LightAPI(prim);old=api.GetIntensityAttr().Get()
            if old is not None:api.GetIntensityAttr().Set(float(old)*factor)
            api.GetColorAttr().Set(Gf.Vec3f(*color));changed.append(str(prim.GetPath()))
    if not changed:raise RuntimeError('No native scene lights found for hard variation')
    # Visible background behind the table, outside the arm work corridor.
    backdrop=UsdGeom.Cube.Define(stage,root+'/Backdrop');backdrop.CreateSizeAttr(1.)
    xf=UsdGeom.Xformable(backdrop.GetPrim());xf.AddTranslateOp().Set(Gf.Vec3d(0,.70,1.15));xf.AddScaleOp().Set(Gf.Vec3f(2.,.01,.75))
    backdrop.CreateDisplayColorAttr([Gf.Vec3f(*spec['background_rgb'])])
    top=common['table']['center_m'][2]+common['table']['size_m'][2]/2
    boxes=[];record=[]
    for i,item in enumerate(spec['clutter']):
        path=root+'/Clutter_'+str(i);body=UsdGeom.Xform.Define(stage,path)
        visual=stage.DefinePrim(path+'/Visual','Xform');visual.GetReferences().AddReference(item['usd'])
        # Remove inherited dynamic/contact behavior from visual copies only.
        for prim in Usd.PrimRange(visual,Usd.TraverseInstanceProxies()):
            if prim.IsInstanceProxy():continue
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        xf=UsdGeom.Xformable(body.GetPrim());xf.AddScaleOp().Set(Gf.Vec3f(*item['scale']))
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
        bounds=cache.ComputeWorldBound(body.GetPrim()).ComputeAlignedRange()
        lo=np.asarray(bounds.GetMin());hi=np.asarray(bounds.GetMax())
        if not np.isfinite(np.r_[lo,hi]).all() or np.any(hi<=lo):raise RuntimeError('Invalid clutter bounds: '+item['name'])
        target=np.array([*item['xy'],top+.002]);shift=target-np.r_[(lo[:2]+hi[:2])/2,lo[2]]
        xf.AddTranslateOp().Set(Gf.Vec3d(*shift))
        # Set explicit transform order: translate first in world, scale in local.
        ops=xf.GetOrderedXformOps();xf.SetXformOpOrder([ops[1],ops[0]])
        lo+=shift;hi+=shift;center=(lo+hi)/2;dims=hi-lo
        if np.any(dims[:2]>.13):raise RuntimeError('Clutter exceeds protected peripheral slot: '+item['name'])
        half=np.asarray(common['table']['size_m'][:2])/2;tc=np.asarray(common['table']['center_m'][:2])
        if np.any(lo[:2]<tc-half+.01) or np.any(hi[:2]>tc+half-.01):raise RuntimeError('Clutter off table')
        cube=UsdGeom.Cube.Define(stage,path+'/StaticCollider');cube.CreateSizeAttr(1.)
        cx=UsdGeom.Xformable(cube.GetPrim());cx.AddTranslateOp().Set(Gf.Vec3d(*(center/np.asarray(item['scale']))));cx.AddScaleOp().Set(Gf.Vec3f(*(dims/np.asarray(item['scale']))))
        # Collider lives under transformed parent; use a world-level sibling instead.
        stage.RemovePrim(path+'/StaticCollider')
        cube=UsdGeom.Cube.Define(stage,root+'/Collider_'+str(i));cube.CreateSizeAttr(1.)
        cx=UsdGeom.Xformable(cube.GetPrim());cx.AddTranslateOp().Set(Gf.Vec3d(*center));cx.AddScaleOp().Set(Gf.Vec3f(*dims))
        cube.MakeInvisible();UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        boxes.append(dict(name=item['name'],center=center.tolist(),dims=dims.tolist()))
        record.append(dict(item,world_bounds=[lo.tolist(),hi.tolist()],collider='static conservative world AABB'))
    env._icl036_collection_clutter=boxes
    report=dict(split='hard',table_style=style,table_texture=str(tex),light_rgb=color,light_intensity_factor=factor,lights=changed,background_rgb=spec['background_rgb'],clutter=record)
    (Path(out)/'hard_variation_used.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
