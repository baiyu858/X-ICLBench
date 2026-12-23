"""Visual-only filled shoe targets with redundant contrast on patterned cloths."""
COLORS={'left':[.95,.025,.38],'right':[.43,.92,.035]}
SIZE_M=[.35,.16]

def create_target_region(stage,path,position,yaw_deg,side):
    from pxr import UsdGeom,UsdShade,Sdf,Gf
    root=UsdGeom.Xform.Define(stage,path)
    root.AddTranslateOp().Set(Gf.Vec3d(*position));root.AddRotateZOp().Set(float(yaw_deg))
    def polygon(name,vertices,color):
        mesh=UsdGeom.Mesh.Define(stage,path+'/'+name)
        mesh.CreatePointsAttr(vertices);mesh.CreateFaceVertexCountsAttr([len(vertices)])
        mesh.CreateFaceVertexIndicesAttr(list(range(len(vertices))));mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True);mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        mat=UsdShade.Material.Define(stage,path+'/Looks/'+name)
        shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface');shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.9)
        shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    def rectangle(name,width,height,z,color):
        polygon(name,[(-width/2,-height/2,z),(width/2,-height/2,z),(width/2,height/2,z),(-width/2,height/2,z)],color)
    rectangle('BlackBorder',.35,.16,.001,[.012,.012,.012])
    rectangle('WhiteBorder',.344,.154,.0013,[1.,1.,1.])
    rectangle('FilledRegion',.336,.146,.0016,COLORS[side])
    # Visible beyond the 26cm shoe's toe, even after a centered placement.
    polygon('ToeArrowWhite',[(.13,-.035,.0019),(.168,0,.0019),(.13,.035,.0019)],[1.,1.,1.])
    polygon('ToeArrowBlack',[(.136,-.025,.0022),(.161,0,.0022),(.136,.025,.0022)],[.012,.012,.012])
    return {'side':side,'style':'opaque_filled_color_double_contrast_border','fill_rgb':COLORS[side],
            'size_m':SIZE_M,'toe_axis_local':[1,0,0],'physics_modified':False,'collision':False}
