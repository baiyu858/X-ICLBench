"""Seeded, visibly varied native-table materials; visual attributes only."""
from pathlib import Path

import numpy as np

# Ordered palette gives consecutive collection seeds distinct tabletop appearances.
STYLES = {
    'ivory': ('solid', (.84,.80,.70)),
    'walnut': ('wood', (.36,.21,.12)),
    'slate_blue': ('solid', (.27,.40,.53)),
    'maple': ('wood', (.83,.67,.43)),
    'charcoal': ('solid', (.15,.18,.22)),
    'mahogany': ('wood', (.52,.23,.14)),
    'muted_teal': ('solid', (.22,.47,.46)),
    'weathered_oak': ('wood', (.58,.57,.50)),
    'clay': ('solid', (.65,.43,.32)),
    'ebony': ('wood', (.22,.15,.10)),
    'sand': ('solid', (.69,.63,.49)),
    'golden_oak': ('wood', (.66,.43,.19)),
    'red_white_check': ('pattern', (.87,.50,.50)),
    'yellow_white_diamond': ('pattern', (.95,.83,.50)),
    # Reusable tablecloth palette, based on the three supplied fabric references.
    'red_white_diamond': ('pattern', (.84,.22,.25)),
    'sage_white_woven': ('pattern', (135/255,150/255,107/255)),
    'yellow_white_woven': ('pattern', (.87,.69,.20)),
    'beige': ('solid', (0.9607843137254902, 0.8117647058823529, 0.4392156862745098)),
    'purple': ('solid', (0.611764705882353, 0.47843137254901963, 0.7607843137254902)),
    'blue': ('solid', (0.37254901960784315, 0.7529411764705882, 0.8941176470588236)),
}
# Keep the established 12-style seed sequence stable; patterns are opt-in.
DEFAULT_STYLES = tuple(STYLES)[:12]
# Shared Hard palette; keep the historical default seed sequence above intact.
HARD_TABLE_STYLES = ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven',
                     'beige', 'purple', 'blue')
DENSE_CLOTH_STYLES = frozenset(('red_white_diamond','sage_white_woven','yellow_white_woven'))
DENSE_CLOTH_VERSION = 'dense_28x22_v2'
SAGE_PALETTE_VERSION = 'sage_green_only_mild_v2'
# Slightly deepen the original green; preserve the original pale checks/thread.
SAGE_PALETTE_RGB = ((135,150,107), (.91*255,.90*255,.93*255), (.68*255,.72*255,.60*255))


def validate_config(config):
    if not isinstance(config,dict) or set(config)-{'enabled','styles'}:
        raise ValueError('Table appearance accepts enabled and styles only')
    if type(config.get('enabled',True)) is not bool:
        raise ValueError('Table appearance enabled must be boolean')
    styles=config.get('styles',list(DEFAULT_STYLES))
    if not isinstance(styles,(list,tuple)) or not styles or any(s not in STYLES for s in styles):
        raise ValueError('Unknown or empty native-table appearance styles')
    if len(set(styles))!=len(styles):raise ValueError('Table appearance styles must be unique')
    return {'enabled':config.get('enabled',True),'styles':list(styles)}


def sample_table_appearance(seed,config=None):
    if isinstance(seed,bool) or not isinstance(seed,int) or seed<0:
        raise ValueError('Appearance seed must be a nonnegative integer')
    config=validate_config(config or {})
    if not config['enabled']:return None
    name=config['styles'][seed%len(config['styles'])]
    kind,color=STYLES[name]
    rng=np.random.default_rng(np.random.SeedSequence([seed,7319]))
    return {'policy':'distinct_table_styles_v1','seed':seed,'style':name,'kind':kind,
            'base_color_rgb':list(color),'texture_seed':int(rng.integers(0,2**31)),
            'grain_direction':int(rng.integers(0,2)),
            'roughness':.78 if kind=='solid' else .64 if kind=='wood' else .82,
            'texture_file':'table_texture.png' if kind in ('wood','pattern') else None,
            'physics_modified':False,
            **({'pattern_scale_version':DENSE_CLOTH_VERSION} if name in DENSE_CLOTH_STYLES else {}),
            **({'palette_version':SAGE_PALETTE_VERSION,
                'pattern_palette_rgb':[list(color) for color in SAGE_PALETTE_RGB]}
               if name=='sage_white_woven' else {})}


def texture_pixels(appearance,size=1024):
    """Procedural wood grain and plank variation, independent of position RNG."""
    color=np.asarray(appearance['base_color_rgb'],float)
    if appearance['kind']=='solid':return np.uint8(np.broadcast_to(color,(size,size,3))*255).copy()
    if appearance['kind']=='pattern':
        y,x=np.indices((size,size),dtype=float)
        # 28 by 22 tiles across the 1.4 by 1.1 m table makes each tile 5 cm.
        u=(x+.5)*28/size;v=(y+.5)*22/size
        dense=appearance.get('pattern_scale_version')==DENSE_CLOTH_VERSION
        rng=np.random.default_rng(appearance['texture_seed'])
        phase=rng.uniform(0.,1.,2)
        if appearance['style']=='red_white_check':
            parity=(np.floor(u+phase[0])+np.floor(v+phase[1]))%2
            first=np.array([.83,.075,.095]);second=np.array([.96,.95,.91])
        elif appearance['style']=='yellow_white_diamond':
            diagonal=(u+v)/np.sqrt(2);cross=(u-v)/np.sqrt(2)
            parity=(np.floor(diagonal+phase[0])+np.floor(cross+phase[1]))%2
            first=np.array([.97,.72,.11]);second=np.array([.97,.96,.89])
        elif appearance['style']=='red_white_diamond':
            # Integer frequencies keep the 45-degree diamond lattice periodic.
            ru=u if dense else (x+.5)*10/size
            rv=v if dense else (y+.5)*8/size
            parity=(np.floor(ru+rv+phase[0])+np.floor(ru-rv+phase[1]))%2
            first=np.array([.84,.22,.25]);second=np.array([.91,.93,.91])
        elif appearance['style'] in ('sage_white_woven','yellow_white_woven'):
            style=appearance['style']
            uu=u if dense else (x+.5)*(12 if style=='sage_white_woven' else 16)/size
            vv=v if dense else (y+.5)*(10 if style=='sage_white_woven' else 12)/size
            parity=(np.floor(uu)+np.floor(vv))%2
            thread_density=8 if dense else 18
            thread=(np.mod(uu*thread_density,1)<.22) | (np.mod(vv*thread_density,1)<.22)
            if style=='sage_white_woven':
                first=np.array([.58,.64,.46]);second=np.array([.91,.90,.93])
                thread_color=np.array([.68,.72,.60])
                # Store the calibrated palette in new records; frozen records
                # without it retain their original procedural colors.
                if 'pattern_palette_rgb' in appearance:
                    first,second,thread_color=np.asarray(appearance['pattern_palette_rgb'],float)/255.
            else:
                first=np.array([.88,.69,.19]);second=np.array([.91,.93,.97])
                thread_color=np.array([.85,.78,.53])
            base=np.where(parity[...,None]==0,first,second)
            return np.uint8(np.clip(np.where(((parity==1)&thread)[...,None],
                                                .74*base+.26*thread_color,base),0,1)*255)
        else:raise ValueError(f"Unknown patterned table style: {appearance['style']}")
        return np.uint8(np.where(parity[...,None]==0,first,second)*255)
    from scipy.ndimage import gaussian_filter
    rng=np.random.default_rng(appearance['texture_seed'])
    y,x=np.indices((size,size),dtype=float);x/=size;y/=size
    def noise(sigma):
        data=gaussian_filter(rng.normal(size=(size,size)),sigma)
        return data/max(float(data.std()),1e-9)
    broad=noise((18,100));fine=noise((.6,24))
    phase=2*np.pi*(y*float(rng.uniform(90,140))+.7*broad+1.2*np.sin(x*6+y*4))
    grain=(.5+.5*np.sin(phase))**10
    plank=np.minimum((y*5).astype(int),4)
    shades=rng.uniform(-.09,.09,5)[plank]
    factor=1.+.065*broad+.035*fine-.20*grain+shades
    # A few elongated knots add local, non-repeating character.
    for _ in range(3):
        cx,cy=rng.uniform(.05,.95,2)
        radius=np.sqrt(((x-cx)/.12)**2+((y-cy)/.035)**2)
        factor-=.11*np.exp(-radius**2)*(.6+.4*np.cos(radius*18))
    factor-=.12*np.exp(-((y*5-np.round(y*5))/.012)**2)
    rgb=np.clip(color[None,None,:]*np.clip(factor,.5,1.28)[...,None],0,1)
    pixels=np.uint8(rgb*255)
    return np.rot90(pixels).copy() if appearance['grain_direction'] else pixels


def write_table_texture(path,appearance):
    from PIL import Image
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(texture_pixels(appearance)).save(path)
    return path


def apply_table_appearance(stage,table_path,appearance,output_dir,*,texture_path=None,material_key="default"):
    """Bind the native table, optionally referencing a pre-existing texture directly.

    No meshes, transforms or physics APIs are authored. A supplied texture_path
    is used in place without generating or copying any PNG.
    """
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdShade
    table=stage.GetPrimAtPath(table_path)
    if not table.IsValid():raise ValueError(f'Native table unavailable: {table_path}')
    material=UsdShade.Material.Define(stage,table_path+'/ICL049Appearances/'+material_key)
    shader=UsdShade.Shader.Define(stage,str(material.GetPath())+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(appearance['roughness']))
    color=shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f)
    # Clear a texture connection when switching back to a solid style after reset.
    color.DisconnectSource()
    # Palette/PNG values are sRGB; PreviewSurface constants are scene-linear.
    srgb=np.asarray(appearance['base_color_rgb'],float)
    linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    color.Set(Gf.Vec3f(*linear.tolist()))
    mapped_meshes=0
    if appearance['kind'] in ('wood','pattern'):
        if texture_path is None:
            texture_path=write_table_texture(Path(output_dir)/appearance['texture_file'],appearance).resolve()
        else:
            texture_path=Path(texture_path).resolve()
            if not texture_path.is_file():
                raise FileNotFoundError(texture_path)
        uv_name='ego2sim_table_st'
        bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(table).ComputeAlignedRange()
        low=np.asarray(bounds.GetMin())[:2];span=np.asarray(bounds.GetMax())[:2]-low
        if not np.isfinite(span).all() or np.min(span)<=0:raise ValueError('Invalid native table bounds')
        cache=UsdGeom.XformCache()
        for prim in Usd.PrimRange(table):
            if not prim.IsA(UsdGeom.Mesh):continue
            mesh=UsdGeom.Mesh(prim);points=mesh.GetPointsAttr().Get()
            if points is None or not len(points):continue
            transform=cache.GetLocalToWorldTransform(prim)
            uv=[tuple((np.asarray(transform.Transform(Gf.Vec3d(*point)))[:2]-low)/span) for point in points]
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(uv_name,Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set(uv)
            mapped_meshes+=1
        if not mapped_meshes:raise ValueError('Native table has no texture-mappable meshes')
        reader=UsdShade.Shader.Define(stage,str(material.GetPath())+'/UV')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set(uv_name)
        reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        texture=UsdShade.Shader.Define(stage,str(material.GetPath())+'/Texture')
        texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture_path)))
        texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
        texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        texture.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
        color.ConnectToSource(texture.ConnectableAPI(),'rgb')
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(table).Bind(material,bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                                               materialPurpose=UsdShade.Tokens.allPurpose)
    return {**appearance,'table_path':table_path,'mapped_meshes':mapped_meshes}
