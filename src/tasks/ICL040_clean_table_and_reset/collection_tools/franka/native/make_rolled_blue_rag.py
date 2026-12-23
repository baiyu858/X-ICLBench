"""Build a textured rolled blue rag with a simple grippable collision shape."""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent / 'assets'
ROOT.mkdir(exist_ok=True)

def fmt(seq):
    return ', '.join(str(x) for x in seq)

def vec3(v):
    return f'({v[0]:.6f}, {v[1]:.6f}, {v[2]:.6f})'

def vec2(v):
    return f'({v[0]:.6f}, {v[1]:.6f})'

# Yarn-like fine grain, soft color variation, and small dark pores.
rng = np.random.default_rng(40)
h = w = 768
yy, xx = np.mgrid[:h, :w]
base = np.zeros((h, w, 3), dtype=np.float32)
grain = rng.normal(0, 4.5, (h, w))
weave = 4.0 * np.sin(xx * 0.36) * np.sin(yy * 0.39)
coarse = rng.normal(0, 1, (96, 96)).astype(np.float32)
coarse = np.asarray(Image.fromarray(coarse, mode='F').resize((w, h), Image.Resampling.BICUBIC))
shade = grain + weave + coarse * 8
base[:] = [28, 99, 190]
base += shade[:, :, None] * np.array([.55, .8, 1.0])[None, None, :]
for cx, cy, radius in zip(rng.integers(4, w-4, 2800), rng.integers(4, h-4, 2800), rng.integers(1, 4, 2800)):
    mask = (xx[cy-radius-1:cy+radius+2, cx-radius-1:cx+radius+2]-cx)**2 + (yy[cy-radius-1:cy+radius+2, cx-radius-1:cx+radius+2]-cy)**2 < radius**2
    patch = base[cy-radius-1:cy+radius+2, cx-radius-1:cx+radius+2]
    patch[mask] *= .70
texture = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), 'RGB')
texture.save(ROOT / 'rolled_blue_rag_diffuse.png')

def mesh_block(name, points, faces, st=None, material='BlueTowel'):
    counts = [len(f) for f in faces]
    indices = [i for f in faces for i in f]
    out = [f'    def Mesh "{name}"', '    {',
           '        uniform token subdivisionScheme = "none"',
           f'        point3f[] points = [{fmt(map(vec3, points))}]',
           f'        int[] faceVertexCounts = [{fmt(counts)}]',
           f'        int[] faceVertexIndices = [{fmt(indices)}]']
    if st:
        out += [f'        texCoord2f[] primvars:st = [{fmt(map(vec2, st))}] (',
                '            interpolation = "faceVarying"', '        )']
    out += [f'        rel material:binding = </Sponge/Looks/{material}>', '    }']
    return '\n'.join(out)

# Slightly flattened, rounded-square towel roll. Local x is its long axis.
def rounded_square(t, half_y=.0145, half_z=.012):
    c,s=math.cos(t),math.sin(t)
    power=.58
    return (half_y*math.copysign(abs(c)**power,c),
            half_z*math.copysign(abs(s)**power,s))

points, faces, uv = [], [], []
segments, rings = 48, 11
for i in range(rings):
    x = -.045 + .09*i/(rings-1)
    taper = .84 + .16*min(1, i/1.5, (rings-1-i)/1.5)
    for j in range(segments):
        t = 2*math.pi*j/segments
        ripple = 1 + .018*math.sin(7*t+2*x/.09) + .012*math.sin(13*t-4*x/.09)
        y,z=rounded_square(t)
        points.append((x, taper*ripple*y, taper*ripple*z))
for i in range(rings-1):
    for j in range(segments):
        k = (j+1)%segments
        faces.append((i*segments+j, i*segments+k, (i+1)*segments+k, (i+1)*segments+j))
        uv.extend(((j/segments, i/(rings-1)), (k/segments if k else 1., i/(rings-1)),
                   (k/segments if k else 1., (i+1)/(rings-1)), (j/segments, (i+1)/(rings-1))))

body = mesh_block('RolledFabric', points, faces, uv)

# Both end faces show the spiral of the fabric rolled around itself.
end_meshes = []
for side, x in [('Left', -.0452), ('Right', .0452)]:
    cap_x = -.04508 if side == 'Left' else .04508
    cap_points = [(cap_x, 0, 0)]
    cap_points += [(cap_x, *[.86*v for v in rounded_square(2*math.pi*j/segments)])
                   for j in range(segments)]
    cap_faces = [(0, 1+j, 1+(j+1)%segments) for j in range(segments)]
    cap_uv = []
    for j in range(segments):
        a, b = 2*math.pi*j/segments, 2*math.pi*(j+1)/segments
        cap_uv.extend(((.5,.5), (.5+.45*math.cos(a),.5+.45*math.sin(a)),
                       (.5+.45*math.cos(b),.5+.45*math.sin(b))))
    end_meshes.append(mesh_block(side+'FabricEnd', cap_points, cap_faces, cap_uv))
    pts, fs, tex = [], [], []
    turns, steps = 3.1, 180
    for i in range(steps):
        t = 2*math.pi*turns*i/(steps-1)
        r = .0015 + .0104*i/(steps-1)
        sy,sz=rounded_square(t)
        y,z=r*sy/.0145,r*sz/.012
        tang = t + math.pi/2
        width = .00065
        pts.extend(((x, y+width*math.cos(tang), z+width*math.sin(tang)),
                    (x, y-width*math.cos(tang), z-width*math.sin(tang))))
        if i:
            fs.append((2*i-2, 2*i-1, 2*i+1, 2*i))
            tex.extend(((i/steps, 0), (i/steps, 1), ((i+1)/steps, 1), ((i+1)/steps, 0)))
    end_meshes.append(mesh_block(side+'RollSeam', pts, fs, tex, 'BlueSeam'))

# Narrow hems near both ends and an exposed outer flap line along the upper side.
for side, x0 in [('Left',-.041), ('Right',.039)]:
    pts, fs, tex = [], [], []
    for i, x in enumerate((x0,x0+.002)):
        for j in range(segments):
            t=2*math.pi*j/segments
            y,z=rounded_square(t)
            pts.append((x,1.018*y,1.018*z))
    for j in range(segments):
        k=(j+1)%segments
        fs.append((j,k,segments+k,segments+j))
        tex.extend(((j/segments,0),(k/segments,0),(k/segments,1),(j/segments,1)))
    end_meshes.append(mesh_block(side+'Hem',pts,fs,tex,'BlueHem'))
pts,fs,tex=[],[],[]
for i in range(44):
    x=-.039+.078*i/43
    t=math.pi/2+.15*math.sin(2*math.pi*i/43)
    for offset in (-.06,.06):
        a=t+offset
        y,z=rounded_square(a)
        pts.append((x,1.03*y,1.03*z))
    if i:
        fs.append((2*i-2,2*i-1,2*i+1,2*i))
        tex.extend(((i/43,0),(i/43,1),((i+1)/43,1),((i+1)/43,0)))
end_meshes.append(mesh_block('OuterFlapEdge',pts,fs,tex,'BlueHem'))

header = '''#usda 1.0
(
    defaultPrim = "Sponge"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Sponge" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    float physics:mass = 0.04
    def Scope "Looks"
    {
        def Material "BlueTowel"
        {
            token outputs:surface.connect = </Sponge/Looks/BlueTowel/Surface.outputs:surface>
            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Sponge/Looks/BlueTowel/Texture.outputs:rgb>
                float inputs:roughness = 0.98
                token outputs:surface
            }
            def Shader "Texture"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @rolled_blue_rag_diffuse.png@
                float2 inputs:st.connect = </Sponge/Looks/BlueTowel/UV.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                color3f outputs:rgb
            }
            def Shader "UV"
            {
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }
        }
        def Material "BlueSeam"
        {
            token outputs:surface.connect = </Sponge/Looks/BlueSeam/Surface.outputs:surface>
            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.006, 0.028, 0.15)
                float inputs:roughness = 1
                token outputs:surface
            }
        }
        def Material "BlueHem"
        {
            token outputs:surface.connect = </Sponge/Looks/BlueHem/Surface.outputs:surface>
            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.012, 0.065, 0.32)
                float inputs:roughness = 1
                token outputs:surface
            }
        }
    }
    def Cube "FoamCollider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1
        float3 xformOp:scale = (0.086, 0.027, 0.021)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        token visibility = "invisible"
    }
'''
(ROOT / 'sponge_blue.usda').write_text(header + body + '\n' + '\n'.join(end_meshes) + '\n}\n')
print(ROOT / 'sponge_blue.usda')
