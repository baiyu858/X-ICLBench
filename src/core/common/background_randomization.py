"""Seeded background textures and appearance application shared by tasks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
from pathlib import Path
import numpy as np
BACKGROUND_COLORS = {'white': [0.95, 0.95, 0.95], 'black': [0.055, 0.055, 0.055], 'khaki': [0.66, 0.59, 0.44], 'wood': [0.58, 0.38, 0.22], 'dark_brown': [0.28, 0.19, 0.13], 'brown': [0.43, 0.3, 0.2], 'light_brown': [0.62, 0.47, 0.32], 'taupe': [0.49, 0.44, 0.36]}

def sample_appearance(seed, config, object_names=()):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1201]))
    colors = rng.uniform(0.08, 0.85, (max(4, len(object_names)), 3))
    object_colors = {name: colors[i].tolist() for (i, name) in enumerate(object_names)}
    rng.uniform(0.25, 0.85, 3)
    pattern = str(rng.choice(config['tablecloth']['patterns']))
    return {'seed': seed, 'config': copy.deepcopy(config), 'object_colors': object_colors, 'tablecloth': {'color': BACKGROUND_COLORS[pattern].copy(), 'pattern': pattern, 'texture_seed': int(rng.integers(0, 2 ** 31))}}

def write_texture(path, appearance):
    from PIL import Image
    (y, x) = np.indices((512, 512))
    pattern = appearance['pattern']
    if pattern in ('white', 'black', 'khaki', 'dark_brown', 'brown', 'light_brown', 'taupe'):
        factor = np.ones_like(x, float)
    elif pattern == 'wood':
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(appearance['texture_seed'])
        broad = gaussian_filter(rng.normal(size=x.shape), (4, 60))
        broad /= max(float(broad.std()), 1e-12)
        fine = gaussian_filter(rng.normal(size=x.shape), (0.6, 20))
        fine /= max(float(fine.std()), 1e-12)
        factor = np.clip(0.94 + 0.055 * broad + 0.025 * fine, 0.72, 1.12)
    else:
        raise ValueError(f'Unsupported background: {pattern}')
    rgb = np.asarray(appearance['color']) * factor[:, :, None]
    Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).save(path)

def apply_appearance(stage, appearance, output_dir):
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    config = appearance['config']

    def material(name, color):
        mat = UsdShade.Material.Define(stage, '/World/RandomizedLooks/' + name)
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Surface'))
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        return (mat, shader)
    if config['object_colors']['enabled']:
        for (name, color) in appearance['object_colors'].items():
            (mat, _) = material(name, color)
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/' + name)).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    if config['tablecloth']['enabled']:
        path = Path(output_dir).resolve() / 'tablecloth.png'
        write_texture(path, appearance['tablecloth'])
        appearance['tablecloth']['texture_file'] = path.name
        (mat, shader) = material('Tablecloth', [1, 1, 1])
        reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('UV'))
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Texture'))
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
        tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        shader.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(), 'rgb')
        mesh = UsdGeom.Mesh.Define(stage, '/World/Environment/RandomizedTablecloth')
        mesh.CreatePointsAttr([(-0.48, -0.335, 0.7651), (0.48, -0.335, 0.7651), (0.48, 0.335, 0.7651), (-0.48, 0.335, 0.7651)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr('none')
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
