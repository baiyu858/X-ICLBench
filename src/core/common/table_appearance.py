"""Seeded, visibly varied native-table materials; visual attributes only."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import numpy as np
STYLES = {'ivory': ('solid', (0.84, 0.8, 0.7)), 'walnut': ('wood', (0.36, 0.21, 0.12)), 'slate_blue': ('solid', (0.27, 0.4, 0.53)), 'maple': ('wood', (0.83, 0.67, 0.43)), 'charcoal': ('solid', (0.15, 0.18, 0.22)), 'mahogany': ('wood', (0.52, 0.23, 0.14)), 'muted_teal': ('solid', (0.22, 0.47, 0.46)), 'weathered_oak': ('wood', (0.58, 0.57, 0.5)), 'clay': ('solid', (0.65, 0.43, 0.32)), 'ebony': ('wood', (0.22, 0.15, 0.1)), 'sand': ('solid', (0.69, 0.63, 0.49)), 'golden_oak': ('wood', (0.66, 0.43, 0.19)), 'red_white_check': ('pattern', (0.87, 0.5, 0.5)), 'yellow_white_diamond': ('pattern', (0.95, 0.83, 0.5)), 'red_white_diamond': ('pattern', (0.84, 0.22, 0.25)), 'sage_white_woven': ('pattern', (135 / 255, 150 / 255, 107 / 255)), 'yellow_white_woven': ('pattern', (0.87, 0.69, 0.2)), 'beige': ('solid', (0.9607843137254902, 0.8117647058823529, 0.4392156862745098)), 'purple': ('solid', (0.611764705882353, 0.47843137254901963, 0.7607843137254902)), 'blue': ('solid', (0.37254901960784315, 0.7529411764705882, 0.8941176470588236))}
DEFAULT_STYLES = tuple(STYLES)[:12]
HARD_TABLE_STYLES = ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven', 'beige', 'purple', 'blue')
DENSE_CLOTH_STYLES = frozenset(('red_white_diamond', 'sage_white_woven', 'yellow_white_woven'))
DENSE_CLOTH_VERSION = 'dense_28x22_v2'
SAGE_PALETTE_VERSION = 'sage_green_only_mild_v2'
SAGE_PALETTE_RGB = ((135, 150, 107), (0.91 * 255, 0.9 * 255, 0.93 * 255), (0.68 * 255, 0.72 * 255, 0.6 * 255))

def validate_config(config):
    if not isinstance(config, dict) or set(config) - {'enabled', 'styles'}:
        raise ValueError('Table appearance accepts enabled and styles only')
    if type(config.get('enabled', True)) is not bool:
        raise ValueError('Table appearance enabled must be boolean')
    styles = config.get('styles', list(DEFAULT_STYLES))
    if not isinstance(styles, (list, tuple)) or not styles or any((s not in STYLES for s in styles)):
        raise ValueError('Unknown or empty native-table appearance styles')
    if len(set(styles)) != len(styles):
        raise ValueError('Table appearance styles must be unique')
    return {'enabled': config.get('enabled', True), 'styles': list(styles)}

def sample_table_appearance(seed, config=None):
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('Appearance seed must be a nonnegative integer')
    config = validate_config(config or {})
    if not config['enabled']:
        return None
    name = config['styles'][seed % len(config['styles'])]
    (kind, color) = STYLES[name]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7319]))
    return {'policy': 'distinct_table_styles_v1', 'seed': seed, 'style': name, 'kind': kind, 'base_color_rgb': list(color), 'texture_seed': int(rng.integers(0, 2 ** 31)), 'grain_direction': int(rng.integers(0, 2)), 'roughness': 0.78 if kind == 'solid' else 0.64 if kind == 'wood' else 0.82, 'texture_file': 'table_texture.png' if kind in ('wood', 'pattern') else None, 'physics_modified': False, **({'pattern_scale_version': DENSE_CLOTH_VERSION} if name in DENSE_CLOTH_STYLES else {}), **({'palette_version': SAGE_PALETTE_VERSION, 'pattern_palette_rgb': [list(color) for color in SAGE_PALETTE_RGB]} if name == 'sage_white_woven' else {})}

def texture_pixels(appearance, size=1024):
    """Procedural wood grain and plank variation, independent of position RNG."""
    color = np.asarray(appearance['base_color_rgb'], float)
    if appearance['kind'] == 'solid':
        return np.uint8(np.broadcast_to(color, (size, size, 3)) * 255).copy()
    if appearance['kind'] == 'pattern':
        (y, x) = np.indices((size, size), dtype=float)
        u = (x + 0.5) * 28 / size
        v = (y + 0.5) * 22 / size
        dense = appearance.get('pattern_scale_version') == DENSE_CLOTH_VERSION
        rng = np.random.default_rng(appearance['texture_seed'])
        phase = rng.uniform(0.0, 1.0, 2)
        if appearance['style'] == 'red_white_check':
            parity = (np.floor(u + phase[0]) + np.floor(v + phase[1])) % 2
            first = np.array([0.83, 0.075, 0.095])
            second = np.array([0.96, 0.95, 0.91])
        elif appearance['style'] == 'yellow_white_diamond':
            diagonal = (u + v) / np.sqrt(2)
            cross = (u - v) / np.sqrt(2)
            parity = (np.floor(diagonal + phase[0]) + np.floor(cross + phase[1])) % 2
            first = np.array([0.97, 0.72, 0.11])
            second = np.array([0.97, 0.96, 0.89])
        elif appearance['style'] == 'red_white_diamond':
            ru = u if dense else (x + 0.5) * 10 / size
            rv = v if dense else (y + 0.5) * 8 / size
            parity = (np.floor(ru + rv + phase[0]) + np.floor(ru - rv + phase[1])) % 2
            first = np.array([0.84, 0.22, 0.25])
            second = np.array([0.91, 0.93, 0.91])
        elif appearance['style'] in ('sage_white_woven', 'yellow_white_woven'):
            style = appearance['style']
            uu = u if dense else (x + 0.5) * (12 if style == 'sage_white_woven' else 16) / size
            vv = v if dense else (y + 0.5) * (10 if style == 'sage_white_woven' else 12) / size
            parity = (np.floor(uu) + np.floor(vv)) % 2
            thread_density = 8 if dense else 18
            thread = (np.mod(uu * thread_density, 1) < 0.22) | (np.mod(vv * thread_density, 1) < 0.22)
            if style == 'sage_white_woven':
                first = np.array([0.58, 0.64, 0.46])
                second = np.array([0.91, 0.9, 0.93])
                thread_color = np.array([0.68, 0.72, 0.6])
                if 'pattern_palette_rgb' in appearance:
                    (first, second, thread_color) = np.asarray(appearance['pattern_palette_rgb'], float) / 255.0
            else:
                first = np.array([0.88, 0.69, 0.19])
                second = np.array([0.91, 0.93, 0.97])
                thread_color = np.array([0.85, 0.78, 0.53])
            base = np.where(parity[..., None] == 0, first, second)
            return np.uint8(np.clip(np.where(((parity == 1) & thread)[..., None], 0.74 * base + 0.26 * thread_color, base), 0, 1) * 255)
        else:
            raise ValueError(f"Unknown patterned table style: {appearance['style']}")
        return np.uint8(np.where(parity[..., None] == 0, first, second) * 255)
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(appearance['texture_seed'])
    (y, x) = np.indices((size, size), dtype=float)
    x /= size
    y /= size

    def noise(sigma):
        data = gaussian_filter(rng.normal(size=(size, size)), sigma)
        return data / max(float(data.std()), 1e-09)
    broad = noise((18, 100))
    fine = noise((0.6, 24))
    phase = 2 * np.pi * (y * float(rng.uniform(90, 140)) + 0.7 * broad + 1.2 * np.sin(x * 6 + y * 4))
    grain = (0.5 + 0.5 * np.sin(phase)) ** 10
    plank = np.minimum((y * 5).astype(int), 4)
    shades = rng.uniform(-0.09, 0.09, 5)[plank]
    factor = 1.0 + 0.065 * broad + 0.035 * fine - 0.2 * grain + shades
    for _ in range(3):
        (cx, cy) = rng.uniform(0.05, 0.95, 2)
        radius = np.sqrt(((x - cx) / 0.12) ** 2 + ((y - cy) / 0.035) ** 2)
        factor -= 0.11 * np.exp(-radius ** 2) * (0.6 + 0.4 * np.cos(radius * 18))
    factor -= 0.12 * np.exp(-((y * 5 - np.round(y * 5)) / 0.012) ** 2)
    rgb = np.clip(color[None, None, :] * np.clip(factor, 0.5, 1.28)[..., None], 0, 1)
    pixels = np.uint8(rgb * 255)
    return np.rot90(pixels).copy() if appearance['grain_direction'] else pixels

def write_table_texture(path, appearance):
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(texture_pixels(appearance)).save(path)
    return path

def apply_table_appearance(stage, table_path, appearance, output_dir, *, texture_path=None):
    """Bind the native table, optionally referencing a pre-existing texture directly.

    No meshes, transforms or physics APIs are authored. A supplied texture_path
    is used in place without generating or copying any PNG.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    table = stage.GetPrimAtPath(table_path)
    if not table.IsValid():
        raise ValueError(f'Native table unavailable: {table_path}')
    material = UsdShade.Material.Define(stage, table_path + '/Ego2SimTableAppearance')
    shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(appearance['roughness']))
    color = shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f)
    color.DisconnectSource()
    srgb = np.asarray(appearance['base_color_rgb'], float)
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    color.Set(Gf.Vec3f(*linear.tolist()))
    mapped_meshes = 0
    if appearance['kind'] in ('wood', 'pattern'):
        if texture_path is None:
            texture_path = write_table_texture(Path(output_dir) / appearance['texture_file'], appearance).resolve()
        else:
            texture_path = Path(texture_path).resolve()
            if not texture_path.is_file():
                raise FileNotFoundError(texture_path)
        uv_name = 'ego2sim_table_st'
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeWorldBound(table).ComputeAlignedRange()
        low = np.asarray(bounds.GetMin())[:2]
        span = np.asarray(bounds.GetMax())[:2] - low
        if not np.isfinite(span).all() or np.min(span) <= 0:
            raise ValueError('Invalid native table bounds')
        cache = UsdGeom.XformCache()
        for prim in Usd.PrimRange(table):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            if points is None or not len(points):
                continue
            transform = cache.GetLocalToWorldTransform(prim)
            uv = [tuple((np.asarray(transform.Transform(Gf.Vec3d(*point)))[:2] - low) / span) for point in points]
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(uv_name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(uv)
            mapped_meshes += 1
        if not mapped_meshes:
            raise ValueError('Native table has no texture-mappable meshes')
        reader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/UV')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set(uv_name)
        reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        texture = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Texture')
        texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture_path)))
        texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        texture.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        color.ConnectToSource(texture.ConnectableAPI(), 'rgb')
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(table).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose=UsdShade.Tokens.allPurpose)
    return {**appearance, 'table_path': table_path, 'mapped_meshes': mapped_meshes}
