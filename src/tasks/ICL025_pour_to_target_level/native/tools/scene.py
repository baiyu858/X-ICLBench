"""Deterministic ICL025 assets and RoboDojo layouts."""
from xiclbench.paths import expand_path
import hashlib
import json
import math
from itertools import product
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
REPO = Path(expand_path('${ROBODOJO_SOURCE_ROOT}'))
OFFICIAL = Path(expand_path('${ROBODOJO_ASSET_ROOT}'))
ASSETS = ROOT / 'assets'
OBJECTS = ASSETS / 'Object/RoboDojo'
BOTTLE_HEIGHT = 0.105
BOTTLE_RIM = 0.046
CUP_HEIGHT = 0.065
CUP_RIM = 0.028
TARGET_LEVEL = 0.044
MARK_HALF_WIDTH = 0.0035
FILL_MIN = 0.0455
FILL_MAX = TARGET_LEVEL + MARK_HALF_WIDTH
IDENTITY = [1.0, 0.0, 0.0, 0.0]
SEGMENTS = 24
VISUAL_SEGMENTS = 64
ASSET_REVISION = 'final_native_camera_outline'
COLLECTION_REVISION = 'human_style_cups_native_camera_outline_final'
COMPATIBLE_MOTION_REVISION = 'human_style_cups_visible_rim_and_black_band_final'
SHELL_OPACITY = 0.34
RIM_OPACITY = 1.0
FOOT_OPACITY = 1.0
BASE_OPACITY = 0.48
VESSEL_SHADER = 'matte pink source and clear marked target'
RED_LIQUID_MDL = ASSETS / 'materials/ICL025_Red_Opaque.mdl'
VESSELS = {'bottle': {'rings': [(0.0, 0.0325), (0.006, 0.0336), (0.043, 0.037), (0.082, 0.0425), (BOTTLE_HEIGHT, BOTTLE_RIM)], 'wall': 0.0026, 'mass': 0.098}, 'cup': {'rings': [(0.0, 0.0225), (0.006, 0.024), (0.048, 0.0267), (CUP_HEIGHT, CUP_RIM)], 'wall': 0.0026, 'mass': 0.055}}

def vessel_radius(rings, height):
    for (z0, r0), (z1, r1) in zip(rings, rings[1:]):
        if height <= z1:
            return r0 + (r1 - r0) * (height - z0) / (z1 - z0)
    return rings[-1][1]

def write_json(path, value):
    staging = path.with_name(path.name + '.tmp')
    staging.write_text(json.dumps(value, indent=2) + '\n')
    staging.replace(path)

def measured_level_shift(result):
    final = result['final_fluid']
    held = result['after_pour']
    if abs(final['target_count'] - held['target_count']) > 40 or not result['amount_checks']['vessels_upright']:
        return None
    return min(0.0024, max(0.0002, final['cup_level_m'] - held['cup_level_m']))

def measured_cutoff_correction(progress):
    result = progress['results']
    final_level = result['final_fluid']['cup_level_m']
    if final_level > FILL_MAX:
        top_up = next((phase for phase in progress['phases'] if phase['name'].startswith('tilt_level_top_up')), None)
        if top_up is not None:
            samples = [row for row in progress['fluid_samples'] if row['step'] <= top_up['first_step']]
            if samples:
                early_level = samples[-1]['cup_level_m']
                held_aim = (FILL_MIN + FILL_MAX) / 2 - (measured_level_shift(result) or 0.0009)
                return min(150, max(0, round(60000 * (held_aim - early_level))))
    return round(60000 * ((FILL_MIN + FILL_MAX) / 2 - final_level))

def mesh(name, points, faces, *, material=None, collider=False):
    coordinates = ', '.join(('(' + ', '.join((f'{v:.8f}' for v in point)) + ')' for point in points))
    counts = ', '.join((str(len(face)) for face in faces))
    indices = ', '.join((str(index) for face in faces for index in face))
    schema = '(prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI"])' if collider else ''
    binding = f'rel material:binding = </root/{material}>' if material else ''
    if material:
        schema = '(prepend apiSchemas = ["MaterialBindingAPI"])'
    collision = 'uniform token physics:approximation = "convexHull"\n        token visibility = "invisible"\n        float physxCollision:contactOffset = 0.001\n        float physxCollision:restOffset = 0' if collider else ''
    return f'    def Mesh "{name}" {schema}\n    {{\n        point3f[] points = [{coordinates}]\n        int[] faceVertexCounts = [{counts}]\n        int[] faceVertexIndices = [{indices}]\n        uniform token subdivisionScheme = "none"\n        {binding}\n        {collision}\n    }}\n'

def radial(radius, z, index, segments=SEGMENTS):
    angle = 2 * math.pi * index / segments
    return (radius * math.cos(angle), radius * math.sin(angle), z)

def surface(name, rings, material):
    count = VISUAL_SEGMENTS
    points = [radial(radius, z, i, count) for z, radius in rings for i in range(count)]
    faces = []
    for row in range(len(rings) - 1):
        base, above = (row * count, (row + 1) * count)
        for i in range(count):
            j = (i + 1) % count
            faces.append([base + i, base + j, above + j, above + i])
    return mesh(name, points, faces, material=material)

def solid_layer(name, base, top, collider=False, material=None, segments=SEGMENTS):
    points = [radial(radius, z, i, segments) for z, radius in (base, top) for i in range(segments)]
    quads = [[i, (i + 1) % segments, segments + (i + 1) % segments, segments + i] for i in range(segments)]
    return mesh(name, points, [list(reversed(range(segments))), list(range(segments, 2 * segments)), *quads], material=material, collider=collider)

def preview_material(name, color, opacity, roughness=0.3):
    return f'    def Material "{name}"\n    {{\n        token outputs:surface.connect = </root/{name}/Shader.outputs:surface>\n        def Shader "Shader"\n        {{\n            uniform token info:id = "UsdPreviewSurface"\n            color3f inputs:diffuseColor = {color}\n            float inputs:ior = 1.43\n            float inputs:opacity = {opacity}\n            float inputs:roughness = {roughness}\n            token outputs:surface\n        }}\n    }}\n'

def clear_material(name, color, opacity, specular):
    return f'    def Material "{name}"\n    {{\n        token outputs:mdl:surface.connect = </root/{name}/Surface.outputs:out>\n        def Shader "Surface"\n        {{\n            uniform token info:implementationSource = "sourceAsset"\n            uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@\n            uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"\n            color3f inputs:diffuse_color_constant = {color}\n            bool inputs:enable_opacity = true\n            float inputs:opacity_constant = {opacity}\n            float inputs:opacity_threshold = 0\n            float inputs:specular_level = {specular}\n            float inputs:reflection_roughness_constant = 0.22\n            token outputs:out\n        }}\n    }}\n'

def save_usd(path, prims, rigid=False):
    schema = '(prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])' if rigid else ''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""#usda 1.0\n(\n    defaultPrim = "root"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\ndef Xform "root" {schema}\n{{\n{''.join(prims)}\n}}\n""")

def make_vessel(role, spec):
    rings = spec['rings']
    wall = spec['wall']
    bottom_depth = 0.014 if role == 'bottle' else 0.009
    base_collider = f'    def Cylinder "BaseCollider" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI"])\n    {{\n        uniform token axis = "Z"\n        double radius = {rings[0][1]}\n        double height = {bottom_depth}\n        double3 xformOp:translate = (0, 0, {bottom_depth / 2})\n        uniform token[] xformOpOrder = ["xformOp:translate"]\n        token visibility = "invisible"\n        float physxCollision:contactOffset = 0.0015\n        float physxCollision:restOffset = 0\n    }}\n'
    lip_z, lip_radius = rings[-1]
    bottom_radius = rings[0][1]
    foot_height = 0.0032
    foot_radius = vessel_radius(rings, foot_height)
    wall_end = lip_z - 0.0018
    wall_end_radius = vessel_radius(rings, wall_end)
    wall_rings = [(foot_height, foot_radius), *rings[1:-1], (wall_end, wall_end_radius)]
    lip_rings = [(wall_end, wall_end_radius), (lip_z - 0.0005, lip_radius), (lip_z, lip_radius - 0.0004), (lip_z, lip_radius - wall + 0.0004), (lip_z - 0.0016, lip_radius - wall)]
    base_rings = [(0.0, bottom_radius - 0.0004), (0.0006, bottom_radius), (foot_height, foot_radius)]
    if role == 'bottle':
        body = [preview_material('OuterPink', (0.56, 0.287, 0.376), 1.0, 0.46), preview_material('InnerPink', (0.45, 0.218, 0.294), 1.0, 0.49), preview_material('PinkRim', (0.63, 0.34, 0.431), 1.0, 0.38), surface('ShellMesh', wall_rings, 'OuterPink'), surface('InsidePink', [(z, r - wall) for z, r in reversed(rings[1:])], 'InnerPink'), surface('RimVisual', lip_rings, 'PinkRim'), surface('BottomVisual', base_rings, 'OuterPink'), solid_layer('BottomPink', (0.0001, bottom_radius - wall), (0.006, rings[1][1] - wall), material='InnerPink', segments=VISUAL_SEGMENTS)]
    else:
        clear_tint = (0.63, 0.72, 0.79)
        lip_rings[1] = (lip_z - 0.0005, lip_radius + 0.0006)
        lip_rings[2] = (lip_z, lip_radius + 0.0003)
        marked_heights = (TARGET_LEVEL - MARK_HALF_WIDTH, TARGET_LEVEL + MARK_HALF_WIDTH)
        body = [clear_material('Shell', clear_tint, SHELL_OPACITY, 0.12), preview_material('Rim', (0.4, 0.51, 0.57), RIM_OPACITY, 0.31), preview_material('Foot', (0.42, 0.53, 0.59), FOOT_OPACITY, 0.34), clear_material('BaseFace', (0.62, 0.73, 0.79), BASE_OPACITY, 0.18), preview_material('Mark', (0.012, 0.012, 0.012), 1.0, 0.38), surface('ShellMesh', wall_rings, 'Shell'), surface('RimVisual', lip_rings, 'Rim'), surface('BottomVisual', base_rings, 'Foot'), solid_layer('BottomGlass', (0.0001, bottom_radius - wall), (foot_height - 0.0004, foot_radius - wall), material='BaseFace', segments=VISUAL_SEGMENTS), surface('LevelMark', [(z, vessel_radius(rings, z) + 0.00045) for z in marked_heights], 'Mark')]
    body.append(base_collider)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    collision_rings = rings[1:]
    for band, ((z0, r0), (z1, r1)) in enumerate(zip(collision_rings, collision_rings[1:])):
        for i in range(SEGMENTS):
            points = [radial(r - thickness, z, index) for z, r in [(z0 - 0.00018, r0), (z1 + 0.00018, r1)] for thickness in (0, wall + 0.0004) for index in (i, i + 1)]
            body.append(mesh(f'Wall_{band}_{i}', points, faces, collider=True))
    folder = OBJECTS / 'Rigid' / f'icl025_{role}_{ASSET_REVISION}' / '00000'
    asset = folder / 'object.usd'
    save_usd(asset, body, rigid=True)
    radius = max((r for _, r in rings))
    size = [2 * radius, 2 * radius, rings[-1][0]]
    bbox = {'vertices': list(product((-radius, radius), (-radius, radius), (0.0, rings[-1][0]))), 'extents': size}
    physics = {'type': 'rigid', 'mass': spec['mass'], 'size': size, 'restitution': 0.0, 'static_friction': 1.15, 'dynamic_friction': 1.0}
    write_json(folder / 'metadata.json', {'geometry': {'aligned_bbox': bbox, 'oriented_bbox': bbox, 'radius': math.hypot(radius, rings[-1][0])}, 'visual': {'visible': True}, 'physics': physics})
    return asset

def make_liquid():
    official = OFFICIAL / 'Object/RoboDojo/Fluid/wuliangye/00000/metadata.json'
    folder = OBJECTS / f'Fluid/icl025_drink_{ASSET_REVISION}/00000'
    asset = folder / 'object.usd'
    geometry = solid_layer('model', (-0.031, 0.026), (0.031, 0.027))
    save_usd(asset, [geometry])
    metadata = json.loads(official.read_text())
    metadata['visual'].update(visual_mdl_path=str(RED_LIQUID_MDL), scale=[1.0, 1.0, 1.0])
    metadata['physics']['particle_system'].update(max_velocity=3)
    write_json(folder / 'metadata.json', metadata)
    return asset

def prepare_assets():
    local_robodojo = ASSETS / 'Object/RoboDojo'
    paths = [make_vessel(role, spec) for role, spec in VESSELS.items()]
    paths.extend((make_liquid(), RED_LIQUID_MDL))
    for parent in (Path('Object/RoboDojo/Rigid'), Path('Object/RoboDojo/Fluid'), Path('Object/RoboDojo'), Path('Object'), Path('.')):
        for original in (OFFICIAL / parent).iterdir():
            link = ASSETS / parent / original.name
            if not link.exists() and (not link.is_symlink()):
                link.symlink_to(original, target_is_directory=original.is_dir())
    manifest = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    write_json(ASSETS / 'manifest.json', manifest)

def entry(kind, category, label, pos, plane, mode):
    metadata = json.loads((OBJECTS / kind / category / '00000/metadata.json').read_text())
    x, y, _ = pos
    return {'category': category, 'category_idx': 0, 'group': None, 'xlim': [x, x], 'ylim': [y, y], 'zlim': None, 'qpos': IDENTITY, 'rotate_deg': 0, 'rotate_rand': False, 'relative_plane': plane, 'place_tag': None, 'margin': 0.005, 'check_mode': mode, 'need_check_stable': True, 'label': label, 'default_pos': pos, 'default_ori': IDENTITY, 'scale': [1.0, 1.0, 1.0], 'physics': metadata['physics'], 'visual': metadata['visual']}

def make_layout(record, *, source_shift=(0.0, 0.0), cup_shift=(0.0, 0.0), rule='target_level'):
    from shared_runtime.camera_profile import OFFICIAL_CAMERA_BACK_M, OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG, OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M, OFFICIAL_TABLETOP_HEIGHT_M
    origin_y = OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M * math.tan(math.radians(OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG)) - OFFICIAL_CAMERA_BACK_M
    rigid = {}
    for role, shift in [('bottle', source_shift), ('cup', cup_shift)]:
        x, y = record['objects'][role]['table_xy_m']
        position = [x + shift[0], y + shift[1] + origin_y, OFFICIAL_TABLETOP_HEIGHT_M + 0.0004]
        category = f'icl025_{role}_{ASSET_REVISION}'
        rigid[category] = [entry('Rigid', category, role, position, 'Table', 'bbox')]
    source = rigid[f'icl025_bottle_{ASSET_REVISION}'][0]['default_pos']
    fluid = entry('Fluid', f'icl025_drink_{ASSET_REVISION}', 'wine', [source[0], source[1], source[2] + 0.055], 'bottle', 'enforce')
    fluid.update(xlim=[0.0, 0.0], ylim=[0.0, 0.0], zlim=[0.055, 0.055])
    if rule == 'full_transfer':
        fluid['visual']['scale'] = [1.0, 1.0, 0.55]
    native = {'Rigid': rigid, 'Fluid': {f'icl025_drink_{ASSET_REVISION}': [fluid]}, 'ProhibitedArea': []}
    return {'layout': native, 'source_shift_xy_m': list(source_shift), 'cup_shift_xy_m': list(cup_shift), 'amount_rule': rule, 'seed': record['seed'], 'human': record}
if __name__ == '__main__':
    prepare_assets()
