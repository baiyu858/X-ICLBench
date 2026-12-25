"""Deterministic ICL025 assets and RoboDojo layouts."""
import hashlib
import json
import math
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path('/data0/ouziyi/workspace/RoboDojo')
OFFICIAL = Path('/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets')
ASSETS = ROOT / 'assets'
OBJECTS = ASSETS / 'Object/RoboDojo'
BOTTLE_HEIGHT = .105
BOTTLE_RIM = .046
CUP_HEIGHT = .065
CUP_RIM = .028
TARGET_LEVEL = .044
MARK_HALF_WIDTH = .0035
FILL_MIN = .0455
FILL_MAX = TARGET_LEVEL + MARK_HALF_WIDTH
IDENTITY = [1., 0., 0., 0.]
SEGMENTS = 24
VISUAL_SEGMENTS = 64
ASSET_REVISION = 'v12_native_camera_outline'
COLLECTION_REVISION = 'human_style_cups_native_camera_outline_v12'
COMPATIBLE_MOTION_REVISION = 'human_style_cups_visible_rim_and_black_band_v11'
SHELL_OPACITY = .34
RIM_OPACITY = 1.
FOOT_OPACITY = 1.
BASE_OPACITY = .48
VESSEL_SHADER = 'matte pink source and clear marked target'
RED_LIQUID_MDL = ASSETS / 'materials/ICL025_Red_Opaque.mdl'
VESSELS = {
    'bottle': {'rings': [(0., .0325), (.006, .0336), (.043, .0370), (.082, .0425),
                         (BOTTLE_HEIGHT, BOTTLE_RIM)], 'wall': .0026, 'mass': .098},
    'cup': {'rings': [(0., .0225), (.006, .0240), (.048, .0267), (CUP_HEIGHT, CUP_RIM)],
            'wall': .0026, 'mass': .055},
}


def vessel_radius(rings, height):
    for (z0, r0), (z1, r1) in zip(rings, rings[1:]):
        if height <= z1:
            return r0 + (r1-r0)*(height-z0)/(z1-z0)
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
    return min(.0024, max(.0002, final['cup_level_m'] - held['cup_level_m']))


def measured_cutoff_correction(progress):
    result = progress['results']
    final_level = result['final_fluid']['cup_level_m']
    if final_level > FILL_MAX:
        top_up = next((phase for phase in progress['phases']
                       if phase['name'].startswith('tilt_level_top_up')), None)
        if top_up is not None:
            samples = [row for row in progress['fluid_samples'] if row['step'] <= top_up['first_step']]
            if samples:
                # The initial cutoff was early if the corrective pour
                # caused the overshoot. Calibrate using the pre-correction dose.
                early_level = samples[-1]['cup_level_m']
                held_aim = (FILL_MIN + FILL_MAX) / 2 - (measured_level_shift(result) or .0009)
                return min(150, max(0, round(60000 * (held_aim - early_level))))
    return round(60000 * ((FILL_MIN + FILL_MAX) / 2 - final_level))


def mesh(name, points, faces, *, material=None, collider=False):
    coordinates = ', '.join('(' + ', '.join(f'{v:.8f}' for v in point) + ')' for point in points)
    counts = ', '.join(str(len(face)) for face in faces)
    indices = ', '.join(str(index) for face in faces for index in face)
    schema = '(prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI"])' if collider else ''
    binding = f'rel material:binding = </root/{material}>' if material else ''
    if material:
        schema = '(prepend apiSchemas = ["MaterialBindingAPI"])'
    collision = 'uniform token physics:approximation = "convexHull"\n        token visibility = "invisible"\n        float physxCollision:contactOffset = 0.001\n        float physxCollision:restOffset = 0' if collider else ''
    return f'''    def Mesh "{name}" {schema}
    {{
        point3f[] points = [{coordinates}]
        int[] faceVertexCounts = [{counts}]
        int[] faceVertexIndices = [{indices}]
        uniform token subdivisionScheme = "none"
        {binding}
        {collision}
    }}\n'''


def radial(radius, z, index, segments=SEGMENTS):
    angle = 2 * math.pi * index / segments
    return radius * math.cos(angle), radius * math.sin(angle), z


def surface(name, rings, material):
    count = VISUAL_SEGMENTS
    points = [radial(radius, z, i, count) for z, radius in rings for i in range(count)]
    faces = []
    for row in range(len(rings) - 1):
        base, above = row * count, (row + 1) * count
        for i in range(count):
            j = (i + 1) % count
            faces.append([base + i, base + j, above + j, above + i])
    return mesh(name, points, faces, material=material)


def solid_layer(name, base, top, collider=False, material=None, segments=SEGMENTS):
    points = [radial(radius, z, i, segments) for z, radius in (base, top) for i in range(segments)]
    quads = [[i, (i+1) % segments, segments + (i+1) % segments, segments + i]
             for i in range(segments)]
    return mesh(name, points, [list(reversed(range(segments))),
                               list(range(segments, 2*segments)), *quads],
                material=material, collider=collider)


def preview_material(name, color, opacity, roughness=.30):
    return f'''    def Material "{name}"
    {{
        token outputs:surface.connect = </root/{name}/Shader.outputs:surface>
        def Shader "Shader"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = {color}
            float inputs:ior = 1.43
            float inputs:opacity = {opacity}
            float inputs:roughness = {roughness}
            token outputs:surface
        }}
    }}\n'''


def clear_material(name, color, opacity, specular):
    return f"""    def Material "{name}"
    {{
        token outputs:mdl:surface.connect = </root/{name}/Surface.outputs:out>
        def Shader "Surface"
        {{
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
            color3f inputs:diffuse_color_constant = {color}
            bool inputs:enable_opacity = true
            float inputs:opacity_constant = {opacity}
            float inputs:opacity_threshold = 0
            float inputs:specular_level = {specular}
            float inputs:reflection_roughness_constant = 0.22
            token outputs:out
        }}
    }}
"""


def save_usd(path, prims, rigid=False):
    schema = '(prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])' if rigid else ''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'''#usda 1.0
(
    defaultPrim = "root"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "root" {schema}
{{
{''.join(prims)}
}}
''')


def make_vessel(role, spec):
    rings = spec['rings']
    wall = spec['wall']
    bottom_depth = .014 if role == 'bottle' else .009
    base_collider = f'''    def Cylinder "BaseCollider" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI"])
    {{
        uniform token axis = "Z"
        double radius = {rings[0][1]}
        double height = {bottom_depth}
        double3 xformOp:translate = (0, 0, {bottom_depth/2})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        token visibility = "invisible"
        float physxCollision:contactOffset = 0.0015
        float physxCollision:restOffset = 0
    }}
'''
    lip_z, lip_radius = rings[-1]
    bottom_radius = rings[0][1]
    foot_height = .0032
    foot_radius = vessel_radius(rings, foot_height)
    wall_end = lip_z - .0018
    wall_end_radius = vessel_radius(rings, wall_end)
    wall_rings = [(foot_height, foot_radius), *rings[1:-1], (wall_end, wall_end_radius)]
    lip_rings = [(wall_end, wall_end_radius), (lip_z-.0005, lip_radius),
                 (lip_z, lip_radius-.0004), (lip_z, lip_radius-wall+.0004),
                 (lip_z-.0016, lip_radius-wall)]
    base_rings = [(0., bottom_radius-.0004), (.0006, bottom_radius), (foot_height, foot_radius)]
    if role == 'bottle':
        # The human source cup is pink molded plastic, with an open mouth and no scale.
        body = [preview_material('OuterPink', (.56, .287, .376), 1., .46),
                preview_material('InnerPink', (.45, .218, .294), 1., .49),
                preview_material('PinkRim', (.63, .34, .431), 1., .38),
                surface('ShellMesh', wall_rings, 'OuterPink'),
                surface('InsidePink', [(z, r-wall) for z, r in reversed(rings[1:])], 'InnerPink'),
                surface('RimVisual', lip_rings, 'PinkRim'),
                surface('BottomVisual', base_rings, 'OuterPink'),
                solid_layer('BottomPink', (.0001, bottom_radius-wall), (.006, rings[1][1]-wall),
                            material='InnerPink', segments=VISUAL_SEGMENTS)]
    else:
        clear_tint = (.63, .72, .79)
        lip_rings[1] = (lip_z-.0005, lip_radius+.0006)
        lip_rings[2] = (lip_z, lip_radius+.0003)
        marked_heights = (TARGET_LEVEL-MARK_HALF_WIDTH, TARGET_LEVEL+MARK_HALF_WIDTH)
        body = [clear_material('Shell', clear_tint, SHELL_OPACITY, .12),
                preview_material('Rim', (.40, .51, .57), RIM_OPACITY, .31),
                preview_material('Foot', (.42, .53, .59), FOOT_OPACITY, .34),
                clear_material('BaseFace', (.62, .73, .79), BASE_OPACITY, .18),
                preview_material('Mark', (.012, .012, .012), 1., .38),
                surface('ShellMesh', wall_rings, 'Shell'),
                surface('RimVisual', lip_rings, 'Rim'),
                surface('BottomVisual', base_rings, 'Foot'),
                solid_layer('BottomGlass', (.0001, bottom_radius-wall),
                            (foot_height-.0004, foot_radius-wall), material='BaseFace',
                            segments=VISUAL_SEGMENTS),
                surface('LevelMark', [(z, vessel_radius(rings, z)+.00045)
                                      for z in marked_heights], 'Mark')]
    body.append(base_collider)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    collision_rings = rings[1:]
    for band, ((z0, r0), (z1, r1)) in enumerate(zip(collision_rings, collision_rings[1:])):
        for i in range(SEGMENTS):
            points = [radial(r - thickness, z, index)
                      for z, r in [(z0-.00018, r0), (z1+.00018, r1)]
                      for thickness in (0, wall + .0004) for index in (i, i+1)]
            body.append(mesh(f'Wall_{band}_{i}', points, faces, collider=True))
    folder = OBJECTS / 'Rigid' / f'icl025_{role}_{ASSET_REVISION}' / '00000'
    asset = folder / 'object.usd'
    save_usd(asset, body, rigid=True)
    radius = max(r for _, r in rings)
    size = [2*radius, 2*radius, rings[-1][0]]
    bbox = {'vertices': list(product((-radius, radius), (-radius, radius), (0., rings[-1][0]))),
            'extents': size}
    physics = {'type': 'rigid', 'mass': spec['mass'], 'size': size, 'restitution': 0.,
               'static_friction': 1.15, 'dynamic_friction': 1.}
    write_json(folder / 'metadata.json', {'geometry': {'aligned_bbox': bbox, 'oriented_bbox': bbox,
                                                       'radius': math.hypot(radius, rings[-1][0])},
                                         'visual': {'visible': True}, 'physics': physics})
    return asset


def make_liquid():
    official = OFFICIAL / 'Object/RoboDojo/Fluid/wuliangye/00000/metadata.json'
    folder = OBJECTS / f'Fluid/icl025_drink_{ASSET_REVISION}/00000'
    asset = folder / 'object.usd'
    geometry = solid_layer('model', (-.031, .026), (.031, .027))
    save_usd(asset, [geometry])
    metadata = json.loads(official.read_text())
    metadata['visual'].update(visual_mdl_path=str(RED_LIQUID_MDL), scale=[1., 1., 1.])
    metadata['physics']['particle_system'].update(max_velocity=3)
    write_json(folder / 'metadata.json', metadata)
    return asset


def prepare_assets():
    local_robodojo = ASSETS / 'Object/RoboDojo'
    paths = [make_vessel(role, spec) for role, spec in VESSELS.items()]
    paths.extend((make_liquid(), RED_LIQUID_MDL))
    for parent in (Path('Object/RoboDojo/Rigid'), Path('Object/RoboDojo/Fluid'),
                   Path('Object/RoboDojo'), Path('Object'), Path('.')):
        for original in (OFFICIAL / parent).iterdir():
            link = ASSETS / parent / original.name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(original, target_is_directory=original.is_dir())
    manifest = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    write_json(ASSETS / 'manifest.json', manifest)


def entry(kind, category, label, pos, plane, mode):
    metadata = json.loads((OBJECTS / kind / category / '00000/metadata.json').read_text())
    x, y, _ = pos
    return {'category': category, 'category_idx': 0, 'group': None, 'xlim': [x, x], 'ylim': [y, y],
            'zlim': None, 'qpos': IDENTITY, 'rotate_deg': 0, 'rotate_rand': False,
            'relative_plane': plane, 'place_tag': None, 'margin': .005, 'check_mode': mode,
            'need_check_stable': True, 'label': label, 'default_pos': pos, 'default_ori': IDENTITY,
            'scale': [1., 1., 1.], 'physics': metadata['physics'], 'visual': metadata['visual']}


def make_layout(record, *, source_shift=(0., 0.), cup_shift=(0., 0.), rule='target_level'):
    from shared_runtime.camera_profile import (
        OFFICIAL_CAMERA_BACK_M, OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG,
        OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M, OFFICIAL_TABLETOP_HEIGHT_M,
    )
    origin_y = (OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M *
                math.tan(math.radians(OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG)) - OFFICIAL_CAMERA_BACK_M)
    rigid = {}
    for role, shift in [('bottle', source_shift), ('cup', cup_shift)]:
        x, y = record['objects'][role]['table_xy_m']
        position = [x + shift[0], y + shift[1] + origin_y, OFFICIAL_TABLETOP_HEIGHT_M + .0004]
        category = f'icl025_{role}_{ASSET_REVISION}'
        rigid[category] = [entry('Rigid', category, role, position, 'Table', 'bbox')]
    source = rigid[f'icl025_bottle_{ASSET_REVISION}'][0]['default_pos']
    fluid = entry('Fluid', f'icl025_drink_{ASSET_REVISION}', 'wine', [source[0], source[1], source[2] + .055],
                  'bottle', 'enforce')
    fluid.update(xlim=[0., 0.], ylim=[0., 0.], zlim=[.055, .055])
    if rule == 'full_transfer':
        fluid['visual']['scale'] = [1., 1., .55]
    native = {'Rigid': rigid, 'Fluid': {f'icl025_drink_{ASSET_REVISION}': [fluid]}, 'ProhibitedArea': []}
    return {'layout': native, 'source_shift_xy_m': list(source_shift), 'cup_shift_xy_m': list(cup_shift),
            'amount_rule': rule, 'seed': record['seed'], 'human': record}


if __name__ == '__main__':
    prepare_assets()
