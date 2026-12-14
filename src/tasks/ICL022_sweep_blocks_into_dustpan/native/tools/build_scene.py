"""Build tabletop tools with observed dimensions and explicit sweep contact geometry."""
from xiclbench.paths import expand_path
from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
from shared_runtime.asset_paths import asset_root
from shared_runtime.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M
ROOT = Path(__file__).resolve().parents[2]
REPO = Path(expand_path('${ROBODOJO_SOURCE_ROOT}'))
TABLE_Z = OFFICIAL_TABLETOP_HEIGHT_M
BRUSH_HEAD_X = 0.066
BRUSH_GRIP = (-0.048, 0.0, 0.013)
PAN_MOUTH_X = 0.054
PAN_HANDLE = (-0.097, 0.0, 0.01)
PAN_INSIDE_Y = 0.064
PAN_BASE_Z = 0.004
PAN_BOXES = (('Bottom', (-0.017, 0.0, 0.002), (0.095, 0.133, 0.004)), ('Back', (-0.065, 0.0, 0.014), (0.004, 0.133, 0.028)), ('SideLeft', (-0.015, -0.066, 0.012), (0.101, 0.004, 0.024)), ('SideRight', (-0.015, 0.066, 0.012), (0.101, 0.004, 0.024)), ('Handle', (-0.093, 0.0, 0.008), (0.056, 0.018, 0.016)))
CUBE_HALF = 0.012
COLOR = {'broom': (0.24, 0.4, 0.49), 'broom_shovel': (0.19, 0.33, 0.42), 'cube_red': (0.64, 0.033, 0.074), 'cube_yellow': (0.91, 0.65, 0.025), 'cube_teal': (0.017, 0.36, 0.43)}

def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')

def make_asset(name, *, profile, directory):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt
    output = directory / f'{name}.usd'
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/Object')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())

    def material_and_collision(geom, color, collision):
        geom.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        if collision:
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            geom.GetPrim().AddAppliedSchema('PhysxCollisionAPI')
            geom.GetPrim().CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(0.001)
            geom.GetPrim().CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.0)

    def box(label, position, dimensions, *, color=COLOR[name], rotation=0.0, collision=True):
        prim = UsdGeom.Cube.Define(stage, f'/Object/{label}')
        prim.CreateSizeAttr(1.0)
        prim.AddTranslateOp().Set(Gf.Vec3d(*position))
        if rotation:
            prim.AddRotateZOp().Set(rotation)
        prim.AddScaleOp().Set(Gf.Vec3d(*dimensions))
        material_and_collision(prim, color, collision)
    if name == 'broom':
        box('Handle', (-0.036, 0.0, 0.011), (0.087, 0.015, 0.02))
        box('Head', (0.055, 0.0, 0.022), (0.018, 0.09, 0.01))
        box('BristleCollider', (0.062, 0.0, 0.008), (0.017, 0.084, 0.016), color=(0.76, 0.77, 0.73))
        for sign in (-1, 1):
            box(f'Frame{sign:+}'.replace('+', 'p').replace('-', 'n'), (0.023, sign * 0.022, 0.015), (0.049, 0.006, 0.01), rotation=sign * 48.0)
        for i in range(15):
            box(f'Bristles{i:02d}', (0.068, (i - 7) * 0.0058, 0.008), (0.008, 0.004, 0.016), color=(0.86, 0.86, 0.82), collision=False)
    elif name == 'broom_shovel':
        for label, position, dimensions in PAN_BOXES:
            box(label, position, dimensions)
        ramp = UsdGeom.Mesh.Define(stage, '/Object/EntryRamp')
        if profile == 'beveled':
            ramp.CreatePointsAttr([(0.023, -0.064, 0), (0.06, -0.064, 0), (0.06, 0.064, 0), (0.023, 0.064, 0), (0.023, -0.064, 0.004), (0.023, 0.064, 0.004)])
            ramp.CreateFaceVertexCountsAttr([4, 4, 3, 3, 4])
            ramp.CreateFaceVertexIndicesAttr([3, 2, 1, 0, 4, 1, 2, 5, 0, 1, 4, 2, 3, 5, 3, 0, 4, 5])
        else:
            ramp.CreatePointsAttr([(0.029, -0.064, 0), (0.055, -0.064, 0), (0.055, 0.064, 0), (0.029, 0.064, 0), (0.029, -0.064, 0.004), (0.055, -0.064, 0.0006), (0.055, 0.064, 0.0006), (0.029, 0.064, 0.004)])
            ramp.CreateFaceVertexCountsAttr([4] * 6)
            ramp.CreateFaceVertexIndicesAttr([3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
        ramp.CreateSubdivisionSchemeAttr('none')
        material_and_collision(ramp, COLOR[name], True)
        UsdPhysics.MeshCollisionAPI.Apply(ramp.GetPrim()).CreateApproximationAttr('convexHull')
    elif profile == 'beveled':
        from itertools import product
        import numpy as np
        from scipy.spatial import ConvexHull
        half = CUBE_HALF
        inner = half - 0.0018
        points = []
        for axis in range(3):
            for signs in product((-1, 1), repeat=3):
                point = [sign * inner for sign in signs]
                point[axis] = signs[axis] * half
                points.append(point)
        faces = ConvexHull(points).simplices.copy()
        for i, face in enumerate(faces):
            a, b, c = np.asarray(points)[face]
            if np.dot(np.cross(b - a, c - a), (a + b + c) / 3) < 0:
                faces[i] = face[::-1]
        block = UsdGeom.Mesh.Define(stage, '/Object/BeveledBlock')
        block.CreatePointsAttr(points)
        block.CreateFaceVertexCountsAttr([3] * len(faces))
        block.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        block.CreateSubdivisionSchemeAttr('none')
        material_and_collision(block, COLOR[name], True)
        UsdPhysics.MeshCollisionAPI.Apply(block.GetPrim()).CreateApproximationAttr('convexHull')
    else:
        box('SolidBlock', (0.0, 0.0, 0.0), (CUBE_HALF * 2,) * 3)
    stage.Export(str(output))
    return output

def bind_layout(source):
    from scipy.spatial.transform import Rotation
    import numpy as np
    original = asset_root(REPO) / 'Eval_Layout/RoboDojo/arx_x5/0/sweep_blocks_0.json'
    template = json.loads(original.read_text())
    labels = {'broom': 'broom', 'broom_shovel': 'broom_shovel', **{name: 'small_cube' for name in COLOR if name.startswith('cube_')}}
    template['Rigid'] = {kind: [] for kind in set(labels.values())}
    defaults = json.loads(original.read_text())['Rigid']
    anchor = np.array([-0.025, -0.1])
    shifts = {}
    for name, kind in labels.items():
        item = copy.deepcopy(defaults[kind][0])
        detected = source['poses'][name]
        xy = anchor + detected['position_m']
        yaw = detected['yaw_rad']
        q = np.roll(Rotation.from_euler('z', yaw).as_quat(), 1).tolist()
        z = TABLE_Z + (CUBE_HALF + 0.0006 if kind == 'small_cube' else 0.0006)
        item.update(label=name, default_pos=[*xy, z], default_ori=q, qpos=q, rotate_rand=False, rotate_deg=0.0, xlim=[xy[0]] * 2, ylim=[xy[1]] * 2, scale=[1.0] * 3)
        item['physics'].pop('size', None)
        if name == 'broom_shovel':
            item['physics'].update(mass=0.22, static_friction=0.75, dynamic_friction=0.7)
        if name == 'broom':
            item['physics'].update(mass=0.045, static_friction=0.85, dynamic_friction=0.55)
        if kind == 'small_cube':
            item['category_idx'] = ('cube_red', 'cube_yellow', 'cube_teal').index(name)
            item['physics'].update(mass=0.012, static_friction=0.32, dynamic_friction=0.26)
        template['Rigid'][kind].append(item)
        shifts[name] = dict(source_xy=detected['position_m'], sim_xy=xy.tolist())
    return (template, dict(alignment='metric tabletop plane from source RGB-D', translation_m=anchor.tolist(), objects=shifts, official_template=str(original), official_template_sha256=hashlib.sha256(original.read_bytes()).hexdigest()))

@contextmanager
def local_assets(profile='baseline'):
    from env.scene_manager.scene_manager import SceneManager
    directory = ROOT / 'assets' if profile == 'baseline' else ROOT / 'assets' / profile
    inputs = {name: str(directory / f'{name}.usd') for name in COLOR}
    original = SceneManager.create_scene_object
    used = {}

    def create(manager, env_id, asset, prim_path, instance, position, rotation, scale):
        name = instance.get('label')
        if name in inputs:
            asset = inputs[name]
            used[name] = asset
        obj = original(manager, env_id, asset, prim_path, instance, position, rotation, scale)
        if name == 'broom':
            from pxr import PhysxSchema
            reporter = PhysxSchema.PhysxContactReportAPI.Apply(manager.stage.GetPrimAtPath(prim_path))
            reporter.CreateThresholdAttr(0.001)
        return obj
    SceneManager.create_scene_object = create
    try:
        yield used
    finally:
        SceneManager.create_scene_object = original

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('baseline', 'beveled'), default='baseline')
    args = parser.parse_args()
    directory = ROOT / 'assets' if args.profile == 'baseline' else ROOT / 'assets' / args.profile
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {name: make_asset(name, profile=args.profile, directory=directory) for name in COLOR}
    save(directory / 'manifest.json', {name: dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), provenance='manual tabletop geometry from the ICL022 clean RGB-D references') for name, path in outputs.items()})
    if args.profile != 'baseline':
        return
    dest = ROOT / 'layouts/official'
    dest.mkdir(exist_ok=True)
    for path in sorted((ROOT / 'layouts/source').glob('*.json')):
        source = json.loads(path.read_text())
        layout, metadata = bind_layout(source)
        save(dest / path.name, layout)
        save(dest / f'{path.stem}_alignment.json', metadata)
if __name__ == '__main__':
    main()
