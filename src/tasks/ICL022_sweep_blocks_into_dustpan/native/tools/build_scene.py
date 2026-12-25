"""Build tabletop tools with observed dimensions and explicit sweep contact geometry."""
from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path

from shared_runtime.asset_paths import asset_root
from shared_runtime.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M

ROOT = Path(__file__).resolve().parents[1]
REPO = Path('/data0/ouziyi/workspace/RoboDojo')
TABLE_Z = OFFICIAL_TABLETOP_HEIGHT_M
BRUSH_HEAD_X = .066
BRUSH_GRIP = (-.048, 0., .013)
PAN_MOUTH_X = .054
PAN_HANDLE = (-.097, 0., .010)
PAN_INSIDE_Y = .064  # inner face of each wall: 66 mm center minus 2 mm half-thickness
PAN_BASE_Z = .004
PAN_BOXES = (
    ('Bottom',(-.017,0.,.002),(.095,.133,.004)),
    ('Back',(-.065,0.,.014),(.004,.133,.028)),
    ('SideLeft',(-.015,-.066,.012),(.101,.004,.024)),
    ('SideRight',(-.015,.066,.012),(.101,.004,.024)),
    ('Handle',(-.093,0.,.008),(.056,.018,.016)),
)
CUBE_HALF = .012
COLOR = {'broom': (.24, .40, .49), 'broom_shovel': (.19, .33, .42),
         'cube_red': (.64, .033, .074), 'cube_yellow': (.91, .65, .025),
         'cube_teal': (.017, .36, .43)}


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def make_asset(name, *, profile, directory):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    output = directory / f'{name}.usd'
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/Object')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())

    def material_and_collision(geom, color, collision):
        geom.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        if collision:
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            geom.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
            geom.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001)
            geom.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)

    def box(label, position, dimensions, *, color=COLOR[name], rotation=0., collision=True):
        prim = UsdGeom.Cube.Define(stage, f'/Object/{label}')
        prim.CreateSizeAttr(1.)
        prim.AddTranslateOp().Set(Gf.Vec3d(*position))
        if rotation:
            prim.AddRotateZOp().Set(rotation)
        prim.AddScaleOp().Set(Gf.Vec3d(*dimensions))
        material_and_collision(prim, color, collision)

    if name == 'broom':
        box('Handle', (-.036, 0., .011), (.087, .015, .020))
        box('Head', (.055, 0., .022), (.018, .090, .010))
        box('BristleCollider', (.062, 0., .008), (.017, .084, .016),
            color=(.76, .77, .73))
        for sign in (-1, 1):
            box(f'Frame{sign:+}'.replace('+','p').replace('-','n'), (.023, sign*.022, .015),
                (.049, .006, .010), rotation=sign*48.)
        for i in range(15):
            box(f'Bristles{i:02d}', (.068, (i-7)*.0058, .008),
                (.008, .0040, .016), color=(.86,.86,.82), collision=False)
    elif name == 'broom_shovel':
        for label,position,dimensions in PAN_BOXES:
            box(label,position,dimensions)
        ramp = UsdGeom.Mesh.Define(stage, '/Object/EntryRamp')
        if profile == 'beveled':
            ramp.CreatePointsAttr([(.023,-.064,0),(.060,-.064,0),(.060,.064,0),(.023,.064,0),
                                   (.023,-.064,.004),(.023,.064,.004)])
            ramp.CreateFaceVertexCountsAttr([4,4,3,3,4])
            ramp.CreateFaceVertexIndicesAttr([3,2,1,0,4,1,2,5,0,1,4,2,3,5,3,0,4,5])
        else:
            ramp.CreatePointsAttr([(.029,-.064,0),(.055,-.064,0),(.055,.064,0),(.029,.064,0),
                                   (.029,-.064,.004),(.055,-.064,.0006),(.055,.064,.0006),(.029,.064,.004)])
            ramp.CreateFaceVertexCountsAttr([4]*6)
            ramp.CreateFaceVertexIndicesAttr([3,2,1,0,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
        ramp.CreateSubdivisionSchemeAttr('none')
        material_and_collision(ramp, COLOR[name], True)
        UsdPhysics.MeshCollisionAPI.Apply(ramp.GetPrim()).CreateApproximationAttr('convexHull')
    elif profile == 'beveled':
        from itertools import product
        import numpy as np
        from scipy.spatial import ConvexHull
        half = CUBE_HALF
        inner = half-.0018
        points = []
        for axis in range(3):
            for signs in product((-1,1),repeat=3):
                point = [sign*inner for sign in signs]
                point[axis] = signs[axis]*half
                points.append(point)
        faces = ConvexHull(points).simplices.copy()
        for i, face in enumerate(faces):
            a,b,c = np.asarray(points)[face]
            if np.dot(np.cross(b-a,c-a),(a+b+c)/3) < 0:
                faces[i] = face[::-1]
        block=UsdGeom.Mesh.Define(stage,'/Object/BeveledBlock')
        block.CreatePointsAttr(points)
        block.CreateFaceVertexCountsAttr([3]*len(faces))
        block.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        block.CreateSubdivisionSchemeAttr('none')
        material_and_collision(block,COLOR[name],True)
        UsdPhysics.MeshCollisionAPI.Apply(block.GetPrim()).CreateApproximationAttr('convexHull')
    else:
        box('SolidBlock', (0., 0., 0.), (CUBE_HALF*2,)*3)
    stage.Export(str(output))
    return output


def bind_layout(source):
    from scipy.spatial.transform import Rotation
    import numpy as np

    original = asset_root(REPO) / 'Eval_Layout/RoboDojo/arx_x5/0/sweep_blocks_0.json'
    template = json.loads(original.read_text())
    labels = {'broom': 'broom', 'broom_shovel': 'broom_shovel',
              **{name: 'small_cube' for name in COLOR if name.startswith('cube_')}}
    template['Rigid'] = {kind: [] for kind in set(labels.values())}
    defaults = json.loads(original.read_text())['Rigid']
    # The camera's tabletop coordinates are metric. This batch registration
    # places the center of the human arrangement in the shared X5 reach area.
    anchor = np.array([-.025, -.10])
    shifts = {}
    for name, kind in labels.items():
        item = copy.deepcopy(defaults[kind][0])
        detected = source['poses'][name]
        xy = anchor + detected['position_m']
        yaw = detected['yaw_rad']
        q = np.roll(Rotation.from_euler('z', yaw).as_quat(), 1).tolist()
        z = TABLE_Z + (CUBE_HALF+.0006 if kind == 'small_cube' else .0006)
        item.update(label=name, default_pos=[*xy, z], default_ori=q, qpos=q, rotate_rand=False,
                    rotate_deg=0., xlim=[xy[0]]*2, ylim=[xy[1]]*2, scale=[1.]*3)
        item['physics'].pop('size', None)
        if name == 'broom_shovel':
            item['physics'].update(mass=.22, static_friction=.75, dynamic_friction=.70)
        if name == 'broom':
            item['physics'].update(mass=.045, static_friction=.85, dynamic_friction=.55)
        if kind == 'small_cube':
            item['category_idx'] = ('cube_red', 'cube_yellow', 'cube_teal').index(name)
            item['physics'].update(mass=.012, static_friction=.32, dynamic_friction=.26)
        template['Rigid'][kind].append(item)
        shifts[name] = dict(source_xy=detected['position_m'], sim_xy=xy.tolist())
    return template, dict(alignment='metric tabletop plane from source RGB-D', translation_m=anchor.tolist(),
                          objects=shifts, official_template=str(original),
                          official_template_sha256=hashlib.sha256(original.read_bytes()).hexdigest())


@contextmanager
def local_assets(profile='baseline'):
    from env.scene_manager.scene_manager import SceneManager
    directory = ROOT/'assets' if profile == 'baseline' else ROOT/'assets'/profile
    inputs = {name: str(directory/f'{name}.usd') for name in COLOR}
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
            reporter.CreateThresholdAttr(.001)
        return obj

    SceneManager.create_scene_object = create
    try:
        yield used
    finally:
        SceneManager.create_scene_object = original


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('baseline','beveled'), default='baseline')
    args=parser.parse_args()
    directory=ROOT/'assets' if args.profile=='baseline' else ROOT/'assets'/args.profile
    directory.mkdir(parents=True,exist_ok=True)
    outputs = {name: make_asset(name,profile=args.profile,directory=directory) for name in COLOR}
    save(directory/'manifest.json', {name: dict(path=str(path.relative_to(ROOT)),
         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
         provenance='manual tabletop geometry from the ICL022 clean RGB-D references')
         for name, path in outputs.items()})
    if args.profile != 'baseline':
        return
    dest = ROOT / 'layouts/official'
    dest.mkdir(exist_ok=True)
    for path in sorted((ROOT/'layouts/source').glob('*.json')):
        source = json.loads(path.read_text())
        layout, metadata = bind_layout(source)
        save(dest/path.name, layout)
        save(dest/f'{path.stem}_alignment.json', metadata)


if __name__ == '__main__':
    main()
