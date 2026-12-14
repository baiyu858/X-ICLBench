"""Create the cream-and-wood toaster from the official wide-slot model."""
import hashlib
import json
import math
from pathlib import Path
import shutil

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils


ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'assets/usd/Articulation/toaster'
RUNTIME = ROOT / 'runtime/Assets/Object/RoboDojo/Articulation/toaster/00002'


def material(stage, name, color, roughness):
    path = '/root/Appearance/' + name
    surface = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    surface.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return surface


def paint(prim, surface):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface)
    for child in prim.GetChildren():
        if child.IsA(UsdGeom.Subset):
            UsdShade.MaterialBindingAPI.Apply(child).Bind(surface)


def rounded_rectangle(x, y, width, height, radius):
    points = []
    for dx, dy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        center = x + dx * (width / 2 - radius), y + dy * (height / 2 - radius)
        for degrees in range(start, start + 91, 15):
            angle = math.radians(degrees)
            points.append((center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle)))
    return points


def extrusion(stage, name, shape, low, high, axis, surface):
    prim = UsdGeom.Mesh.Define(stage, '/root/base/visuals/CreamShell/' + name)
    points = []
    for plane in (low, high):
        for first, second in shape:
            point = (first, plane, second) if axis == 1 else (first, second, plane)
            points.append(Gf.Vec3f(*point))
    count = len(shape)
    sides = [[i, (i + 1) % count, (i + 1) % count + count, i + count] for i in range(count)]
    faces = [list(reversed(range(count))), list(range(count, 2 * count)), *sides]
    if axis == 1:
        faces = [face[::-1] for face in faces]
    prim.CreatePointsAttr(points)
    prim.CreateFaceVertexCountsAttr([len(face) for face in faces])
    prim.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    prim.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    paint(prim.GetPrim(), surface)


def oval(x, z, rx, rz):
    return [(x + rx * math.cos(a * math.tau / 32), z + rz * math.sin(a * math.tau / 32))
            for a in range(32)]


def heart(x, z, scale):
    points = []
    for i in reversed(range(36)):
        a = math.tau * i / 36
        points.append((x + scale * 16 * math.sin(a)**3,
                       z + scale * (13 * math.cos(a) - 5 * math.cos(2*a) - 2 * math.cos(3*a) - math.cos(4*a))))
    return points


def soften(mesh, transform):
    inverse = transform.GetInverse()
    positions = []
    for point in mesh.GetPointsAttr().Get():
        x, y, z = transform.Transform(Gf.Vec3d(*point))
        shoulder = max(0., (z - .012) / .064)
        end = max(0., (abs(x - .0024) - .066) / .048)
        # The two openings end before the curved outer shoulders.
        z -= .038 * shoulder**1.25 * end**2
        if abs(y) > .045:
            x -= math.copysign(.008 * shoulder * end, x)
            y -= math.copysign(.004 * shoulder * end, y)
        positions.append(Gf.Vec3f(*inverse.Transform(Gf.Vec3d(x, y, z))))
    mesh.GetPointsAttr().Set(positions)
    mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(positions))
    mesh.GetNormalsAttr().Block()


def main():
    source = MODELS / '00001'
    dest = MODELS / '00002'
    dest.mkdir(exist_ok=True)
    shutil.copytree(source / 'SubUSDs', dest / 'SubUSDs', dirs_exist_ok=True)
    shutil.copy2(source / 'metadata.json', dest / 'metadata.json')
    path = dest / 'object.usd'
    shutil.copy2(source / 'object.usd', path)
    stage = Usd.Stage.Open(str(path))
    cream = material(stage, 'WarmIvory', (.87, .78, .66), .40)
    wood = material(stage, 'HoneyWood', (.54, .31, .15), .56)
    endgrain = material(stage, 'LightWood', (.70, .46, .26), .49)
    inset = material(stage, 'SlotLiner', (.16, .12, .09), .55)
    coral = material(stage, 'Coral', (.62, .18, .15), .48)
    blush = material(stage, 'Blush', (.79, .34, .27), .46)
    transforms = UsdGeom.XformCache(0)
    for prim in list(stage.Traverse()):
        name = str(prim.GetPath())
        if '/visuals/' not in name or not prim.IsA(UsdGeom.Mesh):
            continue
        part = name.split('/')[-3]
        if part in ('base_body_7', 'base_body_8', 'base_body_13', 'base_body_14', 'base_body_16', 'base_body_19'):
            surface = inset
        elif part.startswith(('slider_', 'button_')):
            surface = endgrain
        elif part in ('base_body_11', 'base_body_15', 'base_body_18', 'base_body_21'):
            surface = blush
        else:
            surface = cream
            soften(UsdGeom.Mesh(prim), transforms.GetLocalToWorldTransform(prim))
        paint(prim, surface)

    looks = [prim.GetPath() for prim in stage.Traverse()
             if '/visuals/' in str(prim.GetPath()) and prim.GetName() == 'Looks']
    for path_to_looks in looks:
        stage.GetPrimAtPath(path_to_looks).SetActive(False)

    extrusion(stage, 'WoodenBase', rounded_rectangle(.0024, -.0006, .227, .142, .013),
              -.0750, -.0575, 2, wood)
    for side, tag in ((1, 'Front'), (-1, 'Back')):
        def decorate(name, shape, start, stop, surface):
            low, high = sorted((side * start, side * stop))
            extrusion(stage, tag + name, shape, low, high, 1, surface)

        decorate('RoundedCheek', rounded_rectangle(.0024, .003, .212, .139, .040), .067, .072, cream)
        decorate('ControlDial', oval(.060, -.014, .020, .020), .071, .077, wood)
        decorate('DialFace', oval(.060, -.014, .015, .015), .0765, .078, endgrain)
        decorate('DialMark', oval(.059, -.004, .0017, .0017), .0775, .079, inset)
        for i, x in enumerate((-.065, -.032, .001)):
            decorate(f'WarmButton{i+1}', oval(x, -.023, .006, .006), .0715, .075, blush if i == 1 else coral)
        decorate('HeartLarge', heart(-.065, .026, .00062), .0716, .073, coral)
        decorate('HeartSmall', heart(-.041, .038, .00043), .0716, .073, blush)

    stage.GetRootLayer().Save()
    RUNTIME.mkdir(exist_ok=True)
    package = RUNTIME / 'object.usdz'
    pending = package.with_name('baking.usdz')
    if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(path)), str(pending), 'object.usd'):
        raise RuntimeError('Could not package the toaster visual asset')
    pending.replace(package)
    shutil.copy2(dest / 'metadata.json', RUNTIME / 'metadata.json')
    data = {'official_source': 'Articulation/toaster/00001', 'variant': 2,
            'authored_layer': str(path.relative_to(ROOT)),
            'package_sha256': hashlib.sha256(package.read_bytes()).hexdigest(),
            'style': 'ivory rounded body, honey-colored base and controls, coral buttons and hearts'}
    (dest / 'appearance.json').write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    main()
