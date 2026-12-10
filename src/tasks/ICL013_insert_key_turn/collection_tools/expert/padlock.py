"""Task-local dynamic compound padlock with revolute core and released shackle.

A virtual keyed clutch drives the physical core only while insertion is measured.
This intentionally abstracts internal tumblers/contact torque. Neither key nor lock
poses are commanded after creation. Opening uses a PhysX joint spring, not a pose edit.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import numpy as np
from .mechanism import PadlockState, relative_key_measurement
from .geometry import quaternion_matrix_wxyz, PADLOCK_HOLE_POSITION, PADLOCK_HOLE_ROTATION, PADLOCK_OPEN_TRAVEL, PADLOCK_BODY_DIMENSIONS, PADLOCK_APPEARANCE_VERSION

def author_padlock(stage, position, quaternion, root='/World/T13Padlock'):
    """Author SI-unit rigid bodies and joints; also usable in offline USD tests."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    root_prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    root_prim.CreateAttribute('t13:appearanceVersion', Sdf.ValueTypeNames.String).Set(PADLOCK_APPEARANCE_VERSION)
    r = quaternion_matrix_wxyz(quaternion)
    q = Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*map(float, quaternion[1:])))
    paths = {}

    def body(name, offset, mass):
        path = root + '/' + name
        x = UsdGeom.Xform.Define(stage, path)
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float, np.asarray(position) + r @ np.asarray(offset))))
        x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q)
        UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(x.GetPrim())
        mass_api.CreateMassAttr(mass)
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(0.0001, 0.0001, 0.0001))
        paths[name] = path
        return path
    materials = {}

    def plastic(prim, color, roughness=0.36):
        """Use the same matte/satin plastic in native USD and CPU previews."""
        from .appearance import srgb_to_linear
        linear = srgb_to_linear(color)
        key = tuple(color) + (roughness,)
        if key not in materials:
            material = UsdShade.Material.Define(stage, root + '/Looks/plastic_' + str(len(materials)))
            shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear))
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            materials[key] = material
        UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*linear)])
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[key])

    def box(parent, name, center, size, color):
        cube = UsdGeom.Cube.Define(stage, parent + '/' + name)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3d(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        cube.GetPrim().CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(0.0002)
        cube.GetPrim().CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.0)
        UsdGeom.Imageable(cube.GetPrim()).MakeInvisible()
    b = body('body', (0, 0, 0), 0.35)
    (red, cream, blue) = ((0.65, 0.11, 0.15), (0.85, 0.8, 0.66), (0.28, 0.49, 0.66))
    (width, length, height) = PADLOCK_BODY_DIMENSIONS
    wall = (width - 0.036) / 2
    for (name, c, dims) in [('floor', (0, 0, 0.002), (width, length, 0.004)), ('lid', (0, 0, 0.042), (width, length, 0.004)), ('left', (-(0.018 + wall / 2), 0, 0.022), (wall, length, 0.036)), ('right', (0.018 + wall / 2, 0, 0.022), (wall, length, 0.036)), ('back', (0, 0.0285, 0.022), (0.036, 0.005, 0.036))]:
        box(b, name, c, dims, red)

    def profile(w, l, r):
        points = []
        for (cx, cy, start) in [(w / 2 - r, -l / 2 + r, -90), (w / 2 - r, l / 2 - r, 0), (-w / 2 + r, l / 2 - r, 90), (-w / 2 + r, -l / 2 + r, 180)]:
            for angle in np.linspace(start, start + 90, 9):
                a = math.radians(angle)
                points.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return np.asarray(points)
    outer = profile(width, length, 0.008)
    inset = profile(width - 0.006, length - 0.006, 0.005)
    vertices = []
    for (z, outline) in [(0.0, inset), (0.003, outer), (height - 0.003, outer), (height, inset)]:
        vertices.extend(((float(x), float(y), z) for (x, y) in outline))
    faces = []
    n = len(outer)
    for layer in range(3):
        for i in range(n):
            j = (i + 1) % n
            if layer == 1 and abs(outer[i, 1] + length / 2) < 1e-09 and (abs(outer[j, 1] + length / 2) < 1e-09):
                continue
            faces.append([layer * n + i, layer * n + j, (layer + 1) * n + j, (layer + 1) * n + i])
    faces.extend([list(reversed(range(n))), list(range(3 * n, 4 * n))])
    offset = len(vertices)
    for radius in ['inner', 'outer']:
        for a in np.arange(64) * 2 * math.pi / 64:
            (dx, dz) = (math.cos(a), math.sin(a))
            scale = 0.0176 if radius == 'inner' else min((width / 2 - 0.008) / max(abs(dx), 1e-12), (height / 2 - 0.003) / max(abs(dz), 1e-12))
            vertices.append((scale * dx, -length / 2, 0.022 + scale * dz))
    for i in range(64):
        faces.append([offset + i, offset + (i + 1) % 64, offset + 64 + (i + 1) % 64, offset + 64 + i])
    skin = UsdGeom.Mesh.Define(stage, b + '/toy_shell')
    skin.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices])
    skin.CreateFaceVertexCountsAttr([len(f) for f in faces])
    skin.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    skin.CreateSubdivisionSchemeAttr('none')
    skin.CreateDoubleSidedAttr(True)
    plastic(skin.GetPrim(), red, 0.52)

    def badge_disc(name, center, radius, color, scale=(1.0, 1.0, 1.0)):
        disc = UsdGeom.Cylinder.Define(stage, b + '/toy_badge/' + name)
        disc.CreateAxisAttr('Z')
        disc.CreateRadiusAttr(radius)
        disc.CreateHeightAttr(0.0008)
        disc.AddTranslateOp().Set(Gf.Vec3d(*center))
        disc.AddScaleOp().Set(Gf.Vec3d(*scale))
        plastic(disc.GetPrim(), color, 0.42)
    badge_disc('ear_left', (-0.012, 0.012, 0.0445), 0.007, blue)
    badge_disc('ear_right', (0.012, 0.012, 0.0445), 0.007, blue)
    badge_disc('ear_inner_left', (-0.012, 0.012, 0.045), 0.0037, (0.74, 0.86, 0.99))
    badge_disc('ear_inner_right', (0.012, 0.012, 0.045), 0.0037, (0.74, 0.86, 0.99))
    badge_disc('face', (0, -0.001, 0.0448), 0.0145, blue, (1.0, 0.92, 1.0))
    for (name, x) in [('eye_left', -0.005), ('eye_right', 0.005)]:
        badge_disc(name, (x, 0.002, 0.0454), 0.0015, (0.055, 0.12, 0.22))
        badge_disc(name + '_glint', (x - 0.0004, 0.0024, 0.0459), 0.00045, (1.0, 1.0, 1.0))
    badge_disc('nose', (0, -0.005, 0.0455), 0.0022, (1.0, 0.57, 0.62))
    c = body('core', PADLOCK_HOLE_POSITION, 0.025)
    for i in range(32):
        angles = np.array([i, i + 1]) * 2 * math.pi / 32
        points = []
        for y in (-0.001, 0.001):
            for radius in (0.0176, 0.021):
                for angle in angles:
                    points.append((radius * math.cos(angle), y, radius * math.sin(angle)))
        mesh = UsdGeom.Mesh.Define(stage, c + f'/rim_{i:02d}')
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
        mesh.CreateSubdivisionSchemeAttr('none')
        plastic(mesh.GetPrim(), cream, 0.38)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        mesh.GetPrim().CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(0.0002)
        mesh.GetPrim().CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.0)
    marker = UsdGeom.Cube.Define(stage, c + '/pointer')
    marker.CreateSizeAttr(1.0)
    marker.AddTranslateOp().Set(Gf.Vec3d(0.0195, -0.0012, 0))
    marker.AddScaleOp().Set(Gf.Vec3d(0.003, 0.001, 0.003))
    plastic(marker.GetPrim(), blue, 0.4)
    s = body('shackle', (0, 0, 0), 0.06)

    def rod(name, start, end):
        (start, end) = (np.array(start), np.array(end))
        delta = end - start
        cylinder = UsdGeom.Cylinder.Define(stage, s + '/' + name)
        cylinder.CreateAxisAttr('Z')
        cylinder.CreateRadiusAttr(0.004)
        cylinder.CreateHeightAttr(float(np.linalg.norm(delta)))
        cylinder.AddTranslateOp().Set(Gf.Vec3d(*map(float, (start + end) / 2)))
        cylinder.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, delta))).GetQuat())
        plastic(cylinder.GetPrim(), red, 0.3)
        UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
        cylinder.GetPrim().CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(0.0002)
        cylinder.GetPrim().CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.0)
    rod('leg_retained', (-0.025, -0.007, 0.022), (-0.025, 0.055, 0.022))
    rod('leg_released', (0.025, 0.027, 0.022), (0.025, 0.055, 0.022))
    for i in range(24):
        (a, beta) = np.array([i, i + 1]) * math.pi / 24
        rod(f'arc_{i:02d}', (0.025 * math.cos(a), 0.055 + 0.025 * math.sin(a), 0.022), (0.025 * math.cos(beta), 0.055 + 0.025 * math.sin(beta), 0.022))
    core = UsdPhysics.RevoluteJoint.Define(stage, root + '/core_joint')
    core.CreateBody0Rel().SetTargets([b])
    core.CreateBody1Rel().SetTargets([c])
    core.CreateAxisAttr('Y')
    core.CreateLocalPos0Attr(Gf.Vec3f(*PADLOCK_HOLE_POSITION))
    core.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    core.CreateLowerLimitAttr(-5.0)
    core.CreateUpperLimitAttr(95.0)
    core_drive = UsdPhysics.DriveAPI.Apply(core.GetPrim(), 'angular')
    core_drive.CreateTypeAttr('force')
    core_drive.CreateStiffnessAttr(1.0)
    core_drive.CreateDampingAttr(0.08)
    core_drive.CreateMaxForceAttr(0.3)
    core_drive.CreateTargetPositionAttr(0.0)
    shackle = UsdPhysics.PrismaticJoint.Define(stage, root + '/shackle_joint')
    shackle.CreateBody0Rel().SetTargets([b])
    shackle.CreateBody1Rel().SetTargets([s])
    shackle.CreateAxisAttr('Y')
    shackle.CreateLowerLimitAttr(0.0)
    shackle.CreateUpperLimitAttr(0.0)
    shackle_drive = UsdPhysics.DriveAPI.Apply(shackle.GetPrim(), 'linear')
    shackle_drive.CreateTypeAttr('force')
    shackle_drive.CreateStiffnessAttr(60.0)
    shackle_drive.CreateDampingAttr(4.0)
    shackle_drive.CreateMaxForceAttr(4.0)
    shackle_drive.CreateTargetPositionAttr(0.0)
    return (paths, core_drive, shackle, shackle_drive)

def initial_body_pose(episode, original):
    """Human layouts store the final body frame, without the legacy yaw shim."""
    saved = getattr(episode, 'layout_source', {}).get('padlock_body_pose')
    if saved is not None:
        p = np.asarray(saved['position_m'], dtype=float)
        q = np.asarray(saved['quaternion_wxyz'], dtype=float)
        if p.shape != (3,) or q.shape != (4,) or (not np.isfinite(np.r_[p, q]).all()) or (not np.isclose(np.linalg.norm(q), 1.0, atol=1e-06)):
            raise ValueError('Invalid fixed human padlock pose')
        return (p.copy(), q.copy())
    (p, q) = episode.pose_of(original)
    from scipy.spatial.transform import Rotation
    r = quaternion_matrix_wxyz(q) @ Rotation.from_euler('z', -60, degrees=True).as_matrix()
    xyzw = Rotation.from_matrix(r).as_quat()
    return (p, np.r_[xyzw[3], xyzw[:3]])

class RuntimePadlock:

    def __init__(self, episode):
        from pxr import Usd, UsdGeom, UsdPhysics
        from isaacsim.core.prims import SingleRigidPrim
        self.episode = episode
        original = episode.geometry_objects['slot']
        (p, q) = initial_body_pose(episode, original)
        for prim in Usd.PrimRange(episode.stage.GetPrimAtPath(original.prim_path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        UsdGeom.Imageable(episode.stage.GetPrimAtPath(original.prim_path)).MakeInvisible()
        (paths, self.core_drive, self.shackle_joint, self.shackle_drive) = author_padlock(episode.stage, p, q)
        self.parts = {name: SingleRigidPrim(prim_path=path, name='t13_' + name) for (name, path) in paths.items()}
        episode.native_env.sim_step(render=False)
        for part in self.parts.values():
            part.initialize()
        episode.native_objects.update(slot=self.parts['body'], lock_core=self.parts['core'], shackle=self.parts['shackle'])
        self.asset_snapshot = epath = episode.args.output_dir / 'padlock_scene.usda'
        from pxr import Sdf
        layer = Sdf.Layer.CreateAnonymous()
        Sdf.CopySpec(episode.stage.GetRootLayer(), '/World/T13Padlock', layer, '/T13Padlock')
        layer.Export(str(epath))
        self.state = PadlockState()
        episode.padlock_state = self.state
        episode.native_env.padlock_state = self.state
        self.released = False

    def update(self, dt):
        e = self.episode
        (bp, bq) = e.object_pose('slot')
        (kp, kq) = e.object_pose('key')
        (_, cq) = e.object_pose('lock_core')
        (sp, _) = e.object_pose('shackle')
        br = quaternion_matrix_wxyz(bq)
        cr = PADLOCK_HOLE_ROTATION.T @ br.T @ quaternion_matrix_wxyz(cq) @ PADLOCK_HOLE_ROTATION
        core_angle = math.atan2(cr[1, 0], cr[0, 0])
        opening = float((br.T @ (sp - bp))[1])
        measurement = relative_key_measurement(kp, kq, bp, bq, key_tip_z=float(np.min(np.asarray(e.key_bbox)[:, 2])))
        if hasattr(e, 'bimanual_state'):
            ready = e.observe_bimanual(dt)
            if not ready or not e.bimanual_state.started:
                measurement['depth_m'] = 0.0
        self.state.update(dt=dt, **measurement, core_angle_rad=core_angle, shackle_open_m=opening)
        target = min(90.0, max(0.0, math.degrees(self.state.turn_rad))) if self.state.engaged else 0.0
        self.core_drive.GetTargetPositionAttr().Set(target)
        if self.state.unlocked and (not self.released):
            self.shackle_joint.GetUpperLimitAttr().Set(PADLOCK_OPEN_TRAVEL)
            self.shackle_drive.GetTargetPositionAttr().Set(PADLOCK_OPEN_TRAVEL)
            self.released = True
        return self.state.report()
