"""Open, dynamic holder collision shell derived from its official hexagonal rim."""
from contextlib import contextmanager
import numpy as np
from scipy.spatial import ConvexHull


def holder_parts(spec):
    inner = np.asarray(spec['inner_ring_xy_m'], float)
    outer = np.asarray(spec['outer_ring_xy_m'], float)
    floor, rim = spec['floor_z_m'], spec['rim_z_m']
    if inner.ndim != 2 or inner.shape[1] != 2 or len(inner) < 3 or outer.shape != inner.shape or not float(spec.get('low_m', [0, 0, 0])[2]) < floor < rim:
        raise ValueError('Invalid official holder rim/floor geometry')
    parts = []
    def prism(name, polygon, low, high, yaw=0.):
        points = np.array([[x, y, z] for z in (low, high) for x, y in polygon])
        hull = ConvexHull(points)
        faces = hull.simplices.copy()
        for i, face in enumerate(faces):
            a, b, c = points[face]
            if np.dot(np.cross(b-a, c-a), hull.equations[i, :3]) < 0:
                faces[i] = face[::-1]
        parts.append({'name': name, 'points': points, 'faces': faces, 'yaw_rad': float(yaw)})
    prism('floor', outer, float(spec.get('low_m', [0, 0, 0])[2]), floor)
    for i in range(len(inner)):
        j = (i+1) % len(inner)
        edge = outer[j]-outer[i]
        prism(f'wall_{i}', [outer[i], outer[j], inner[j], inner[i]], floor, rim,
              np.arctan2(edge[1], edge[0]))
    return parts


def install_holder_colliders(stage, path, spec):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    root = stage.GetPrimAtPath(path)
    if not root.IsValid() or not root.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('Official holder is missing its dynamic rigid body')
    original = []
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
            original.append(str(prim.GetPath()))
    parts = holder_parts(spec)
    for part in parts:
        mesh = UsdGeom.Mesh.Define(stage, path+'/T15HollowCollision/'+part['name'])
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in part['points']])
        mesh.CreateFaceVertexCountsAttr([3]*len(part['faces']))
        mesh.CreateFaceVertexIndicesAttr(part['faces'].ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateVisibilityAttr('invisible')
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        prim.AddAppliedSchema('PhysxCollisionAPI')
        prim.CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.)
        prim.CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(.0002)
    return {'policy': 'dynamic compound polygon walls and floor shell from source rim; side lattice windows conservatively closed',
            'original_colliders_disabled': original, 'convex_parts': len(parts),
            'floor_z_m': spec['floor_z_m'], 'rim_z_m': spec['rim_z_m'],
            'contact_offset_m': .0002, 'rigid_body_preserved': True,
            'visual_asset_modified': False}


@contextmanager
def hollow_holder_loading(spec):
    # Install during native object construction, before the 300 reset/settling
    # steps. Do not alter upstream files or leave this hook installed globally.
    from env.scene_manager.objects.rigid import RigidObject
    original = RigidObject._setup_physics
    reports = []
    def setup(obj):
        # Assert the real USD PhysX scene attribute before any settling steps,
        # rather than relying only on the task's copied Python config.
        from pxr import Usd, UsdPhysics, PhysxSchema
        for prim in obj.stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                PhysxSchema.PhysxSceneAPI.Apply(prim).CreateEnableSceneQuerySupportAttr(True)
        original(obj)
        if obj.instance_config.get('label') == 'pen_holder':
            reports.append(install_holder_colliders(obj.stage, obj.prim_path, spec))
        elif obj.instance_config.get('category') in ('pen', 'oil_pen'):
            from pxr import Sdf, Usd, UsdPhysics
            for prim in Usd.PrimRange(obj.stage.GetPrimAtPath(obj.prim_path)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    prim.AddAppliedSchema('PhysxCollisionAPI')
                    prim.CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.)
                    prim.CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(.0002)
    RigidObject._setup_physics = setup
    try:
        yield reports
    finally:
        RigidObject._setup_physics = original


def audit_interactions(stage, objects, report=None, expected_holder_parts=7):
    from pxr import Usd, UsdPhysics
    report = {} if report is None else report
    failures = []
    for label, obj in objects.items():
        root = stage.GetPrimAtPath(obj.prim_path)
        body = UsdPhysics.RigidBodyAPI(root)
        usd_mass = UsdPhysics.MassAPI(root).GetMassAttr().Get()
        # Once simulation is running, PhysX is authoritative; native setters
        # may update tensor state without authoring physics:mass on the stage.
        mass = float(obj.get_mass()) if hasattr(obj, 'get_mass') else usd_mass
        colliders = [str(p.GetPath()) for p in Usd.PrimRange(root)
                     if p.HasAPI(UsdPhysics.CollisionAPI)
                     and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
        dynamic = bool(body) and body.GetRigidBodyEnabledAttr().Get() is not False and body.GetKinematicEnabledAttr().Get() is not True
        issues = []
        if not dynamic: issues.append('missing or disabled dynamic rigid body')
        if mass is None or mass <= 0: issues.append(f'nonpositive mass: {mass}')
        if not colliders: issues.append('no enabled collision shapes')
        report[label] = {'dynamic': dynamic, 'mass_kg': mass, 'colliders': colliders,
                         'usd_mass_kg': usd_mass, 'prim_path': str(root.GetPath()), 'issues': issues}
        if issues: failures.append(f"{label}: {', '.join(issues)}")
    if 'pen_holder' in report and len(report['pen_holder']['colliders']) != expected_holder_parts:
        failures.append('Holder collider count mismatch')
    if failures:
        raise RuntimeError('; '.join(failures))
    return report
