"""Measured rotation and axial feed for nuts on stationary official bolts."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
import json
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
VERSION = 't14_fixed_bolt_insertion_depth_8mm_v1'
ENTRY_DEPTH_M = 0.0035
MIN_ENTRY_DEPTH_M = 0.0025
TARGET_DEPTH_M = 0.008
LEAD_M_PER_TURN = 0.003
DIRECTION = -1
STROKE_RAD = np.deg2rad(120.0)
SEGMENT_RAD = np.deg2rad(10.0)
MAX_STROKES = 18

def entry_ready(metrics):
    """Start turning at measured first engagement instead of forcing axial seating."""
    return bool(np.isfinite([metrics['depth_m'], metrics['xy_error_m'], metrics['axis_error_deg']]).all() and MIN_ENTRY_DEPTH_M <= metrics['depth_m'] <= ENTRY_DEPTH_M + 0.0005 and (metrics['xy_error_m'] < 0.001) and (metrics['axis_error_deg'] < 10.0))

def thread_geometry():
    return _public_loads((Path(__file__).resolve().parents[1] / 'assets/fasten_screws_usd_bundle/thread_geometry.json').read_text())

def entry_rotation(bolt):
    g = thread_geometry()
    angle = g['engagement_phase_rad'] + DIRECTION * 2 * np.pi * ENTRY_DEPTH_M / LEAD_M_PER_TURN
    return matrix(bolt) @ Rotation.from_euler('z', angle).as_matrix()

def configure_contacts(episode):
    """Preserve native meshes and static bolts; retain fine thread contact detail."""
    from pxr import Usd, UsdPhysics, UsdGeom, PhysxSchema, Sdf
    records = {}
    for (name, obj) in {**episode.native_objects, **episode.geometry_objects}.items():
        if not name.startswith(('nut', 'bolt')):
            continue
        root = episode.stage.GetPrimAtPath(obj.prim_path)
        if name.startswith('bolt'):
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if name.startswith('nut'):
            for prim in Usd.PrimRange(root):
                if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                body.CreateSolverPositionIterationCountAttr(128)
                body.CreateSolverVelocityIterationCountAttr(32)
                body.CreateMaxDepenetrationVelocityAttr(0.2)
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            contact = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            with Sdf.ChangeBlock():
                contact.CreateRestOffsetAttr(0.0)
                contact.CreateContactOffsetAttr(2e-05)
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdPhysics.MeshCollisionAPI(prim)
                if name.startswith('bolt'):
                    mesh.CreateApproximationAttr('none')
                elif mesh.GetApproximationAttr().Get() == 'sdf':
                    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr(1024)
                records[str(prim.GetPath())] = mesh.GetApproximationAttr().Get()
    return dict(policy='fixed_native_bolt_full_mesh_nut_sdf1024_v1', contact_offset_m=2e-05, geometry_unchanged=True, collision_meshes=records)

@contextmanager
def task_contacts(result):
    """Configure native instances before PhysX creates their rigid-body views."""
    from env.scene_manager.objects.rigid import RigidObject
    from env.scene_manager.objects.geometry import GeometryObject
    originals = {RigidObject: RigidObject.__init__, GeometryObject: GeometryObject.__init__}

    def wrap(cls):
        original = originals[cls]

        def initialize(instance, *args, **kwargs):
            original(instance, *args, **kwargs)
            name = str(instance.instance_config.get('label', ''))
            if not name.startswith(('nut', 'bolt')):
                return
            episode = SimpleNamespace(stage=instance.stage, native_objects={name: instance} if name.startswith('nut') else {}, geometry_objects={name: instance} if name.startswith('bolt') else {})
            report = configure_contacts(episode)
            result.setdefault('thread_contact_initialization', {})[name] = report
        return initialize
    for cls in originals:
        cls.__init__ = wrap(cls)
    try:
        yield
    finally:
        for (cls, original) in originals.items():
            cls.__init__ = original

def matrix(pose):
    return Rotation.from_quat(np.roll(pose['quaternion_wxyz'], -1)).as_matrix()

def yaw_delta(previous, current):
    relative = matrix(current) @ matrix(previous).T
    return float(np.arctan2(relative[1, 0], relative[0, 0]))

def strokes():
    remaining = (TARGET_DEPTH_M - ENTRY_DEPTH_M) / LEAD_M_PER_TURN * 2 * np.pi
    result = []
    while remaining > 1e-09:
        angle = min(STROKE_RAD, remaining)
        result.append(angle)
        remaining -= angle
    return result

def report_passed(report):
    return report.get('passed') is True and report.get('final_depth_m', 0) >= TARGET_DEPTH_M and (report.get('maximum_xy_error_m', 1) < 0.001) and (report.get('maximum_axis_error_deg', 180) < 10.0) and (report.get('maximum_unrotated_advance_m', 1) <= 0.002) and (report.get('maximum_bolt_displacement_m', 1) < 1e-05) and (report.get('maximum_bolt_rotation_rad', 1) < 0.0001)

class TighteningMonitor:

    def __init__(self, nut, bolt, metrics):
        self.last = nut
        self.bolt = bolt
        self.initial_depth = metrics['depth_m']
        self.angle = 0.0
        self.report = dict(passed=False, measured_turns=0.0, axial_advance_m=0.0, final_depth_m=metrics['depth_m'], maximum_xy_error_m=0.0, maximum_axis_error_deg=0.0, maximum_feed_residual_m=0.0, maximum_unrotated_advance_m=0.0, maximum_bolt_displacement_m=0.0, maximum_bolt_rotation_rad=0.0)

    def update(self, nut, bolt, metrics):
        delta = DIRECTION * yaw_delta(self.last, nut)
        self.last = nut
        self.angle += delta
        displacement = float(np.linalg.norm(np.asarray(bolt['position_m']) - self.bolt['position_m']))
        rotation = float(Rotation.from_matrix(matrix(bolt) @ matrix(self.bolt).T).magnitude())
        advance = metrics['depth_m'] - self.initial_depth
        residual = abs(advance - LEAD_M_PER_TURN * self.angle / (2 * np.pi))
        unrotated = max(0.0, advance - LEAD_M_PER_TURN * self.angle / (2 * np.pi))
        r = self.report
        r.update(measured_turns=self.angle / (2 * np.pi), axial_advance_m=advance, final_depth_m=metrics['depth_m'])
        for (key, value) in [('maximum_xy_error_m', metrics['xy_error_m']), ('maximum_axis_error_deg', metrics['axis_error_deg']), ('maximum_feed_residual_m', residual), ('maximum_unrotated_advance_m', unrotated), ('maximum_bolt_displacement_m', displacement), ('maximum_bolt_rotation_rad', rotation)]:
            r[key] = max(r[key], float(value))
        if not np.isfinite([self.angle, advance, residual, displacement, rotation, metrics['xy_error_m'], metrics['axis_error_deg']]).all() or displacement >= 1e-05 or rotation >= 0.0001 or (metrics['xy_error_m'] >= 0.001) or (metrics['axis_error_deg'] >= 10.0) or (unrotated > 0.002) or (abs(delta) > 0.05):
            raise RuntimeError(f'Measured tightening lost alignment, moved the bolt, or advanced without turning: {r}')
        return r

    def finish(self):
        self.report['passed'] = True
        if not report_passed(self.report):
            self.report['passed'] = False
            raise RuntimeError(f'Measured insertion depth below 8 mm or safety check failed: {self.report}')
        return self.report
