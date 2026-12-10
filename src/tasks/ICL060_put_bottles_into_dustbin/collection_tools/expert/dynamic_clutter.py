"""Native movable clutter, measured Fabric poses and per-episode qualification."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import itertools
import json
from collections import deque
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .dynamic_contacts import configure

def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)

class NativeBody:
    """Read actual PhysX tensors; never fall back to authored USD transforms."""

    def __init__(self, stage, path):
        (self.stage, self.path) = (stage, path)

    def initialize(self):
        import omni.physics.tensors as tensors
        self.sim_view = tensors.create_simulation_view('numpy')
        self.sim_view.set_subspace_roots('/')
        self.view = self.sim_view.create_rigid_body_view(self.path)
        if self.view.count != 1:
            raise RuntimeError('Native dynamic actor missing: ' + self.path)
        self.get_world_pose()

    def get_world_pose(self):
        pose = np.asarray(self.view.get_transforms()).reshape(-1, 7)[0].copy()
        return (pose[:3], np.roll(pose[3:], 1))

    def get_linear_velocity(self):
        return np.asarray(self.view.get_velocities()).reshape(-1, 6)[0, :3].copy()

    def get_angular_velocity(self):
        return np.asarray(self.view.get_velocities()).reshape(-1, 6)[0, 3:].copy()

    def get_com(self):
        pose = np.asarray(self.view.get_coms()).reshape(-1, 7)[0].copy()
        return (pose[:3], np.roll(pose[3:], 1))

    def get_mass(self):
        return float(np.asarray(self.view.get_masses()).reshape(-1)[0])

    def get_sleep_threshold(self):
        from pxr import PhysxSchema
        return PhysxSchema.PhysxRigidBodyAPI(self.stage.GetPrimAtPath(self.path)).GetSleepThresholdAttr().Get()

    def set_sleep_threshold(self, value):
        from pxr import PhysxSchema
        PhysxSchema.PhysxRigidBodyAPI.Apply(self.stage.GetPrimAtPath(self.path)).CreateSleepThresholdAttr(float(value))

def attach(env, items, root_path, certificate, *, initialize=True):
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    stage = env.scene_manager.stage
    cert = _public_loads(Path(certificate).read_text())
    if not cert['asset_representatives_qualified']:
        raise ValueError('Dynamic asset representatives not qualified')
    records = []
    for item in items:
        c = cert['objects'][item['usd_path']]
        if hashlib.sha256(Path(item['usd_path']).read_bytes()).hexdigest() != c['asset_sha256']:
            raise ValueError('Dynamic asset changed: ' + item['asset_id'])
        path = root_path + '/' + item['name']
        ratio = np.asarray(item['scale_xyz']) / c['reference_scale']
        skin = c['rest_offset_m'] if c.get('rest_offset_scaling') == 'absolute_native_m' else c['rest_offset_m'] * float(ratio.max())
        skin += float(c.get('integration_contact_correction_m', 0.0))
        physics = configure(stage, path, mass_kg=c['mass_kg'], rest_offset_m=skin, decomposition=c['approximation'] == 'convexDecomposition')
        root = stage.GetPrimAtPath(path)
        if c['approximation'] == 'sdf':
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != 'invisible':
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('sdf')
                    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr(c['sdf_resolution'])
        physics['approximation'] = c['approximation']
        if not initialize:
            UsdPhysics.RigidBodyAPI(root).CreateKinematicEnabledAttr(True)
            physics['initialization_hold'] = 'kinematic_until_native_fixtures_loaded'
        (points, edges, boxes) = ([], [], [])
        cache = UsdGeom.XformCache()
        rotation = Rotation.from_quat(np.roll(item['quaternion_wxyz'], -1))
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
                continue
            if not prim.IsA(UsdGeom.Mesh):
                raise ValueError('Unqualified visible primitive ' + str(prim.GetPath()))
            mesh = UsdGeom.Mesh(prim)
            vertices = np.asarray(mesh.GetPointsAttr().Get(), float)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            vertices = rotation.inv().apply(vertices @ matrix[:3, :3] + matrix[3, :3] - item['position_xyz_m'])
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
            start = 0
            for count in mesh.GetFaceVertexCountsAttr().Get():
                face = indices[start:start + count]
                edges.append(np.stack([vertices[face], vertices[np.roll(face, -1)]], axis=1))
                start += count
            points.append(vertices)
            boxes.append(fit_mesh_box(vertices))
        points = np.concatenate(points)
        corners = np.array(list(itertools.product(*zip(points.min(0), points.max(0)))))
        body = NativeBody(stage, path)
        records.append(dict(name=item['name'], path=path, body=body, local_points=points, local_edges=np.concatenate(edges), local_corners=corners, physics=physics, certificate=c, local_mesh_boxes=boxes))
    if initialize:
        for _ in range(2):
            env.sim_step(render=False)
        for record in records:
            record['body'].initialize()
    env.quality_dynamic_clutter = records
    return dict(mode='dynamic_rigid_body', object_count=len(records), objects=[dict(name=r['name'], **r['physics']) for r in records], certificate=str(certificate))

def fit_mesh_box(points):
    """Complete vertex-enclosing OBB; its convexity also covers every face."""
    points = np.asarray(points, float)
    origin = points.mean(0)
    (_, axes) = np.linalg.eigh((points - origin).T @ (points - origin))
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    candidates = []
    for rotation in (np.eye(3), axes):
        local = points @ rotation
        low = local.min(0)
        high = local.max(0)
        half = np.maximum((high - low) / 2, 1e-07)
        candidates.append((float(np.prod(half)), rotation @ ((low + high) / 2), rotation, half))
    (_, center, rotation, half) = min(candidates, key=lambda row: row[0])
    if np.any(np.abs((points - center) @ rotation) > half + 1e-09):
        raise ValueError('Incomplete clutter envelope')
    return (center, rotation, half)

def measured_records(env):
    result = []
    for record in env.quality_dynamic_clutter:
        (p, q) = record['body'].get_world_pose()
        p = array(p).reshape(3)
        rotation = Rotation.from_quat(np.roll(array(q).reshape(4), -1)).as_matrix()
        for (number, (center, axes, half)) in enumerate(record['local_mesh_boxes']):
            world_center = rotation @ center + p
            world_rotation = rotation @ axes
            extent = np.abs(world_rotation) @ half
            result.append(dict(name=record['path'] + f'/mesh_box_{number:03d}', object_name=record['path'], center_m=world_center.tolist(), rotation=world_rotation.tolist(), half_extents_m=half.tolist(), world_bounds_m=[(world_center - extent).tolist(), (world_center + extent).tolist()], geometry='complete_visible_mesh_body_local_OBB'))
    return result

def _settle_awake(ep, tabletop_z):
    records = getattr(ep.native_env, 'quality_dynamic_clutter', [])
    if not records:
        raise ValueError('Dynamic clutter actors missing')
    history = deque(maxlen=max(2, round(1.0 / ep.physics_dt)))
    audit = dict(passed=False, mode='dynamic_rigid_body', state_source='direct_native_PhysX_tensors', maximum_wait_s=24.0, limits=dict(position_span_m=0.001, linear_speed_m_s=0.01, angular_speed_rad_s=0.1))
    ep.result['dynamic_clutter_settling'] = audit
    import omni.physics.tensors as tensors
    simulation = tensors.create_simulation_view('numpy')
    simulation.set_subspace_roots('/')
    roots = {str(r['path']).rsplit('/', 1)[0] for r in records}
    if len(roots) != 1:
        raise RuntimeError('Clutter readback needs one verified native root')
    view = simulation.create_rigid_body_view(next(iter(roots)) + '/*')
    indices = {str(path): i for (i, path) in enumerate(view.prim_paths)}
    if set(indices) != {r['path'] for r in records}:
        raise RuntimeError('Batched native clutter readback topology mismatch')
    order = [indices[r['path']] for r in records]
    audit['readback_mode'] = 'batched_direct_native_PhysX_tensors'
    initial = np.asarray(view.get_transforms())
    for (record, index) in zip(records, order):
        (position, quaternion) = record['body'].get_world_pose()
        if not np.allclose(initial[index, :3], array(position).reshape(3), atol=1e-07):
            raise RuntimeError('Native readback views disagree')
    for step in range(round(24.0 / ep.physics_dt)):
        ep.check_time_budget()
        for r in records:
            if ep._clutter_physx.is_sleeping(ep._clutter_stage_id, r['body_path_id']):
                ep._clutter_physx.wake_up(ep._clutter_stage_id, r['body_path_id'])
                audit['native_wake_calls'] = audit.get('native_wake_calls', 0) + 1
        ep.advance_initial_settling()
        poses = np.asarray(view.get_transforms()).copy()[order]
        velocities = np.asarray(view.get_velocities()).copy()[order]
        states = [(pose[:3], np.roll(pose[3:], 1), velocity[:3], velocity[3:]) for (pose, velocity) in zip(poses, velocities)]
        history.append(states)
        if len(history) < history.maxlen or step % 24:
            continue
        metrics = []
        for (i, r) in enumerate(records):
            samples = [row[i] for row in history]
            metrics.append(dict(name=r['name'], position_span_m=float(np.linalg.norm(np.ptp([s[0] for s in samples], axis=0))), orientation_span_deg=float(np.max((Rotation.from_quat(np.roll(samples[0][1], -1)).inv() * Rotation.from_quat(np.roll(np.asarray([s[1] for s in samples]), -1, axis=1))).magnitude()) * 180 / np.pi), linear_speed_m_s=float(np.linalg.norm(np.asarray([s[2] for s in samples]), axis=1).max()), angular_speed_rad_s=float(np.linalg.norm(np.asarray([s[3] for s in samples]), axis=1).max())))
        audit.update(elapsed_sim_s=(step + 1) * ep.physics_dt, metrics=metrics)
        if step % max(24, round(2.0 / ep.physics_dt / 24) * 24) == 0:
            print('DYNAMIC_SETTLING_PROGRESS', json.dumps(dict(elapsed_sim_s=audit['elapsed_sim_s'], unsettled=[m for m in metrics if any((m[k] >= v for (k, v) in audit['limits'].items()))])), flush=True)
        if all((all((m[k] < v for (k, v) in audit['limits'].items())) for m in metrics)):
            break
    else:
        raise RuntimeError('Dynamic clutter did not settle; recording and task motion not started')
    support = []
    for (i, r) in enumerate(records):
        (p, q, _, _) = states[i]
        rotation = Rotation.from_quat(np.roll(q, -1))
        points = rotation.apply(r['local_points']) + p
        low = float(points[:, 2].min())
        cutoff = low + 0.0015
        edges = rotation.apply(r['local_edges'].reshape(-1, 3)).reshape(-1, 2, 3) + p
        (a, b) = (edges[:, 0], edges[:, 1])
        crosses = (a[:, 2] < cutoff) != (b[:, 2] < cutoff)
        (a, b) = (a[crosses], b[crosses])
        candidates = [points[points[:, 2] <= cutoff]]
        if len(a):
            candidates.append(a + ((cutoff - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a))
        hull = ConvexHull(np.concatenate(candidates)[:, :2])
        (com, _) = r['body'].get_com()
        com = rotation.apply(array(com).reshape(3)) + p
        margin = float(-(hull.equations[:, :2] @ com[:2] + hull.equations[:, 2]).max())
        row = dict(name=r['name'], minimum_mesh_above_table_m=low - tabletop_z, COM_support_margin_m=margin, passed=-0.0001 <= low - tabletop_z <= 0.002 and margin >= -0.0001)
        support.append(row)
    audit['support'] = support
    if not all((r['passed'] for r in support)):
        raise RuntimeError('Dynamic clutter visible support failed: ' + str([r for r in support if not r['passed']]))
    audit['passed'] = True
    print('DYNAMIC_CLUTTER_SETTLED', json.dumps(audit), flush=True)

def settle(ep, tabletop_z):
    from omni.isaac.dynamic_control import _dynamic_control
    from pxr import UsdPhysics, PhysicsSchemaTools
    import omni.physx, omni.usd
    ep._clutter_physx = omni.physx.get_physx_simulation_interface()
    ep._clutter_stage_id = omni.usd.get_context().get_stage_id()
    dc = _dynamic_control.acquire_dynamic_control_interface()
    previous = []
    records = getattr(ep.native_env, 'quality_dynamic_clutter', [])
    for r in records:
        api = UsdPhysics.RigidBodyAPI(ep.native_env.scene_manager.stage.GetPrimAtPath(r['path']))
        if not api.GetRigidBodyEnabledAttr().Get() or api.GetKinematicEnabledAttr().Get():
            raise RuntimeError('Clutter must be an enabled nonkinematic native rigid body: ' + r['path'])
        r['body_path_id'] = PhysicsSchemaTools.sdfPathToInt(r['path'])
        ep._clutter_physx.wake_up(ep._clutter_stage_id, r['body_path_id'])
        body = r['body']
        previous.append((body, body.get_sleep_threshold()))
        body.set_sleep_threshold(0.0)
        dc.wake_up_rigid_body(dc.get_rigid_body(r['path']))
    try:
        _settle_awake(ep, tabletop_z)
        ep.result['dynamic_clutter_settling']['velocity_audit'] = 'awake native physics, no pose/velocity edits'
        ep.result['dynamic_clutter_settling']['initial_object_states'] = [dict(name=r['name'], position_m=array(r['body'].get_world_pose()[0]).reshape(3).tolist(), quaternion_wxyz=array(r['body'].get_world_pose()[1]).reshape(4).tolist(), kinematic=False, mass_kg=float(array(r['body'].get_mass()).reshape(-1)[0])) for r in records]
    finally:
        for (body, threshold) in previous:
            body.set_sleep_threshold(threshold)
