"""Conservative complete-render-bound separation for ICL060 initial scenes.

All pairs must have disjoint XY world AABBs plus a 1 cm gap. This deliberately
rejects some nonintersecting meshes: source silhouette fidelity never overrides
initial geometry separation. Only initial scenes are checked, not valid later
bottle placement inside the bin.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from itertools import combinations
import numpy as np
CLEARANCE_M = 0.01
PLACEMENT_CLEARANCE_M = 0.02
BOTTLE_CLEARANCE_M = 0.06
BOTTLE_PLACEMENT_CLEARANCE_M = 0.08
POLICY = 'icl060_initial_bottle_grasp_halo_80mm_v2'

def pair_gap(a, b):
    (a, b) = (np.asarray(a, float), np.asarray(b, float))
    if a.shape != (2, 3) or b.shape != (2, 3) or (not np.isfinite([a, b]).all()) or np.any(a[1] <= a[0]) or np.any(b[1] <= b[0]):
        raise ValueError('Invalid initial geometry bounds')
    return float(np.max(np.r_[b[0, :2] - a[1, :2], a[0, :2] - b[1, :2]]))

def required_gap(a, b, *, planning=False):
    task_names = ('bottle0', 'bottle1', 'dustbin')
    if a['name'] in ('bottle0', 'bottle1') and b['name'] not in task_names or (b['name'] in ('bottle0', 'bottle1') and a['name'] not in task_names):
        return BOTTLE_PLACEMENT_CLEARANCE_M if planning else BOTTLE_CLEARANCE_M
    return PLACEMENT_CLEARANCE_M if planning else CLEARANCE_M

def audit_records(records):
    pairs = [dict(a=a['name'], b=b['name'], gap_m=pair_gap(a['world_bounds_m'], b['world_bounds_m']), required_gap_m=required_gap(a, b)) for (a, b) in combinations(records, 2)]
    failures = [p for p in pairs if p['gap_m'] < p['required_gap_m'] - 1e-07]
    report = dict(policy=POLICY, passed=not failures, object_count=len(records), pair_count=len(pairs), clearance_m=CLEARANCE_M, bottle_clearance_m=BOTTLE_CLEARANCE_M, minimum_gap_m=min((p['gap_m'] for p in pairs), default=None), failures=failures)
    if failures:
        raise ValueError('Initial object clearance failed: ' + str(report))
    return report

def robot_bounds():
    import json
    from pathlib import Path
    return _public_loads((Path(__file__).resolve().parents[1] / 'assets/hard_initial_robot_bounds.json').read_text())

def gap_3d(a, b):
    (a, b) = (np.asarray(a, float), np.asarray(b, float))
    return float(np.max(np.r_[b[0] - a[1], a[0] - b[1]]))

def audit_robot_records(records, robots=None):
    robots = robot_bounds() if robots is None else robots
    failures = [dict(object=a['name'], robot=b['name'], gap_m=gap_3d(a['world_bounds_m'], b['world_bounds_m'])) for a in records for b in robots if gap_3d(a['world_bounds_m'], b['world_bounds_m']) < 0.002 - 1e-07]
    report = dict(passed=not failures, clearance_m=0.002, robot_mesh_count=len(robots), failures=failures)
    if failures:
        raise ValueError('Initial object vs robot clearance failed: ' + str(report))
    return report

def repair_layout(layout):
    """Keep source identities/scales/rotations, move XY only to nearest safe candidate.

    Tasks take precedence over distractors. If native objects overlap, the later
    bottle moves as well. Source observations stay untouched and corrections are
    explicit. No object is removed or shrunk.
    """
    from core.common.task_hard import head_rectangle
    e = layout['ReferenceClutter']
    placed = []
    moves = []
    robots = robot_bounds()
    table = np.asarray(layout['Table']['default_pos'])
    size = np.asarray(layout['Table']['scale'])
    lower = table[:2] - size[:2] / 2 + 0.005
    upper = table[:2] + size[:2] / 2 - 0.005
    ordered = e['task_objects'] + e['objects']
    for item in ordered:
        bounds = np.asarray(item['world_bounds_m'], float)
        xs = [0.0]
        ys = [0.0]
        for other in placed:
            b = np.asarray(other['world_bounds_m'])
            gap = required_gap(item, other, planning=True)
            xs.extend([b[0, 0] - bounds[1, 0] - gap - 1e-06, b[1, 0] - bounds[0, 0] + gap + 1e-06])
            ys.extend([b[0, 1] - bounds[1, 1] - gap - 1e-06, b[1, 1] - bounds[0, 1] + gap + 1e-06])
        for other in robots:
            b = np.asarray(other['world_bounds_m'])
            if max(b[0, 2] - bounds[1, 2], bounds[0, 2] - b[1, 2]) >= 0.005:
                continue
            xs.extend([b[0, 0] - bounds[1, 0] - 0.005001, b[1, 0] - bounds[0, 0] + 0.005001])
            ys.extend([b[0, 1] - bounds[1, 1] - 0.005001, b[1, 1] - bounds[0, 1] + 0.005001])
        candidates = sorted(((x, y) for x in xs for y in ys), key=lambda xy: xy[0] ** 2 + xy[1] ** 2)
        chosen = None
        for (x, y) in candidates:
            delta = np.array([x, y, 0.0])
            b = bounds + delta
            if np.any(b[0, :2] < lower - 1e-09) or np.any(b[1, :2] > upper + 1e-09):
                continue
            rect = head_rectangle(*b)
            if np.any(rect[:2] < 0.025) or np.any(rect[2:] > 0.975):
                continue
            if any((pair_gap(b, o['world_bounds_m']) < required_gap(item, o, planning=True) - 1e-09 for o in placed)):
                continue
            if any((gap_3d(b, o['world_bounds_m']) < 0.005 - 1e-09 for o in robots)):
                continue
            chosen = delta
            break
        if chosen is None:
            raise ValueError('No safe in-frame/tabletop position for ' + item['name'])
        if np.linalg.norm(chosen) > 0:
            before = list(item['position_xyz_m'])
            item['position_xyz_m'] = (np.asarray(before) + chosen).tolist()
            item['world_bounds_m'] = (bounds + chosen).tolist()
            item['projected_bbox_xyxy_norm'] = head_rectangle(*bounds + chosen).tolist()
            item['initial_clearance_correction'] = dict(policy=POLICY, original_position_xyz_m=before, translation_xyz_m=chosen.tolist())
            moves.append(dict(name=item['name'], translation_xyz_m=chosen.tolist()))
        placed.append(item)
    native = {o['label']: o for o in [*layout['Rigid']['bottle'], layout['Geometry']['dustbin'][0]]}
    for item in e['task_objects']:
        obj = native[item['name']]
        obj['default_pos'] = list(item['position_xyz_m'])
        for (axis, key) in enumerate(('xlim', 'ylim', 'zlim')):
            obj[key] = [item['position_xyz_m'][axis]] * 2
    report = audit_records(placed)
    report['robot_clearance'] = audit_robot_records(placed)
    report['moves'] = moves
    e['initial_clearance'] = report
    return report

def rotation_without_scale(matrix):
    """Return wxyz rotation from a scaled column-vector linear transform."""
    from scipy.spatial.transform import Rotation
    (u, _, vh) = np.linalg.svd(np.asarray(matrix, float))
    orientation = u @ vh
    if np.linalg.det(orientation) < 0:
        u[:, -1] *= -1
        orientation = u @ vh
    return np.roll(Rotation.from_matrix(orientation).as_quat(), 1)

def audit_environment(env):
    """Read composed geometry, including current PhysX-synchronized task poses."""
    from core.common.hard_scene_usd import world_bounds
    from pxr import Usd, UsdGeom, Gf
    from scipy.spatial.transform import Rotation
    from itertools import product
    stage = env.scene_manager.stage
    records = []
    for kind in ('rigid', 'geometry'):
        for obj in env.scene_manager.get_objects(env_ids=[0], object_type=kind).values():
            name = obj.instance_config.get('label')
            if name in ('bottle0', 'bottle1', 'dustbin'):
                (lo, hi) = world_bounds(stage, str(obj.prim_path))
                if kind == 'rigid':
                    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(str(obj.prim_path)))
                    usd_pos = np.asarray(matrix.ExtractTranslation())
                    usd_q = rotation_without_scale(np.asarray(matrix)[:3, :3].T)
                    (pos, quat) = obj.get_world_pose()

                    def array(value):
                        if hasattr(value, 'detach'):
                            value = value.detach().cpu().numpy()
                        return np.asarray(value, float).reshape(-1)
                    (pos, quat) = (array(pos), array(quat))
                    delta = Rotation.from_quat(np.roll(quat, -1)) * Rotation.from_quat(np.roll(usd_q, -1)).inv()
                    clouds = []
                    cache = UsdGeom.XformCache()
                    for prim in Usd.PrimRange(stage.GetPrimAtPath(str(obj.prim_path)), Usd.TraverseInstanceProxies()):
                        if not prim.IsA(UsdGeom.Gprim):
                            continue
                        if prim.IsA(UsdGeom.Mesh):
                            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
                            transform = np.asarray(cache.GetLocalToWorldTransform(prim))
                            points = points @ transform[:3, :3] + transform[3, :3]
                        else:
                            (low, high) = world_bounds(stage, str(prim.GetPath()))
                            points = np.array(list(product(*zip(low, high))))
                        if points.size:
                            clouds.append(delta.apply(points - usd_pos) + pos)
                    if not clouds:
                        raise ValueError('Missing physical task render geometry')
                    points = np.concatenate(clouds)
                    (lo, hi) = (points.min(0), points.max(0))
                records.append(dict(name=name, world_bounds_m=[lo.tolist(), hi.tolist()]))
    if sorted((r['name'] for r in records)) != ['bottle0', 'bottle1', 'dustbin']:
        raise ValueError('Missing initial task geometry')
    for root in ('/World/ICL060ReferenceClutter', '/World/SharedHardDistractors'):
        prim = stage.GetPrimAtPath(root)
        if not prim:
            continue
        for child in prim.GetChildren():
            (lo, hi) = world_bounds(stage, str(child.GetPath()))
            records.append(dict(name=str(child.GetPath()), world_bounds_m=[lo.tolist(), hi.tolist()]))
    report = audit_records(records)
    report['objects'] = records
    (table_low, table_high) = world_bounds(stage, str(env.scene_manager._tables[0].prim_path))
    for record in records:
        (low, high) = np.asarray(record['world_bounds_m'])
        if low[2] < table_high[2] - 0.0001:
            raise ValueError('Initial object penetrates tabletop: ' + record['name'] + ' depth_m=' + str(table_high[2] - low[2]) + ' low=' + str(low.tolist()) + ' tabletop=' + str(table_high.tolist()))
        if np.any(low[:2] < table_low[:2]) or np.any(high[:2] > table_high[:2]):
            raise ValueError('Initial object exceeds tabletop: ' + record['name'])
    report['tabletop_penetration_tolerance_m'] = 0.0001
    report['task_table_gaps_m'] = {r['name']: float(np.asarray(r['world_bounds_m'])[0, 2] - table_high[2]) for r in records if r['name'] in ('bottle0', 'bottle1', 'dustbin')}
    robots = []
    for robot_id in (0, 1):
        root = stage.GetPrimAtPath(f'/World/envs/env_0/robot{robot_id}')
        if not root:
            raise ValueError('Missing native initial robot')
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Gprim) and '/visuals/' in str(prim.GetPath()) and (UsdGeom.Imageable(prim).ComputeVisibility() != 'invisible'):
                (low, high) = world_bounds(stage, str(prim.GetPath()))
                robots.append(dict(name=str(prim.GetPath()), world_bounds_m=[low.tolist(), high.tolist()]))
    report['robot_clearance'] = audit_robot_records(records, robots)
    return report
from contextlib import contextmanager

@contextmanager
def hard_initial_contact_margin():
    """Author a 3 mm bottle rest margin before PhysX creates the native actors.

    The fitted reference bottles otherwise briefly sink at the native reset
    step. This changes contact separation, never visual meshes or source poses.
    Clean and other task assets are outside this temporary constructor hook.
    """
    from env.scene_manager.scene_manager import SceneManager
    from pxr import PhysxSchema, UsdPhysics, Usd
    original = SceneManager.create_scene_object

    def create(manager, env_id, asset, prim_path, inst_cfg, default_pos, default_ori, scale):
        obj = original(manager, env_id, asset, prim_path, inst_cfg, default_pos, default_ori, scale)
        if inst_cfg.get('label') in ('bottle0', 'bottle1'):
            for prim in Usd.PrimRange(obj.stage.GetPrimAtPath(prim_path)):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                    body.CreateSleepThresholdAttr(0.0)
                    body.CreateStabilizationThresholdAttr(0.0)
                    body.CreateSolverPositionIterationCountAttr(64)
                    body.CreateSolverVelocityIterationCountAttr(16)
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    api.CreateContactOffsetAttr(max(0.006, float(api.GetContactOffsetAttr().Get() or 0.0)))
                    api.CreateRestOffsetAttr(0.003)
        return obj
    SceneManager.create_scene_object = create
    try:
        yield
    finally:
        SceneManager.create_scene_object = original
