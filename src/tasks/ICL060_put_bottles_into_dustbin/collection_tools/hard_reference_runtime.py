"""Explicit loader for ICL060 image-evidenced Hard reference layouts.

Native task JSON and the ReferenceClutter extension must be handled separately:
the native LayoutManager interprets unknown top-level keys as physics groups.
This module never samples new clutter or silently accepts a changed camera.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]
PRIM_ROOT = '/World/ICL060ReferenceClutter'
TASK_ROOT = '/World/ICL060ReferenceTaskAudit'
_HASH_CACHE = {}

def digest(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for data in iter(lambda : stream.read(1024 * 1024), b''):
                h.update(data)
        _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]

def transformed_bounds(item):
    bounds = np.asarray(item['local_bounds_m'], float)
    points = np.array(list(product(*zip(*bounds))))
    q = item['quaternion_wxyz']
    r = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    points = points * np.asarray(item['scale_xyz']) @ r.T + item['position_xyz_m']
    return (points.min(0), points.max(0))

def validate_layout(layout):
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    from core.common.task_hard import head_rectangle, require_in_frame
    from core.common.table_appearance import HARD_TABLE_STYLES
    from .hard_reference_annotations import clutter_anchors
    e = layout.get('ReferenceClutter')
    if not isinstance(e, dict) or e.get('schema_version') != 1 or e.get('task') != 'ICL060' or (e.get('coordinate_frame') != 'world_xyz_m'):
        raise ValueError('Expected ICL060 Hard ReferenceClutter schema_version=1')
    if e.get('camera_profile') != _public_loads(json.dumps(asdict(DEFAULT_SCENE_PROFILE.camera))):
        raise ValueError('Shared main camera changed; refit/revalidate the Hard layouts')
    table = layout['Table']
    top = table['default_pos'][2] + table['scale'][2] / 2
    if abs(top - e['tabletop_z_m']) > 1e-07:
        raise ValueError('Table height mismatch')
    if e['table_style'] not in HARD_TABLE_STYLES:
        raise ValueError('Unknown table style')
    source_session = e['source']['session']
    if not re.fullmatch('session_0[0-7][0-9]', source_session) or int(source_session[-3:]) >= 75:
        raise ValueError('Invalid source session')
    (style, anchors) = clutter_anchors(int(source_session[-3:]))
    if any(('original_asset_id' in a for a in e['objects'])):
        from .quality_scene_runtime import load_verified
        (approved, _, _) = load_verified(int(source_session[-3:]), 42)
        if layout != approved:
            raise ValueError('Unified reference differs from approved layout')
    if e['table_style'] != style or [(a['name'], a.get('original_asset_id', a['asset_id'])) for a in e['objects']] != [(a[0], a[1]) for a in anchors]:
        raise ValueError('Missing/extra/replaced source clutter or incorrect source table style')
    if e.get('annotation_sha256') != digest(Path(__file__).with_name('hard_reference_annotations.py')):
        raise ValueError('Source annotation version changed; rebuild layouts')
    if [a['name'] for a in e['task_objects']] != ['dustbin', 'bottle0', 'bottle1']:
        raise ValueError('Wrong task object set')
    names = [a['name'] for a in e['objects'] + e['task_objects']]
    if not names or len(names) != len(set(names)):
        raise ValueError('Duplicate/empty object set')
    for item in e['objects'] + e['task_objects']:
        if not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', item['name']):
            raise ValueError('Unsafe prim name')
        for (key, n) in [('position_xyz_m', 3), ('quaternion_wxyz', 4), ('scale_xyz', 3)]:
            value = np.asarray(item[key], float)
            if value.shape != (n,) or not np.isfinite(value).all():
                raise ValueError(f'Invalid {key}')
        if np.any(np.asarray(item['scale_xyz']) <= 0) or not np.isclose(np.linalg.norm(item['quaternion_wxyz']), 1.0, atol=1e-06):
            raise ValueError('Invalid scale or quaternion')
        if digest(item['usd_path']) != item['asset_sha256']:
            raise ValueError(f"Changed asset {item['name']}")
        for (path, expected) in item['dependency_sha256'].items():
            if digest(path) != expected:
                raise ValueError(f'Changed asset dependency {path}')
        (low, high) = transformed_bounds(item)
        if not np.allclose([low, high], item['world_bounds_m'], atol=1e-07):
            raise ValueError('Stored transform/bounds differ')
        if abs(low[2] - top) > 0.0001:
            raise ValueError('Object is not resting on tabletop')
        rect = head_rectangle(low, high)
        require_in_frame(rect, item['name'])
        if np.any(rect[:2] < 0.025 - 1e-06) or np.any(rect[2:] > 0.975 + 1e-06):
            raise ValueError('2.5% FOV margin violated')
        if not np.allclose(rect, item['projected_bbox_xyxy_norm'], atol=1e-07):
            raise ValueError('Stored image projection differs')
        t = np.asarray(table['default_pos'])
        s = np.asarray(table['scale'])
        if np.any(low[:2] < t[:2] - s[:2] / 2 + 0.0049) or np.any(high[:2] > t[:2] + s[:2] / 2 - 0.0049):
            raise ValueError('Object exceeds tabletop with 5mm margin')
    native = {o['label']: o for o in [*layout['Rigid']['bottle'], layout['Geometry']['dustbin'][0]]}
    for item in e['task_objects']:
        obj = native[item['name']]
        for (nk, ek) in [('default_pos', 'position_xyz_m'), ('default_ori', 'quaternion_wxyz'), ('scale', 'scale_xyz')]:
            if not np.allclose(obj[nk], item[ek], atol=1e-08):
                raise ValueError('Native task pose/scale differs from reference')
    from .hard_initial_clearance import audit_records
    audit_records(e['task_objects'] + e['objects'])
    from .hard_initial_clearance import audit_robot_records
    audit_robot_records(e['task_objects'] + e['objects'])
    return e

def load_layout(path):
    layout = _public_loads(Path(path).read_text())
    validate_layout(layout)
    return layout

def prepare_hard_episode(source, seed, output):
    """Validate and retain the exact saved task/clutter scene before Kit launch."""
    source = Path(source).resolve(strict=True)
    layout = load_layout(source)
    e = layout['ReferenceClutter']
    assets = {o['name']: o['usd_path'] for o in e['task_objects']}
    metadata = dict(source_layout=str(source), source_layout_sha256=digest(source), assets=assets, asset_sha256={k: digest(v) for (k, v) in assets.items()}, layout_policy='hard_reference_frozen_scene_v1', hard=True, layout_session=int(e['source']['session'][-3:]), clutter_count=len(e['objects']), table_style=e['table_style'], camera_profile=e['camera_profile'], estimated_camera_alignment=True, clutter_physics_mode='visual_only_noncolliding', seed=seed)
    for (name, value) in [('source_layout.json', layout), ('layout.json', layout), ('scene_metadata.json', metadata)]:
        (Path(output) / name).write_text(json.dumps(value, indent=2) + '\n')
    return (layout, metadata)

def native_layout(layout):
    return {k: v for (k, v) in layout.items() if k != 'ReferenceClutter'}

def clear_reference_clutter(env_or_stage):
    stage = getattr(getattr(env_or_stage, 'scene_manager', None), 'stage', env_or_stage)
    if stage.GetPrimAtPath(PRIM_ROOT):
        stage.RemovePrim(PRIM_ROOT)

def exact_visible_mesh_bounds(stage, path):
    """Use all visible vertices; nested rotated USD boxes overestimate support."""
    from pxr import Usd, UsdGeom
    cache = UsdGeom.XformCache()
    points = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if not prim.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        if not prim.IsA(UsdGeom.Mesh):
            raise ValueError('Unqualified visible primitive ' + str(prim.GetPath()))
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        if vertices.size:
            points.append(vertices @ matrix[:3, :3] + matrix[3, :3])
    if not points:
        raise ValueError('No complete visible mesh ' + path)
    points = np.concatenate(points)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite visible mesh ' + path)
    return (points.min(0), points.max(0))

def _compose(stage, root_path, items, tabletop_z):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdLux
    from core.common.hard_scene_usd import world_bounds
    from core.common.task_hard import head_rectangle, require_in_frame
    if stage.GetPrimAtPath(root_path):
        stage.RemovePrim(root_path)
    UsdGeom.Xform.Define(stage, root_path)
    records = []
    try:
        for item in items:
            path = root_path + '/' + item['name']
            root = UsdGeom.Xform.Define(stage, path)
            root.AddTranslateOp().Set(Gf.Vec3d(*item['position_xyz_m']))
            q = item['quaternion_wxyz']
            root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
            root.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*item['scale_xyz']))
            asset = stage.DefinePrim(path + '/Asset', 'Xform')
            if not asset.GetReferences().AddReference(item['usd_path']):
                raise ValueError('USD reference failed')
            count = 0
            for prim in Usd.PrimRange(asset):
                if prim.IsA(UsdGeom.Camera) or prim.HasAPI(UsdLux.LightAPI):
                    raise ValueError('Asset adds a camera/light')
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                count += int(prim.IsA(UsdGeom.Gprim))
            if not count:
                raise ValueError('Empty composed asset')
            (low, high) = exact_visible_mesh_bounds(stage, path)
            expected = np.asarray(item['world_bounds_m'])
            if np.any(low < expected[0] - 0.0001) or np.any(high > expected[1] + 0.0001):
                raise ValueError(f"Composed geometry exceeds fitted bounds: {item['name']}")
            if abs(low[2] - tabletop_z) > 0.0001:
                raise ValueError('Composed object unsupported')
            rect = head_rectangle(low, high)
            require_in_frame(rect, item['name'])
            records.append(dict(name=item['name'], prim_path=path, world_bounds_m=[low.tolist(), high.tolist()], projected_bbox_xyxy_norm=rect.tolist(), geometric_prim_count=count, edge_margin_norm=float(min(*rect[:2], *1 - rect[2:]))))
    except BaseException:
        stage.RemovePrim(root_path)
        raise
    return records

def apply_reference_clutter(env_or_stage, layout):
    """Compose saved visual-only clutter and check ACTUAL composed USD bounds."""
    e = validate_layout(layout)
    stage = getattr(getattr(env_or_stage, 'scene_manager', None), 'stage', env_or_stage)
    items = _compose(stage, PRIM_ROOT, e['objects'], e['tabletop_z_m'])
    return dict(applied=True, object_count=len(items), objects=items, metric_calibrated=False)

def apply_reference_table(env_or_stage, layout, output_dir, table_path=None):
    from core.common.table_appearance import sample_table_appearance, apply_table_appearance
    e = validate_layout(layout)
    manager = getattr(env_or_stage, 'scene_manager', None)
    stage = getattr(manager, 'stage', env_or_stage)
    if table_path is None:
        if manager is None:
            raise ValueError('Pass table_path when applying to a USD stage')
        tables = manager._tables
        if len(tables) != 1:
            raise ValueError('Expected one native table; pass table_path explicitly')
        table_path = str(tables[0].prim_path)
    appearance = sample_table_appearance(0, dict(enabled=True, styles=[e['table_style']]))
    return apply_table_appearance(stage, table_path, appearance, output_dir)

def audit_native_task_objects(env, layout):
    from core.common.hard_scene_usd import world_bounds
    from core.common.task_hard import head_rectangle, require_in_frame
    e = validate_layout(layout)
    expected = {a['name']: np.asarray(a['world_bounds_m']) for a in e['task_objects']}
    records = []
    for kind in ['rigid', 'geometry']:
        for obj in env.scene_manager.get_objects(env_ids=[0], object_type=kind).values():
            label = obj.instance_config.get('label')
            if label not in ('bottle0', 'bottle1', 'dustbin'):
                continue
            (low, high) = world_bounds(env.scene_manager.stage, str(obj.prim_path))
            rect = head_rectangle(low, high)
            require_in_frame(rect, label)
            if np.any(low < expected[label][0] - 0.002) or np.any(high > expected[label][1] + 0.002):
                raise ValueError(f'Native task geometry moved/scaled beyond saved bounds: {label}')
            records.append(dict(name=label, world_bounds_m=[low.tolist(), high.tolist()], projected_bbox_xyxy_norm=rect.tolist()))
    if sorted((x['name'] for x in records)) != ['bottle0', 'bottle1', 'dustbin']:
        raise ValueError('Missing native task object')
    return records

def _check_actual_camera(env):
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    expected = DEFAULT_SCENE_PROFILE.camera
    names = list(env.camera_manager.camera_names[0])
    sensor = env.camera_manager.cameras[0][names.index(expected.camera_name)]
    (pos, quat) = sensor.get_world_pose(camera_axes='usd')
    if not np.allclose(pos, expected.position, atol=1e-05) or abs(np.dot(quat, expected.quaternion_wxyz)) < 1 - 1e-06:
        raise ValueError('Actual scene main camera differs from the reference layout')

def create_reference_scene(repo, task_name, gpu, seed, app, layout, *, appearance_output_dir, **kwargs):
    """Native scene + source-derived Hard clutter + recorded source cloth style."""
    from core.common.official_scene import create_official_scene
    from .expert.scene import local_asset_loading
    if task_name != 'put_bottles_into_dustbin':
        raise ValueError('ICL060 task required')
    e = validate_layout(layout)
    assets = {o['name']: o['usd_path'] for o in e['task_objects']}
    from .hard_initial_clearance import hard_initial_contact_margin
    with hard_initial_contact_margin(), local_asset_loading(assets):
        (env, cfg, visuals) = create_official_scene(repo, task_name, gpu, seed, app, native_layout(layout), **kwargs)
    try:
        _check_actual_camera(env)
        visuals['reference_clutter'] = apply_reference_clutter(env, layout)
        visuals['reference_table'] = apply_reference_table(env, layout, appearance_output_dir)
        visuals['reference_task_audit'] = audit_native_task_objects(env, layout)
        from .hard_initial_clearance import audit_environment
        visuals['initial_clearance'] = audit_environment(env)
    except BaseException:
        env.close()
        raise
    return (env, cfg, visuals)

def reset_reference_scene(env, layout, seed, *, appearance_output_dir, **kwargs):
    from core.common.official_scene import reset_official_scene
    from .expert.scene import local_asset_loading
    e = validate_layout(layout)
    clear_reference_clutter(env)
    from .hard_initial_clearance import hard_initial_contact_margin
    with hard_initial_contact_margin(), local_asset_loading({o['name']: o['usd_path'] for o in e['task_objects']}):
        visuals = reset_official_scene(env, native_layout(layout), seed, **kwargs)
    _check_actual_camera(env)
    visuals['reference_clutter'] = apply_reference_clutter(env, layout)
    visuals['reference_table'] = apply_reference_table(env, layout, appearance_output_dir)
    visuals['reference_task_audit'] = audit_native_task_objects(env, layout)
    from .hard_initial_clearance import audit_environment
    visuals['initial_clearance'] = audit_environment(env)
    return visuals
