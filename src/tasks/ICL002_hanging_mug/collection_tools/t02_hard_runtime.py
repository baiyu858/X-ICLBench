"""Fixed Hard-layout preparation, scaled physical grasp checks, and scene augmentation."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from load_hard_reference_layout import load_layout, native_task_layout, target_mug_category
from t02_official_scene import ROOT, metadata_from_layout

@contextmanager
def hard_cup_asset_override(layout, manager_class=None):
    """Keep Hard's authored cup collision layer through native saved loading."""
    if manager_class is None:
        from env.scene_manager.layout_manager import LayoutManager
        manager_class = LayoutManager
    cups = layout.get('Rigid', {}).get('mug', [])
    overrides = {(str(c.get('label')), int(c['category_idx'])): str(Path(c['usd_path']).resolve()) for c in cups if c.get('usd_path') and Path(c['usd_path']).name == 'mug_thin_collision.usda'}
    original = manager_class.load_saved_layout

    def load_saved_layout(manager, env_idx):
        loaded = original(manager, env_idx)
        if loaded is not None:
            for cup in loaded.get('Rigid', {}).get('mug', []):
                asset = overrides.get((str(cup.get('label')), int(cup['category_idx'])))
                if asset:
                    if not Path(asset).is_file():
                        raise FileNotFoundError(asset)
                    cup['usd_path'] = asset
        return loaded
    manager_class.load_saved_layout = load_saved_layout
    try:
        yield
    finally:
        manager_class.load_saved_layout = original

def faithful_cup_collision(source, output):
    """Refine collision cooking without changing meshes, mass or friction."""
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf
    source = Path(source).resolve()
    original = Usd.Stage.Open(str(source))
    default = original.GetDefaultPrim()
    target = Path(output) / 'mug_thin_collision.usda'
    stage = Usd.Stage.CreateNew(str(target))
    root = stage.DefinePrim('/root', 'Xform')
    root.GetReferences().AddReference(str(source))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    changes = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        attr = prim.GetAttribute('physics:approximation')
        if not attr or attr.Get() != 'convexDecomposition':
            continue
        old = {name: prim.GetAttribute(name).Get() for name in ('physxConvexDecompositionCollision:minThickness', 'physxConvexDecompositionCollision:hullVertexLimit', 'physxConvexDecompositionCollision:maxConvexHulls', 'physxConvexDecompositionCollision:voxelResolution')}
        for (name, value, kind) in (('physxConvexDecompositionCollision:minThickness', 0.0005, Sdf.ValueTypeNames.Float), ('physxConvexDecompositionCollision:hullVertexLimit', 64, Sdf.ValueTypeNames.Int), ('physxConvexDecompositionCollision:maxConvexHulls', 512, Sdf.ValueTypeNames.Int), ('physxConvexDecompositionCollision:voxelResolution', 8000000, Sdf.ValueTypeNames.Int)):
            prim.CreateAttribute(name, kind).Set(value)
        changes.append(dict(prim=str(prim.GetPath()), previous=old))
    if not changes:
        raise ValueError('Expected authored convex-decomposition cup collider')
    stage.GetRootLayer().Save()
    return (target, dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), wrapper=str(target), min_thickness_local_m=0.0005, hull_vertex_limit=64, max_convex_hulls=512, voxel_resolution=8000000, changes=changes, rendered_mesh_modified=False, mass_and_friction_modified=False, physical_validation='required'))

def scaled_geometry_and_profiles(data, repo, cache_dir):
    """Recheck actual scaled cup walls against unscaled native X5 finger meshes."""
    from build_geometry_catalog import collision_mesh, rim_grasps
    from build_wall_pinch_profiles import section_solid, checked_profile
    from core.common.asset_paths import asset_root
    import trimesh
    geometry = _public_loads((ROOT / 'assets/t02_usd_bundle/geometry_catalog.json').read_text())
    mug = next((o for o in data['objects'] if o['role'] == 'target'))
    rack = next((o for o in data['objects'] if o['role'] == 'fixture'))
    index = target_mug_category(mug)
    scale = np.array(mug['scale_xyz'], float)
    rack_scale = np.array(rack['scale_xyz'], float)
    if not np.isclose(scale[0], scale[1]):
        raise ValueError('Hard cup needs axially uniform XY scaling')
    if not np.allclose(rack_scale, rack_scale[0]):
        raise ValueError('Hard rack hook frames require uniform scaling')
    signature = dict(category=index, mug_scale=scale.tolist(), rack_scale=rack_scale.tolist(), profile_version='scaled_mesh_open_descent_v1', sampling_revision=2)
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (key + '.json')
    if path.is_file():
        return _public_loads(path.read_text())
    cup = collision_mesh(ROOT / f'assets/t02_usd_bundle/assets/mug/{index:05d}/object.usdz')
    cup.apply_scale(scale)
    geom = geometry['mugs'][str(index)]
    for field in ('bounds_min_m', 'bounds_max_m', 'hole_center_local_m'):
        geom[field] = (np.array(geom[field]) * scale).tolist()
    geom['body_center_xy_m'] = (np.array(geom['body_center_xy_m']) * scale[:2]).tolist()
    geom['body_radius_m'] *= float(scale[0])
    geom['rim_z_m'] *= float(scale[2])
    geom['hole_polygon_xz_m'] = (np.array(geom['hole_polygon_xz_m']) * scale[[0, 2]]).tolist()
    geom['hole_section_bounds_xz_m'] = (np.array(geom['hole_section_bounds_xz_m']) * scale[[0, 2, 0, 2]]).tolist()
    geom['hole_center_clearance_m'] *= float(min(scale[[0, 2]]))
    for frame in geom['handle_frames']:
        frame[:3] = (np.array(frame[:3]) * scale).tolist()
    geom['rim_grasps'] = rim_grasps(cup, geom['body_center_xy_m'], geom['rim_z_m'], geom['body_radius_m'])
    for field in ('bounds_min_m', 'bounds_max_m'):
        geometry['rack'][field] = (np.array(geometry['rack'][field]) * rack_scale).tolist()
    for hook in geometry['rack']['hooks']:
        hook['frame'][:3] = (np.array(hook['frame'][:3]) * rack_scale).tolist()
        hook['peg_radius_m'] *= float(rack_scale[0])
        hook['tip_projection_m'] *= float(rack_scale[0])
    fingers = []
    for (link, origin, axis) in [('link7', [0.08657, 0.024896, -0.0002436], [0, 1, 0]), ('link8', [0.08657, -0.0249, -0.00024366], [0, -1, 0])]:
        fingers.append((trimesh.load(asset_root(repo) / f'Robots/x5/meshes/{link}.STL', process=True), np.array(origin), np.array(axis)))
    sections = [(z, section_solid(cup, z)) for z in np.arange(geom['rim_z_m'] - 0.038, geom['rim_z_m'] - 5e-05, 0.00075)]
    sections = [(z, p) for (z, p) in sections if not p.is_empty]
    accepted = []
    rejected = []
    for source in geom['rim_grasps']:
        if not any((abs(source['depth_below_rim_m'] - d) < 1e-06 for d in (0.02, 0.015, 0.01))):
            continue
        for sign in (1, -1):
            try:
                profile = checked_profile(cup, geom, source, sign, fingers, sections)
                profile.update(scaled_mesh_verified=True, model_scale=scale.tolist(), scaled_profile_version='scaled_mesh_open_descent_v1', sampling_revision=2)
                accepted.append(profile)
            except ValueError as exc:
                rejected.append(dict(depth_m=source['depth_below_rim_m'], finger_sign=sign, reason=str(exc)))
    report = dict(signature=signature, geometry=geometry, wall_profiles=dict(mugs={str(index): dict(profiles=accepted, rejected=rejected)}), profile_count=len(accepted))
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n')
    temp.replace(path)
    print('[T02 HARD SCALED PROFILES]', data['session'], 'accepted', len(accepted), 'rejected', len(rejected), flush=True)
    return report

def prepare_hard_episode(output, seed, repo, source):
    from t02_official_scene import prepare_official_episode
    (data, _) = load_layout(source)
    from audit_penetration import audit_layout
    initial_mesh_audit = audit_layout(Path(source).resolve())
    if initial_mesh_audit['status'] != 'no_initial_mesh_intersections_found':
        pairs = [finding['pair'] for finding in initial_mesh_audit['findings']]
        raise ValueError(f"Hard initial mesh audit rejected {data['session']}: intersections={pairs}; errors={initial_mesh_audit['errors']}. Use an independently repaired and revalidated layout.")
    from core.common.asset_paths import asset_root
    template = asset_root(repo) / 'Eval_Layout/RoboDojo/arx_x5/0/hang_mugs_0.json'
    native = native_task_layout(source, template)
    scaled = scaled_geometry_and_profiles(data, repo, Path(source).parents[1] / 'scaled_grasp_cache')
    hooks = scaled['geometry']['rack']['hooks']
    rack = native['Geometry']['cup_holder'][0]
    rot = Rotation.from_quat(np.roll(rack['default_ori'], -1)).as_matrix()
    points = np.array([h['frame'][:3] for h in hooks]) @ rot.T + rack['default_pos']
    selection = dict(source_mug_label='mug0', target_hook_index=int(np.argmax(points[:, 2])), task_scope='one saved Hard-layout mug on any highest-tier hook; fixed train/eval partition')
    metadata = metadata_from_layout(native, selection, source)
    import yaml
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    preset = yaml.safe_load((Path(repo) / 'env_cfg/arx_x5.yml').read_text())
    config = yaml.safe_load((Path(repo) / 'env_cfg/robot' / (preset['config']['robot'] + '.yml')).read_text())
    metadata.update(robot_configs=config['robots'], scene_interface=DEFAULT_SCENE_PROFILE.metadata(seed), initial_mesh_audit=initial_mesh_audit, geometry_override=scaled['geometry'], wall_profiles_override=scaled['wall_profiles'], hard_layout_file=str(Path(source).resolve()), hard_layout_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(), hard_session=data['session'], dataset_split=data['dataset_split'], layout_policy=data['layout_policy'], lighting_generalization=data['lighting_generalization'], profile_count=scaled['profile_count'])
    if data.get('reference_image_mapping'):
        metadata.update(layout_adaptation=True, reference_image_mapping=data['reference_image_mapping'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cup = native['Rigid']['mug'][0]
    source_asset = ROOT / f"assets/t02_usd_bundle/assets/mug/{cup['category_idx']:05d}/object.usdz"
    (wrapper, cooking) = faithful_cup_collision(source_asset, output)
    cup['usd_path'] = str(wrapper)
    metadata['collision_cooking_repair'] = cooking
    (output / 'source_layout.json').write_text(json.dumps(native, indent=2) + '\n')
    (output / 'hard_layout.json').write_text(json.dumps(data, indent=2) + '\n')
    (output / 'scaled_geometry.json').write_text(json.dumps(scaled, indent=2) + '\n')
    (output / 'scene_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return (native, metadata)

def apply_hard_context(episode):
    from load_hard_reference_layout import apply_layout
    from core.common.table_appearance import sample_table_appearance, apply_table_appearance
    from core.common.hard_lighting import apply_colored_fill_light
    from core.common.native_curobo import geometry_collision_paths
    (data, _) = load_layout(episode.args.hard_layout_file)
    table = episode.native_env.scene_manager._tables[0]
    appearance = sample_table_appearance(0, {'styles': [data['table']['style']]})
    table_meta = apply_table_appearance(episode.stage, table.prim_path, appearance, episode.args.output_dir, texture_path=data['table']['texture_path'])
    applied = apply_layout(episode.stage, episode.args.hard_layout_file, parent='/World/T02HardContext', roles=('distractor',), include_cloth=False, include_lighting=False)
    apply_colored_fill_light(episode.stage, data['lighting_generalization'])
    episode.hard_clutter_paths = {name: path for (name, path) in applied['prim_paths'].items()}
    episode.result.update(dataset_split=data['dataset_split'], hard_session=data['session'], hard_layout_file=episode.metadata['hard_layout_file'], hard_layout_sha256=episode.metadata['hard_layout_sha256'], hard_context=dict(clutter_count=len(episode.hard_clutter_paths), clutter_prim_paths=episode.hard_clutter_paths, table=table_meta, lighting=data['lighting_generalization'], layout_policy=data['layout_policy'], separate_cloth_geometry=False, clutter_collisions_enabled=True))
    if data.get('hard_quality_policy'):
        episode.result['hard_context'].update(clutter_collisions_enabled=False, clutter_physics_mode='static_visual', planner_obstacles_required=True, dynamic_contact_qualified=False)
    print('[T02 HARD CONTEXT]', data['session'], data['dataset_split'], 'clutter', len(episode.hard_clutter_paths), flush=True)
