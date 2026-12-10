"""ICL062 shared Hard collection: measured train50, generated eval25, solid table."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy, hashlib, json, math
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from core.common.hard_scene import HardSceneConfig, sample_hard_scene, apply_hard_scene, _hard_visual_metadata
from core.common.hard_lighting import build_hard_lighting_schedule, ICL053_LIGHTING_POLICY
from core.common.table_appearance import HARD_TABLE_STYLES, sample_table_appearance
from core.common.clutter_selection import TASK_POOLS, CURATED_CATALOG, clutter_config_for_episode, episode_split
from core.common.distractor_assets import load_distractor_catalog, file_sha256
ROOT = Path(__file__).resolve().parents[2]
POLICY = 'icl062_shared_materials_clutter_train50_eval25_v2'
CATALOG = ROOT / 'assets/hard/collection_catalog.json'
EVAL_POOL = ROOT / 'assets/hard/collection_eval_pool.json'
STYLE_MAP = {'red_white_check': 'red_white_diamond', 'gray_white_check': 'sage_white_woven', 'yellow_white_check': 'yellow_white_woven', 'orange_yellow': 'beige', 'purple': 'purple', 'blue': 'blue'}

def add_arguments(parser, *, batch=False):
    parser.add_argument('--hard', action='store_true', help='Shared Hard: seeded train50 / eval25; solid-color native table')
    parser.add_argument('--hard-batch-seed', type=int, default=0, help='Frozen 75-slot lighting/scene schedule seed')
    if batch:
        parser.add_argument('--hard-start', type=int, default=0, help='First accepted-data slot 0..74')
        parser.add_argument('--resume', action='store_true', help='Resume an existing Hard batch with its frozen plan')
    else:
        parser.add_argument('--hard-episode-index', type=int, help='Required stable Hard accepted-data slot 0..74')

def ensure_collection_assets():
    """Adapt the prepared aniso-scaled props to the shared uniform-scale USD contract."""
    source = _public_loads((ROOT / 'assets/hard/catalog.json').read_text())
    sizes = _public_loads((ROOT / 'assets/hard/measured_asset_sizes.json').read_text())['dimensions_m']
    entries = []
    directory = ROOT / 'assets/hard/collection_models'
    directory.mkdir(exist_ok=True)
    for entry in source['assets']:
        name = entry['id']
        if name.startswith('bowl_'):
            continue
        scale = np.asarray(sizes[name]) / entry['size_m']
        path = directory / (name + '.usda')
        text = '#usda 1.0\n(defaultPrim = "Asset"\n metersPerUnit = 1\n upAxis = "Z")\ndef Xform "Asset" {\n def Xform "Visual" (prepend references = @../models/' + name + '/model.usdc@) {\n  double3 xformOp:scale = (' + ', '.join(map(str, scale)) + ')\n  uniform token[] xformOpOrder = ["xformOp:scale"]\n }\n}\n'
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        deps = {str(Path(k).relative_to('assets/hard')): v for (k, v) in entry['dependencies'].items()}
        deps[str(path.relative_to(ROOT / 'assets/hard'))] = file_sha256(path)
        entries.append(dict(id=name, label_zh=entry['label_zh'], kind='usd', path=str(path.relative_to(ROOT / 'assets/hard')), size_m=sizes[name], pivot='bottom_center', up_axis='Z', meters_per_unit=1, sha256=file_sha256(path), dependencies=deps, tags=['icl062', 'hard', 'train']))
    data = dict(schema_version=1, policy=POLICY, assets=entries, source_catalog_sha256=file_sha256(ROOT / 'assets/hard/catalog.json'))
    text = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
    if not CATALOG.exists() or CATALOG.read_text() != text:
        CATALOG.write_text(text)
    if not EVAL_POOL.exists():
        EVAL_POOL.write_bytes((TASK_POOLS / 'ICL062_stack_bowls.json').read_bytes())
    return CATALOG

@lru_cache(maxsize=1)
def train_catalog():
    return load_distractor_catalog(CATALOG)

def config_for_slot(index):
    config = clutter_config_for_episode(EVAL_POOL, index, catalog_path=_public_path('${ROBODOJO_CLUTTER_CATALOG}'), clearance_m=0.04, distractor_scale=(0.8, 1.2), max_placement_attempts=3000)
    import os
    default = Path(_public_path('${ROBODOJO_CLUTTER_CATALOG}'))
    catalog = Path(os.environ.get('ICL062_VISUAL_CATALOG', str(default))).resolve(strict=True)
    return replace(config, catalog_path=str(catalog))

def slot_seed(index, batch_seed):
    episode_split(index)
    if type(batch_seed) is not int or batch_seed < 0:
        raise ValueError('hard_batch_seed must be nonnegative')
    return int(hashlib.sha256(f'{POLICY}:{batch_seed}:{index}'.encode()).hexdigest()[:8], 16)

def prepare_episode(repo, seed, output, *, index, batch_seed, layout_adjustments=None):
    """Never reads human data in evaluation slots, including as an initialization template."""
    from .scene import prepare_episode as clean_prepare
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    split = episode_split(index)
    scene_seed = slot_seed(index, batch_seed)
    (layout, metadata) = clean_prepare(repo, seed, output, synthetic_layout=True)
    metadata.update(layout_policy='seeded_bowls', source_human_layout=False)
    from tasks.ICL062_stack_bowls.collection_tools.head_view_registration import separate_initial_bowls, fit_complete_bowl
    metadata['initial_bowl_spacing'] = separate_initial_bowls(layout['Rigid']['bowl'])
    from .layout_adjustments import apply_adjustments
    (layout, metadata) = apply_adjustments(layout, metadata, index, layout_adjustments, output)
    for row in metadata.get('runtime_head_registration', {}).get('objects', []):
        bowl = next((b for b in layout['Rigid']['bowl'] if b['label'] == row['label']))
        row['position_m'] = bowl['default_pos']
        if 'layout_micro_adjustment' in metadata:
            row['projected_sim_uv'] = project_visible_center(np.asarray(bowl['default_pos'][:2])).tolist()
        (_, row['complete_geometry_framing']) = fit_complete_bowl(bowl['default_pos'], np.array([0.075, 0.075, 0.03]) * bowl['scale'])
    metadata.update(dataset_split='hard', hard_partition=split, hard_episode_index=index, hard_batch_seed=batch_seed, hard_scene_seed=scene_seed, hard_policy=POLICY, source_human_layout=False, table_policy='shared_six_materials', distractor_policy='shared_frozen_train_eval15_sample9to11')
    metadata['asset_sha256'] = {k: file_sha256(v) for (k, v) in metadata['assets'].items()}
    for (name, data) in [('layout.json', layout), ('scene_metadata.json', metadata)]:
        (output / name).write_text(json.dumps(data, indent=2) + '\n')
    return (layout, metadata)

def sample_scene(seed, *, layout, episode_index, batch_seed=0, **kwargs):
    """Shared materials, lighting and frozen train/eval clutter; fixed bowl layouts."""
    index = episode_index
    scene_seed = slot_seed(index, batch_seed)
    for attempt in range(64):
        try:
            plan = sample_hard_scene((scene_seed + attempt) % 2 ** 32, episode_index=index, batch_seed=batch_seed, **kwargs)
            break
        except ValueError as exc:
            if not any((s in str(exc) for s in ('No nonoverlapping location', 'too large for placement'))):
                raise
    else:
        raise ValueError('Could not place the shared frozen clutter policy after 64 deterministic attempts')
    plan.update(task_policy=POLICY, partition=episode_split(index), collection_slot=index, source_physics_seed=seed, base_scene_seed=scene_seed, placement_attempt=attempt, selection_policy='shared_frozen15_sample9to11', source_human_layout=False)
    plan['plan_sha256'] = hashlib.sha256(json.dumps({k: v for (k, v) in plan.items() if k != 'plan_sha256'}, sort_keys=True).encode()).hexdigest()
    return plan

def placement(env, layout):
    from core.common.hard_scene_usd import world_bounds
    (low, high) = world_bounds(env.scene_manager.stage, env.scene_manager._tables[0].prim_path)
    regions = [[-0.4, -0.36, 0.4, 0.16], [-0.4, -0.58, -0.19, -0.35], [0.19, -0.58, 0.4, -0.35]]
    for obj in env.scene_manager.get_objects(env_ids=[0], object_type='geometry').values():
        if obj.instance_config.get('label') == 'camera_stand':
            (a, b) = world_bounds(env.scene_manager.stage, obj.prim_path)
            regions.append([*a[:2], *b[:2]])
    return dict(table_bounds_xy=[*low[:2], *high[:2]], tabletop_z=float(high[2]), protected_regions=regions)

def apply_scene(env, layout, args, visuals):
    plan = apply_hard_scene(env, args.output_dir, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, config=config_for_slot(args.hard_episode_index), scene_sampler=lambda seed, **kw: sample_scene(seed, layout=layout, **kw), **placement(env, layout))
    if plan['table']['style'] not in HARD_TABLE_STYLES:
        raise RuntimeError('Shared tabletop style missing')
    from pxr import Usd, UsdGeom, UsdLux, Gf
    from core.common.hard_scene_usd import world_bounds
    from tasks.ICL062_stack_bowls.collection_tools.head_view_registration import camera_model
    import itertools
    stage = env.scene_manager.stage
    (camera, fx, fy, cosine, sine) = camera_model()

    def project(points):
        delta = points - camera
        cy = cosine * delta[:, 1] + sine * delta[:, 2]
        cz = -sine * delta[:, 1] + cosine * delta[:, 2]
        return np.column_stack([320 + fx * delta[:, 0] / -cz, 240 - fy * cy / -cz])
    moves = []
    occupied = []
    for obj in env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values():
        (low, high) = world_bounds(stage, obj.prim_path)
        occupied.append((np.array(low), np.array(high)))
    items = sorted(plan['distractors'], key=lambda item: -float(np.prod(np.array(world_bounds(stage, item['prim_path']))[1, :2] - np.array(world_bounds(stage, item['prim_path']))[0, :2])))
    for item in items:
        path = item['prim_path']
        root = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        translate = next((op for op in root.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate))
        original = np.array(translate.Get(), float)
        (original_low, original_high) = world_bounds(stage, path)
        for iteration in range(60):
            displacement = np.array(translate.Get(), float) - original
            (low, high) = (original_low + displacement, original_high + displacement)
            corners = np.array(list(itertools.product(*zip(low, high))))
            uv = project(corners)
            lower = uv.min(0)
            upper = uv.max(0)
            correction = np.maximum([8.0, 8.0] - lower, 0) - np.maximum(upper - [632.0, 472.0], 0)
            if np.max(np.abs(correction)) < 0.1:
                break
            center = (low + high) / 2
            epsilon = 0.001
            base = project(center[None, :])[0]
            jac = np.column_stack([(project((center + np.eye(3)[axis] * epsilon)[None, :])[0] - base) / epsilon for axis in (0, 1)])
            shift = np.linalg.solve(jac, correction)
            value = np.array(translate.Get(), float)
            value[:2] += shift * 0.9
            layer = translate.GetAttr().GetPropertyStack()[0].layer
            with Usd.EditContext(stage, layer):
                translate.Set(Gf.Vec3d(*value))
        else:
            raise RuntimeError('Cannot fit complete clutter geometry in head view: ' + item['asset']['id'] + str([lower.tolist(), upper.tolist()]))
        actual = np.array(translate.Get(), float)
        offset = actual - original
        (low, high) = (original_low + offset, original_high + offset)

        def admissible(delta):
            (a, b) = (low + delta, high + delta)
            if any((np.all(b[:2] + 0.015 > c[:2]) and np.all(d[:2] + 0.015 > a[:2]) for (c, d) in occupied)):
                return False
            uv = project(np.array(list(itertools.product(*zip(a, b)))))
            return bool(np.all(uv.min(0) >= [7.8, 7.8]) and np.all(uv.max(0) <= [632.2, 472.2]))
        if not admissible(np.zeros(3)):
            candidates = [np.array([x, y, 0.0]) for x in np.arange(-0.8, 0.801, 0.025) for y in np.arange(-0.8, 0.801, 0.025)]
            candidates.sort(key=lambda v: float(v @ v))
            for delta in candidates:
                if admissible(delta):
                    actual += delta
                    layer = translate.GetAttr().GetPropertyStack()[0].layer
                    with Usd.EditContext(stage, layer):
                        translate.Set(Gf.Vec3d(*actual))
                    low += delta
                    high += delta
                    break
            else:
                raise RuntimeError('No nonoverlapping framed location for ' + item['asset']['id'])
        occupied.append((low.copy(), high.copy()))
        uv = project(np.array(list(itertools.product(*zip(low, high)))))
        (lower, upper) = (uv.min(0), uv.max(0))
        item['actual_bounds_world_m'] = [low.tolist(), high.tolist()]
        moves.append(dict(asset_id=item['asset']['id'], original_position_m=original.tolist(), position_m=actual.tolist(), projected_bounds_px=[lower.tolist(), upper.tolist()]))
        item['position_xyz_m'] = actual.tolist()
    material_repairs = []
    from pxr import UsdShade, Sdf
    palette = {}
    for item in plan['distractors']:
        asset_id = item['asset']['id']
        if asset_id not in palette:
            continue
        path = item['prim_path']
        material = UsdShade.Material.Define(stage, path + '/ColorRepair')
        shader = UsdShade.Shader.Define(stage, path + '/ColorRepair/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*palette[asset_id]))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.38)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        material_repairs.append(dict(asset_id=asset_id, linear_rgb=palette[asset_id], method='explicit_instance_preview_surface', texture_reconstruction=False))
    correction = dict(policy='icl062_head_visual_alignment_v2_clearance', clutter_complete_view=moves, minimum_xy_gap_m=0.015, lighting_scale=1.0, lights=plan['lighting'], material_repairs=material_repairs, limitation='clutter relocation requires renewed motion-clearance validation before collection')
    plan['head_visual_correction'] = correction
    (args.output_dir / 'head_visual_correction.json').write_text(json.dumps(correction, indent=2) + '\n')
    (args.output_dir / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
    return _hard_visual_metadata(visuals, plan)

def audit_native_contract(env, layout, plan):
    """Check the composed runtime stage, rather than trusting layout annotations."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from core.common.hard_scene_usd import world_bounds
    stage = env.scene_manager.stage
    geometry = env.scene_manager.get_objects(env_ids=[0], object_type='geometry')
    stands = [o for o in geometry.values() if o.instance_config.get('label') == 'camera_stand']
    if len(stands) != 1:
        raise RuntimeError('Exactly one native camera_stand must survive saved-layout reset')
    stand = stage.GetPrimAtPath(stands[0].prim_path)
    (low, high) = world_bounds(stage, str(stand.GetPath()))
    if not stand.IsActive() or UsdGeom.Imageable(stand).ComputeVisibility() == 'invisible':
        raise RuntimeError('Native camera stand is inactive or hidden')
    if not layout.get('Geometry', {}).get('camera_stand'):
        raise RuntimeError('Camera stand is absent from the actual reset layout')
    expected = layout['Geometry']['camera_stand'][0]
    matrix = np.asarray(UsdGeom.Xformable(stand).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_quat(np.roll(expected['default_ori'], -1)).as_matrix()
    if not np.allclose(matrix[:3, 3], expected['default_pos'], atol=0.0001) or not np.allclose(matrix[:3, :3], rotation @ np.diag(expected.get('scale', [1.0, 1.0, 1.0])), atol=0.001):
        raise RuntimeError('Camera stand pose/scale differs from the saved native fixture')
    checked = []
    ids = [item['asset']['id'] for item in plan['distractors']]
    pool = _public_loads(EVAL_POOL.read_text())['pools'][plan['partition']]
    if not 9 <= len(ids) <= 11 or len(set(ids)) != len(ids) or (not set(ids).issubset(pool)):
        raise RuntimeError('Distractors violate frozen shared train/eval pool contract')
    for item in plan['distractors']:
        prim = stage.GetPrimAtPath(item['prim_path'])
        if not prim or not prim.IsActive():
            raise RuntimeError('Applied distractor is absent')
        for node in Usd.PrimRange(prim):
            if node.HasAPI(UsdPhysics.CollisionAPI) or node.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError('Shared Hard distractor unexpectedly has physical collision/rigid body')
        checked.append(dict(path=item['prim_path'], asset_id=item['asset']['id']))
    if plan.get('status') != 'applied' or plan.get('distractor_physics') != 'visual_only_no_collisions':
        raise RuntimeError('Shared Hard application contract missing')
    rigid = env.scene_manager.get_objects(env_ids=[0], object_type='rigid')
    labels = {o.instance_config.get('label') for o in rigid.values()}
    if labels != {'bowl0', 'bowl1', 'bowl2'}:
        raise RuntimeError('Hard scene must retain exactly the three physical bowls')
    return dict(passed=True, camera_stand=dict(path=str(stand.GetPath()), bounds_m=[low.tolist(), high.tolist()], visible=True, world_transform=matrix.tolist(), saved_native_pose_verified=True), physical_bowls=sorted(labels), distractors_visual_only=True, distractors=checked, native_scene_interface='shared_runtime.official_scene.create_official_scene', hard_scene_interface='shared_runtime.hard_scene.apply_hard_scene', capture_validation='shared five-camera_dataset validation is required separately before acceptance')

def batch_plan(batch_seed, *, layout_adjustments=None):
    plan = build_hard_lighting_schedule(batch_seed)
    plan.update(task_policy=POLICY, initial_bowl_clearance_policy='initial_bowl_disc_gap5mm_v1', task_lighting_policy=dict(version=ICL053_LIGHTING_POLICY), train_slots=[0, 49], eval_slots=[50, 74], table_policy='shared_six_materials', train_catalog_sha256=file_sha256(CATALOG), eval_pool_sha256=file_sha256(EVAL_POOL), eval_catalog_sha256=file_sha256(config_for_slot(50).catalog_path), layout_policy='seeded_bowls', eval_distractor_ids=_public_loads(EVAL_POOL.read_text())['pools']['eval'], train_distractor_policy='shared_frozen15_sample9to11', clutter_pool_sha256=file_sha256(EVAL_POOL), capture_contract='shared_five_camera_three_trajectory_depth_parquet_v1')
    if layout_adjustments is not None:
        plan['layout_adjustments_sha256'] = file_sha256(Path(layout_adjustments).resolve(strict=True))
    plan['batch_plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan

def ensure_batch_plan(directory, batch_seed, *, layout_adjustments=None):
    expected = batch_plan(batch_seed, layout_adjustments=layout_adjustments)
    path = Path(directory) / 'hard_batch_plan.json'
    if path.exists():
        if _public_loads(path.read_text()) != expected:
            raise ValueError('Hard batch plan changed; preserve batch seed, layouts and asset catalogs')
    else:
        from core.common.collection_guard import atomic_json
        atomic_json(path, expected)
    return expected

def acceptance(result, index, batch_seed):
    from .policy import duration_check
    plan = result.get('hard_scene', {})
    return bool(duration_check(result)['passed'] and result.get('expert_data_eligible') and result.get('worker_passed') and (not result.get('expert_collection_skipped')) and (plan.get('task_policy') == POLICY) and (plan.get('partition') == episode_split(index)) and (plan.get('status') == 'applied') and (plan.get('collection_slot') == index) and (plan.get('lighting_generalization', {}).get('batch_seed') == batch_seed) and (plan.get('table', {}).get('style') in HARD_TABLE_STYLES) and (result.get('shared_runtime_contract_validation', {}).get('passed') is True) and result.get('dataset_validation', {}).get('passed') and result.get('trajectory_quality', {}).get('passed'))
