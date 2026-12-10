"""Train50 saved props; eval25 shared random clutter; balanced split appearance."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from core.common.collection_guard import atomic_json
from core.common.hard_lighting import build_partitioned_hard_lighting_schedule
from core.common.hard_scene import HardSceneConfig, POLICY_VERSION
from core.common.official_scene import DEFAULT_SCENE_PROFILE
from core.common.table_appearance import HARD_TABLE_STYLES
from .scene import ROOT
TASK = 'ICL057_play_Xylophone'
PLACEMENT_POLICY = 'icl057_train_reference_eval_shared_clearance_v3'
EVAL_POOL = ROOT / 'assets/collection_clutter/pool.json'
COLLECTION_CATALOG = ROOT / 'assets/collection_clutter/catalog.json'

def lighting_schedule(batch_seed=0):
    return build_partitioned_hard_lighting_schedule({'train': 50, 'eval': 25}, batch_seed, palette=('red', 'green', 'blue'))

def hard_lighting_assignment(slot, batch_seed=0):
    if type(slot) is not int or not 0 <= slot < 75:
        raise ValueError('Hard slot must be in 0..74')
    return lighting_schedule(batch_seed)['assignments'][slot]

def table_schedule(batch_seed=0):
    result = []
    for (split, count) in [('train', 50), ('eval', 25)]:
        digest = hashlib.sha256(f'icl057_table_v2:{batch_seed}:{split}'.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:16], 'little'))
        styles = list(HARD_TABLE_STYLES)
        rng.shuffle(styles)
        values = [styles[i % 6] for i in range(count)]
        rng.shuffle(values)
        result.extend(values)
    return result

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def config(slot=0, batch_seed=0):
    style = (table_schedule(batch_seed)[slot],)
    from core.common.clutter_selection import clutter_config_for_episode
    return clutter_config_for_episode(EVAL_POOL, slot, catalog_path=COLLECTION_CATALOG, table_styles=style, max_placement_attempts=2000)

def add_arguments(parser):
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--hard-episode-index', type=int)
    parser.add_argument('--hard-batch-seed', type=int, default=0)
    parser.add_argument('--hard-smoke-seconds', type=float, default=0.0, help='Five-camera RGB-D startup check; never an expert success')

def validate_arguments(parser, args):
    try:
        if args.hard:
            hard_lighting_assignment(args.hard_episode_index, args.hard_batch_seed)
        elif args.hard_episode_index is not None or args.hard_batch_seed or args.hard_smoke_seconds:
            raise ValueError('Hard options require --hard')
        if not np.isfinite(args.hard_smoke_seconds) or not 0 <= args.hard_smoke_seconds <= 30:
            raise ValueError('--hard-smoke-seconds must be in 0..30')
        if args.seed < 0 or args.render_gpu < 0:
            raise ValueError('Seed and GPU must be nonnegative')
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))

def batch_plan(batch_seed=0):
    from core.common.hard_lighting import ICL053_LIGHTING_POLICY
    from core.common.camera_profile import THIRD_PERSON_CAMERAS
    schedule = lighting_schedule(batch_seed)
    from collection_pipeline.module_registry import module_path
    plan = dict(task=TASK, policy_version=POLICY_VERSION, placement_policy=PLACEMENT_POLICY, lighting_profile=ICL053_LIGHTING_POLICY, lighting_schedule=schedule, camera_profile=asdict(DEFAULT_SCENE_PROFILE.camera), third_person_cameras=THIRD_PERSON_CAMERAS, table_styles=HARD_TABLE_STYLES, config={split: asdict(config(slot, batch_seed)) for (split, slot) in [('train', 0), ('eval', 50)]}, table_schedule=table_schedule(batch_seed), eval_pool=_public_loads(EVAL_POOL.read_text()), eval_catalog_sha256=sha(config(50, batch_seed).catalog_path), clutter_policy='seeded task scene and sampled train/eval clutter', shared_sources={name: sha(module_path(name)) for name in ('hard_scene.py', 'hard_lighting.py', 'table_appearance.py', 'camera_profile.py', 'native_recording.py', 'five_camera_dataset.py', 'tiled_video_capture.py', 'clutter_selection.py', 'distractor_assets.py', 'hard_scene_usd.py', 'task_hard.py')}, task_sources={p.name: sha(p) for p in sorted((ROOT / 'collection_tools').glob('*.py'))})
    plan = _public_loads(json.dumps(plan))
    plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan

def ensure_batch_plan(directory, batch_seed):
    plan = batch_plan(batch_seed)
    path = Path(directory) / 'hard_batch_plan.json'
    if path.exists():
        if _public_loads(path.read_text()) != plan:
            raise ValueError('Frozen Hard sources/layouts/assets/seed changed; use a new batch')
    else:
        atomic_json(path, plan)
    return plan

def validate_camera_stand(episode, layout):
    from core.common.task_hard import rendered_bounds
    from core.common.native_x5 import numpy_value
    expected = layout.get('Geometry', {}).get('camera_stand')
    if not expected or len(expected) != 1:
        raise ValueError('Saved layout must retain one official camera stand')
    stands = [o for o in episode.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').values() if o.instance_config.get('label') == 'camera_stand']
    if len(stands) != 1:
        raise ValueError('Official camera stand is missing in the actual scene')
    stand = stands[0]
    (position, orientation) = stand.get_world_pose()
    q = np.asarray(expected[0]['default_ori'], float)
    q /= np.linalg.norm(q)
    actual_q = numpy_value(orientation).reshape(4)
    actual_q /= np.linalg.norm(actual_q)
    if not np.allclose(numpy_value(position).reshape(3), expected[0]['default_pos'], atol=0.002) or abs(np.dot(q, actual_q)) < 1 - 0.0001:
        raise ValueError('Actual camera stand differs from the saved official pose')
    if not np.allclose(numpy_value(stand.scale).reshape(3), expected[0]['scale'], atol=1e-05):
        raise ValueError('Actual camera stand scale differs from the saved official geometry')
    (a, b) = rendered_bounds(episode.stage, stand.prim_path)
    return dict(status='passed', prim_path=stand.prim_path, visible_geometry_bounds_world_m=[a.tolist(), b.tolist()])

def sample_scene(seed, *, task_bounds=(), **kwargs):
    from core.common.hard_scene import sample_hard_scene
    if kwargs['episode_index'] < 50:
        plan = sample_hard_scene(seed, **kwargs)
    else:
        from core.common.task_hard import sample_scene as perimeter_sample
        plan = perimeter_sample(seed, task_bounds=task_bounds, camera=DEFAULT_SCENE_PROFILE.camera, **kwargs)
    assignment = hard_lighting_assignment(kwargs['episode_index'], kwargs['batch_seed'])
    plan['lighting_generalization'] = assignment
    for light in plan['lighting']:
        light.update(color_name=assignment['color_name'], color_rgb=assignment['color_rgb'] or [1.0, 1.0, 1.0])
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan

def apply_scene(episode, layout, visuals):
    from core.common.hard_scene import apply_hard_scene, clear_hard_scene, _hard_visual_metadata
    from core.common.task_hard import scene_placement, RuntimeGuard
    from .hard_reference_runtime import validate_layout
    args = episode.args
    extension = validate_layout(layout)
    (placement, task_bounds, objects) = scene_placement(episode.native_env)
    episode.result['camera_stand_validation'] = validate_camera_stand(episode, layout)
    try:
        plan = apply_hard_scene(episode.native_env, args.output_dir, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, config=config(args.hard_episode_index, args.hard_batch_seed), scene_sampler=lambda seed, **kw: sample_scene(seed, task_bounds=task_bounds, **kw), **placement)
        texture = plan['table'].get('texture_file')
        if texture:
            overlay = args.output_dir / plan['overrides_file']
            data = overlay.read_text()
            absolute = str((args.output_dir / texture).resolve())
            if '@' + absolute + '@' not in data:
                raise ValueError('Cannot relativize saved table texture')
            overlay.write_text(data.replace('@' + absolute + '@', '@' + texture + '@'))
            plan['overrides_sha256'] = sha(overlay)
        if extension is not None:
            catalog = dict(schema_version=1, policy=PLACEMENT_POLICY, objects=extension['objects'], source_video=extension['source_video'])
            atomic_json(args.output_dir / 'distractor_catalog.json', catalog)
            reference_file = args.output_dir / 'reference_clutter_overrides.usda'
            from pxr import Sdf
            from .hard_reference_runtime import PRIM_ROOT
            layer = Sdf.Layer.CreateAnonymous('icl057_reference_clutter.usda')
            world = Sdf.CreatePrimInLayer(layer, '/World')
            world.specifier = Sdf.SpecifierDef
            world.typeName = 'Xform'
            Sdf.CopySpec(episode.stage.GetRootLayer(), PRIM_ROOT, layer, PRIM_ROOT)
            if not layer.Export(str(reference_file)):
                raise RuntimeError('Cannot export reference clutter overrides')
            plan.update(placement_policy=PLACEMENT_POLICY, reference_clutter=episode.result['reference_clutter'], reference_source_layout_sha256=sha(args.output_dir / 'source_layout.json'), reference_original_layout_sha256=episode.result['scene_metadata']['source_sha256'], reference_overrides_file=reference_file.name, reference_overrides_sha256=sha(reference_file), reference_catalog_file='distractor_catalog.json', reference_catalog_sha256=sha(args.output_dir / 'distractor_catalog.json'))
            guard_plan = dict(plan, distractors=[dict(asset={'id': o['name']}, actual_bounds_world_m=o['world_bounds_m']) for o in episode.result['reference_clutter']['objects']])
        else:
            from core.common.task_hard import rendered_bounds
            for item in plan['distractors']:
                item['actual_bounds_world_m'] = [v.tolist() for v in rendered_bounds(episode.stage, item['prim_path'])]
            plan.update(placement_policy=PLACEMENT_POLICY, reference_source_layout_sha256=sha(args.output_dir / 'source_layout.json'))
            guard_plan = plan
        from .layout_safety import validate_scene
        clearance = validate_scene(episode.native_env, episode.result['reference_clutter']['objects'] if extension is not None else plan['distractors'])
        plan['initial_clearance_validation'] = clearance
        episode.result['initial_clearance_validation'] = clearance
        plan.update(collection_partition='train' if args.hard_episode_index < 50 else 'eval', appearance_assignment=dict(table_style=table_schedule(args.hard_batch_seed)[args.hard_episode_index], lighting=hard_lighting_assignment(args.hard_episode_index, args.hard_batch_seed)))
        episode.hard_guard = RuntimeGuard(episode, objects, guard_plan, DEFAULT_SCENE_PROFILE.camera)
        episode.result['hard_runtime_validation'] = episode.hard_guard.report
        episode.hard_guard.check(check_view=True)
        atomic_json(args.output_dir / 'hard_scene.json', plan)
    except BaseException:
        clear_hard_scene(episode.native_env)
        (args.output_dir / 'hard_scene.json').unlink(missing_ok=True)
        raise
    episode.result.update(dataset_split='hard', hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed, hard_scene=plan)
    return _hard_visual_metadata(visuals, plan)

def validate_camera_contract(episode):
    """Read actual native and third-person USD cameras after recorder setup."""
    from pxr import UsdGeom
    from core.common.camera_profile import THIRD_PERSON_CAMERAS
    from core.common.five_camera_dataset import CAMERAS
    camera = DEFAULT_SCENE_PROFILE.camera
    names = list(episode.native_env.camera_manager.camera_names[0])
    actual = {}
    for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        sensor = episode.native_env.camera_manager.cameras[0][names.index(name)]
        (p, q) = sensor.get_world_pose(camera_axes='usd')
        prim = episode.stage.GetPrimAtPath(sensor.prim_path)
        usd = UsdGeom.Camera(prim)
        actual[name] = dict(position_xyz_m=np.asarray(p).tolist(), quaternion_wxyz=np.asarray(q).tolist(), focal_length_mm=float(usd.GetFocalLengthAttr().Get()), horizontal_aperture_mm=float(usd.GetHorizontalApertureAttr().Get()), vertical_aperture_mm=float(usd.GetVerticalApertureAttr().Get()))
        if name == 'cam_head':
            if not np.allclose(p, camera.position, atol=1e-05) or abs(np.dot(q, camera.quaternion_wxyz)) < 1 - 1e-06:
                raise ValueError('Actual head camera pose differs from shared profile')
            if not np.allclose([actual[name]['focal_length_mm'], actual[name]['horizontal_aperture_mm'], actual[name]['vertical_aperture_mm']], [camera.focal_length_mm, camera.horizontal_aperture_mm, camera.vertical_aperture_mm], atol=0.0001):
                raise ValueError('Actual head camera optics differ from shared profile')
    for (name, spec) in THIRD_PERSON_CAMERAS.items():
        usd = UsdGeom.Camera(episode.stage.GetPrimAtPath('/World/' + name))
        transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(usd.GetPrim()))
        p = transform[3, :3]
        forward = -transform[2, :3]
        target = np.asarray(spec['target_xyz_m']) - p
        target /= np.linalg.norm(target)
        if not np.allclose(p, spec['position_xyz_m'], atol=1e-05) or not np.allclose(forward, target, atol=1e-05):
            raise ValueError('Third-person camera pose differs from shared profile: ' + name)
        actual[name] = dict(position_xyz_m=p.tolist(), target_xyz_m=spec['target_xyz_m'], focal_length_mm=float(usd.GetFocalLengthAttr().Get()))
        if not np.isclose(actual[name]['focal_length_mm'], spec['focal_length_mm']):
            raise ValueError('Third-person focal length mismatch: ' + name)
    if set(episode.result['camera_videos']) != CAMERAS:
        raise ValueError('Exactly five camera streams required')
    return dict(status='passed', cameras=actual, video_fps=30, resolution=[640, 480], wrist_mount_policy='unmodified official X5 wrist cameras')

def validate_episode(directory, result, slot, batch_seed, *, require_expert=True):
    from core.common.five_camera_dataset import validate_dataset
    directory = Path(directory)
    metadata = result['scene_metadata']
    actual_source = _public_loads((directory / 'source_layout.json').read_text())
    if 'ReferenceClutter' in actual_source or metadata.get('generated_seed') != result['seed']:
        raise ValueError('Hard collection requires a seed-generated task scene')
    plan = _public_loads((directory / 'hard_scene.json').read_text())
    if require_expert and result.get('task_duration_s', result.get('steps_completed', 0) * result.get('physics_dt_s', 0)) > 30.0:
        raise ValueError('Hard task duration exceeds the 30 second publication limit')
    expected = hard_lighting_assignment(slot, batch_seed)
    if result.get('dataset_split') != 'hard' or result.get('hard_episode_index') != slot or result.get('hard_batch_seed') != batch_seed or (plan != _public_loads(json.dumps(result.get('hard_scene')))) or (plan.get('status') != 'applied') or (plan.get('policy_version') != POLICY_VERSION) or (plan.get('placement_policy') != PLACEMENT_POLICY) or (plan.get('lighting_generalization') != expected) or (plan.get('config') != _public_loads(json.dumps(asdict(config(slot, batch_seed))))):
        raise ValueError('Hard scene/slot/policy metadata mismatch')
    for key in ('camera_stand_validation', 'camera_contract_validation', 'hard_runtime_validation', 'initial_clearance_validation'):
        if result.get(key, {}).get('status') != 'passed':
            raise ValueError('Missing Hard validation: ' + key)
    guard = result['hard_runtime_validation']
    if guard['checked_view_frames'] < result['video_frames'] or guard['checked_physics_steps'] < result['steps_completed']:
        raise ValueError('Hard runtime coverage is incomplete')
    if plan['table']['style'] != table_schedule(batch_seed)[slot]:
        raise ValueError('Scheduled table style mismatch')
    artifacts = [('hard_scene_overrides.usda', 'overrides_sha256')]
    if 'ReferenceClutter' in actual_source:
        if not plan.get('reference_clutter', {}).get('applied') or plan['distractors']:
            raise ValueError('Train requires exact reference clutter without extra objects')
        if _public_loads((directory / 'distractor_catalog.json').read_text())['objects'] != actual_source['ReferenceClutter']['objects']:
            raise ValueError('Train clutter catalog differs from saved layout')
        artifacts += [('reference_clutter_overrides.usda', 'reference_overrides_sha256'), ('distractor_catalog.json', 'reference_catalog_sha256')]
    else:
        source = _public_loads((directory / 'source_layout.json').read_text())
        if 'ReferenceClutter' in source or not 9 <= len(plan['distractors']) <= 11:
            raise ValueError('Eval requires shared random 9..11 props without fixed reference layout')
        expected_config = config(slot, batch_seed)
        ids = [p['asset']['id'] for p in plan['distractors']]
        if len(set(ids)) != len(ids) or not set(ids) <= set(expected_config.distractor_asset_ids):
            raise ValueError('Eval clutter outside frozen shared pool')
        if sha(directory / 'distractor_catalog.json') != sha(expected_config.catalog_path):
            raise ValueError('Eval catalog hash mismatch')
    for (filename, key) in artifacts:
        if sha(directory / filename) != plan[key]:
            raise ValueError('Hard artifact hash mismatch: ' + filename)
    texture = plan['table'].get('texture_file')
    if texture and sha(directory / texture) != plan['applied_table']['texture_sha256']:
        raise ValueError('Hard table texture hash mismatch')
    if sha(directory / 'source_layout.json') != plan['reference_source_layout_sha256']:
        raise ValueError('Hard source layout changed')
    validation = validate_dataset(directory, result, result['video_frames'], result['steps_completed'])
    if require_expert:
        from .acceptance import finish_passed
        if not result.get('success') or result.get('expert_collection_skipped') or (not result.get('expert_data_eligible')) or (not finish_passed(result)) or result.get('failure_reasons') or (not result.get('planner_validation', {}).get('passed')):
            raise ValueError('Hard publication requires physical expert success and planner evidence')
        expected_keys = [k['key'] for k in result.get('semantics', {}).get('keys', [])]
        if len(expected_keys) != 8 or [e['key'] for e in result.get('strike_events', [])] != expected_keys:
            raise ValueError('Eight ordered physical strikes required')
    return dict(passed=True, episode_index=slot, lighting_color=expected['color_name'], dataset=validation, expert_required=require_expert)
