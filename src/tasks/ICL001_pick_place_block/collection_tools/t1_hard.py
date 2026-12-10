"""T1 adapter for the shared Hard scene and five-camera dataset contracts.

Published assets retain their certified resting poses and source materials.
Layout quality and task execution are separate gates; neither is inferred from
the asset library's approval. This module does not change the Clean controller.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict, replace
from functools import lru_cache
import fcntl
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np
from core.common.clutter_selection import episode_split
from core.common.distractor_assets import asset_allowed_in_split, file_sha256, load_distractor_catalog
from core.common.hard_lighting import build_hard_lighting_schedule, hard_lighting_assignment
from core.common.hard_quality import QualityLimits, assess_rendered_layout, require_asset_quality
from core.common.hard_scene import HardSceneConfig, POLICY_VERSION, apply_hard_scene, sample_hard_scene
from core.common.task_hard import RuntimeGuard, digest, rendered_bounds, head_rectangle, item_bounds, require_in_frame
ROOT = Path(__file__).resolve().parents[3]
TASK = 'ICL001_pick_place_block'
LIBRARY = _PublicPath(_public_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime/assets/distractors/unified'))
POLICY = 't1_shared_hard_full_pool_fixed_count_v1'
PLACEMENT_POLICY = 't1_multidraw_multiyaw_density_search_aabb_4cm_v3'
MATERIAL_CACHE = Path(__file__).resolve().parents[1] / 'reports/hard_material_fidelity'
LIMITS = QualityLimits(min_count=9, max_count=11)
EXCLUDE_FAMILIES = {'block', 'plate', 'bowl_blue', 'rubiks_cube', 'pear', 'peach', 'mango', 'mandarin'}

@lru_cache(maxsize=2)
def _catalog(catalog_hash, release_hash):
    catalog = load_distractor_catalog(LIBRARY / 'catalog.json')
    release = _public_loads((LIBRARY / 'release.json').read_text())
    if catalog['sha256'] != catalog_hash or release.get('status') != 'published' or release.get('catalog_sha256') != catalog_hash or (release.get('approval_scope') != 'static_visual_hard_clutter'):
        raise ValueError('T1 Hard requires the published unified static-visual release')
    return catalog

def catalog():
    return _catalog(file_sha256(LIBRARY / 'catalog.json'), file_sha256(LIBRARY / 'release.json'))

def config_for_slot(slot):
    split = episode_split(slot)
    c = catalog()
    eligible = tuple((a['id'] for a in c['assets'] if asset_allowed_in_split(a, split) and a.get('family', a['id']) not in EXCLUDE_FAMILIES))
    return HardSceneConfig(catalog_path=c['path'], distractor_asset_ids=eligible, clutter_split=split, clutter_pool_sha256=c['sha256'], distractor_count=(9, 11), distractor_scale=(1.0, 1.0), max_placement_attempts=2000)

def batch_plan(seed):
    plan = build_hard_lighting_schedule(seed)
    plan.update(task=TASK, task_policy=POLICY, scene_policy=POLICY_VERSION, clutter_release=catalog()['release_id'], catalog_sha256=catalog()['sha256'], release_sha256=file_sha256(LIBRARY / 'release.json'), quality_limits=asdict(LIMITS), excluded_families=sorted(EXCLUDE_FAMILIES), family_limits=dict(min_distinct_per_episode=6, max_bottle_per_episode=1, max_headphones_per_episode=1), rendered_density_scope='all visual clutter: added certified assets plus five native dynamic fruit distractors; exclude target/plate/robots', asset_partitions=[dict(slots=[0, 49], config=asdict(config_for_slot(0))), dict(slots=[50, 74], config=asdict(config_for_slot(50)))], placement_policy=PLACEMENT_POLICY, sampling='one count in 9..11 per seed; 12 full-pool draws at the same count, multi-yaw diverse density-guided AABB search; 4cm clearance; actual masks decide; no count/scale fallback', existing_dynamic_fruits='preserved; not counted as added Hard clutter', capture_contract='five RGB + physics-rate joint/ee_pose/ee_delta + five uint16-mm depth streams')
    plan['plan_sha256'] = digest(plan)
    return _public_loads(json.dumps(plan))

def ensure_batch_plan(directory, seed):
    expected = batch_plan(seed)
    path = Path(directory) / 'hard_batch_plan.json'
    if path.exists():
        if _public_loads(path.read_text()) != expected:
            raise ValueError('Hard seed, release or policy changed; use a new batch directory')
    else:
        with path.open('x') as stream:
            json.dump(expected, stream, indent=2)
            stream.write('\n')
    return expected

def add_arguments(parser):
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--hard-episode-index', type=int)
    parser.add_argument('--hard-batch-seed', type=int, default=0)
    parser.add_argument('--hard-smoke-seconds', type=float, default=0.0, help='Record a Hard startup test; never an accepted demonstration')

def validate_arguments(args):
    if not args.hard:
        if args.hard_episode_index is not None or args.hard_batch_seed or args.hard_smoke_seconds:
            raise ValueError('Hard options require --hard')
        return
    hard_lighting_assignment(args.hard_episode_index, args.hard_batch_seed)
    if args.record is None or args.batch_count != 1 or args.target_successes is not None or (args.phase != 'place') or (args.execution_mode != 'motion-plan') or args.audit_only or args.check_reachability:
        raise ValueError('Hard requires one recorded motion-plan place episode per fixed slot')
    if not np.isfinite(args.hard_smoke_seconds) or not 0 <= args.hard_smoke_seconds <= 30:
        raise ValueError('--hard-smoke-seconds must be in 0..30')
    if args.record_fps != 30 or args.record_every != 8 or args.record_camera != 'cam_head':
        raise ValueError('Hard requires the shared main camera and 30 FPS at 240 Hz')
    args.record_all_cameras = True
    config_for_slot(args.hard_episode_index)

def fixed_count_scene(seed, *, task_bounds, camera, **kwargs):
    """Shared asset/table/light sampling, then multi-orientation layout search.

    Rotated AABBs retain the full 4cm Euclidean clearance, without wasting the
    empty circular corners around long objects. Diverse packings compete on a
    projected visibility score; a failed count is never reduced.
    Actual rendered masks and composed geometry remain separate acceptance gates.
    """
    count = 9 + int(digest([POLICY, seed])[:8], 16) % 3
    requested = kwargs['config']
    plan = sample_hard_scene(seed, **{**kwargs, 'config': replace(requested, distractor_count=(count, count)), 'table_bounds_xy': [-3.0, -3.0, 3.0, 3.0], 'protected_regions': [[-0.01, -0.01, 0.01, 0.01]]})
    for (i, bounds) in enumerate(task_bounds):
        require_in_frame(head_rectangle(*bounds, camera), f'task_{i}')
    from t1_hard_placement import pack
    (best, best_score, attempts) = (None, -np.inf, [])
    for draw in range(12):
        clutter_seed = seed if draw == 0 else int(digest([PLACEMENT_POLICY, seed, draw])[:15], 16)
        draft = plan if draw == 0 else sample_hard_scene(clutter_seed, **{**kwargs, 'config': replace(requested, distractor_count=(count, count)), 'table_bounds_xy': [-3.0, -3.0, 3.0, 3.0], 'protected_regions': [[-0.01, -0.01, 0.01, 0.01]]})
        families = [item['asset'].get('family', item['asset']['id']) for item in draft['distractors']]
        attempt = dict(draw=draw, clutter_seed=clutter_seed, assets=[item['asset']['id'] for item in draft['distractors']])
        attempts.append(attempt)
        if len(set(families)) < 6 or families.count('bottle') > 1 or families.count('headphones') > 1:
            attempt['rejected'] = 'family diversity/frequency'
            continue
        rng = np.random.default_rng(int(digest([PLACEMENT_POLICY, seed, draw, 'packing'])[:16], 16))
        try:
            (chosen, rectangles, search) = pack(draft['distractors'], bounds=kwargs['table_bounds_xy'], regions=kwargs['protected_regions'], tabletop_z=kwargs['tabletop_z'], camera=camera, rng=rng, clearance=requested.clearance_m)
        except ValueError as exc:
            attempt['rejected'] = str(exc)
            continue
        attempt.update(search)
        if search['projected_search_score'] > best_score:
            best = (chosen, rectangles, search, draw)
            best_score = search['projected_search_score']
    if best is None:
        raise ValueError('No complete full-count layout in 12 full-pool draws; clearance/scale unchanged')
    (chosen, rectangles, search, selected_draw) = best
    plan['distractors'] = chosen
    plan['placement_search'] = dict(**search, selected_draw=selected_draw, full_pool_draws=attempts, fixed_count_per_draw=count, native_table_lighting_seed=seed, acceptance='independent actual RGB/semantic masks, support/materials, runtime and physical task')
    plan['placement'] = {key: kwargs[key] for key in ('table_bounds_xy', 'tabletop_z', 'protected_regions')}
    plan['placement_policy'] = PLACEMENT_POLICY
    plan['head_view_validation'] = dict(status='passed', method='complete_projected_rotated_AABBs', image_margin=0.02, task_bounds_world_m=[[np.asarray(v).tolist() for v in pair] for pair in task_bounds], distractors=[dict(id=item['asset']['id'], normalized_image_bounds=rect.tolist()) for (item, rect) in zip(plan['distractors'], rectangles)])
    plan['config'] = asdict(requested)
    plan['task_policy'] = POLICY
    plan['requested_distractor_count'] = count
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = digest(plan)
    return plan

def apply_scene(env, layout, output, args):
    from core.common.hard_scene_usd import world_bounds
    from core.common.native_x5 import robot_root
    from core.common.official_environment import DEFAULT_CAMERA_PROFILE
    from smoke_scene import _runtime_rigid
    output = Path(output)
    frozen = output.parent / 'hard_batch_plan.json'
    if frozen.exists() and _public_loads(frozen.read_text()) != batch_plan(args.hard_batch_seed):
        raise ValueError('Frozen Hard batch plan changed')
    stage = env.scene_manager.stage
    table = env.scene_manager._tables[0].prim_path
    (low, high) = world_bounds(stage, table)
    objects = {item['label']: _runtime_rigid(env.scene_manager, item) for group in layout['Rigid'].values() for item in group}
    bounds = {name: rendered_bounds(stage, obj.prim_path) for (name, obj) in objects.items()}
    regions = [[a[0], a[1], b[0], b[1]] for (a, b) in bounds.values()]
    (target, plate) = (bounds['target'], bounds['green_plate'])
    a = np.minimum(target[0], plate[0])
    b = np.maximum(target[1], plate[1])
    regions.append([a[0] - 0.1, a[1] - 0.1, b[0] + 0.1, b[1] + 0.1])
    for key in env.robot_manager.robot_key:
        root = robot_root(key, stage)
        for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8'):
            if stage.GetPrimAtPath(root + '/' + link):
                (a, b) = rendered_bounds(stage, root + '/' + link)
                regions.append([a[0], a[1], b[0], b[1]])
    placement = dict(table_bounds_xy=np.r_[low[:2], high[:2]].tolist(), tabletop_z=float(high[2]), protected_regions=regions)
    (output / 'hard_placement_preflight.json').write_text(json.dumps(dict(placement, task_bounds_world_m={name: [a.tolist(), b.tolist()] for (name, (a, b)) in bounds.items()}), indent=2) + '\n')
    plan = apply_hard_scene(env, output, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, config=config_for_slot(args.hard_episode_index), scene_sampler=lambda seed, **kw: fixed_count_scene(seed, task_bounds=list(bounds.values()), camera=DEFAULT_CAMERA_PROFILE, **kw), **placement)
    episode = SimpleNamespace(native_env=env, manager=env.robot_manager)
    guard = RuntimeGuard(episode, objects, plan, DEFAULT_CAMERA_PROFILE, task=TASK)
    guard.check(check_view=True)
    context = dict(dataset_split='hard', hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed, hard_scene=plan, hard_runtime_validation=guard.report, hard_task_policy=POLICY)
    (output / 'randomization.json').write_text(json.dumps(dict(dataset_split='hard', source='shared_runtime.hard_scene', task_policy=POLICY, seed=args.seed, table=plan['table'], lighting=plan['lighting_generalization'], lighting_profile=plan['lighting_profile'], added_visual_clutter=len(plan['distractors']), existing_dynamic_fruits='preserved'), indent=2) + '\n')
    env._t1_hard_guard = guard
    sensor = LayoutQuality(env, plan, objects, output)
    return (context, sensor)

class LayoutQuality:
    """Measure actual RGB/semantic pixels from the unchanged official head camera."""

    def __init__(self, env, plan, objects, output):
        import omni.replicator.core as rep
        from pxr import Usd, UsdGeom
        from isaacsim.core.utils.semantics import add_update_semantics
        (self.env, self.plan, self.output) = (env, plan, Path(output))
        self.objects = objects
        self.product = None
        self.annotators = []
        stage = env.scene_manager.stage
        groups = [('table', env.scene_manager._tables[0].prim_path)]
        groups += [('task_' + name, obj.prim_path) for (name, obj) in objects.items()]
        groups += [('clutter_' + str(i), item['prim_path']) for (i, item) in enumerate(plan['distractors'])]
        with Usd.EditContext(stage, env._shared_hard_layer[1]):
            for (label, path) in groups:
                for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
                    if prim.IsA(UsdGeom.Gprim) and (not prim.IsInstanceProxy()):
                        add_update_semantics(prim, label, type_label='t1_hard', suffix='T1Hard')
        names = env.camera_manager.camera_names[0]
        camera = env.camera_manager.cameras[0][names.index('cam_head')]
        self.product = rep.create.render_product(camera.prim_path, (640, 480))
        for name in ('rgb', 'semantic_segmentation'):
            params = dict(semanticTypes=['t1_hard'], colorize=False) if name != 'rgb' else None
            annotator = rep.AnnotatorRegistry.get_annotator(name, init_params=params, device='cpu', do_array_copy=True)
            annotator.attach(self.product)
            self.annotators.append(annotator)

    def measure(self):
        import imageio.v2 as imageio
        from core.common.hard_scene_usd import exact_visible_bounds
        rgb = np.asarray(self.annotators[0].get_data())
        payload = self.annotators[1].get_data()
        masks = np.asarray(payload['data']).squeeze()
        if rgb.shape[:2] != (480, 640) or masks.shape != (480, 640):
            raise ValueError('Hard quality RGB/semantic render is missing or wrong-sized')
        labels = payload['info']['idToLabels']

        def mask(label):
            ids = [int(k) for (k, value) in labels.items() if isinstance(value, dict) and value.get('t1_hard') == label]
            return np.isin(masks, ids)
        clutter = [mask('clutter_' + str(i)) for i in range(len(self.plan['distractors']))]
        task_pixels = {name: int(mask('task_' + name).sum()) for name in self.objects}
        native_clutter = [mask('task_' + name) for name in self.objects if name.startswith('distractor_')]
        union = np.logical_or.reduce(clutter + native_clutter)
        table_union = union | mask('table')
        cells = sum((bool(np.count_nonzero(tile) >= LIMITS.min_object_pixels) for row in np.array_split(union, 3) for tile in np.array_split(row, 4, axis=1)))
        (contacts, materials) = ([], [])
        material_dir = self.output / 'hard_materials'
        material_dir.mkdir(exist_ok=True)
        for item in self.plan['distractors']:
            asset = item['asset']
            require_asset_quality(asset['quality_certificate'], current_sha256=file_sha256(asset['resolved_path']))
            candidate = material_dir / (asset['id'] + '.usda')
            proof = material_evidence(asset, candidate)
            materials.append(dict(id=asset['id'], sha256=asset['sha256'], proof=proof, composed_file=str(candidate.relative_to(self.output)), composed_sha256=file_sha256(candidate)))
            (low, high) = exact_visible_bounds(self.env.scene_manager.stage, item['prim_path'])
            contacts.append(dict(id=asset['id'], minimum_mesh_above_table_m=float(low[2] - self.plan['placement']['tabletop_z'])))
        self.env._t1_hard_guard.check(check_view=True)
        record = dict(measurement='actual_rendered_semantic_masks', object_count=len(clutter), visible_pixels_per_object={item['asset']['id']: int(pixels.sum()) for (item, pixels) in zip(self.plan['distractors'], clutter)}, clutter_coverage_of_table=float(union.sum() / max(1, table_union.sum())), occupied_grid_cells=cells, mesh_table_contacts=contacts, visible_pixels_task_objects=task_pixels, density_scope='added certified visual clutter plus five native dynamic fruit distractors', added_static_object_count=len(clutter), native_dynamic_object_count=len(native_clutter), total_visible_clutter_objects=len(clutter) + len(native_clutter), support_and_material_gate_scope='added certified static visual assets; native dynamic fruit retain original task physics', visible_added_clutter_coverage_of_table=float(np.logical_or.reduce(clutter).sum() / max(1, table_union.sum())), geometry=dict(passed=all((not np.all(np.minimum(a['actual_bounds_world_m'][1], b['actual_bounds_world_m'][1]) > np.maximum(a['actual_bounds_world_m'][0], b['actual_bounds_world_m'][0])) for (i, a) in enumerate(self.plan['distractors']) for b in self.plan['distractors'][i + 1:]))), robot_geometry=dict(passed=self.env._t1_hard_guard.report['status'] == 'passed'), materials=materials, task_policy=POLICY, scene_plan_sha256=self.plan['plan_sha256'])
        assessment = assess_rendered_layout(record, limits=LIMITS)
        if any((pixels < LIMITS.min_object_pixels for pixels in task_pixels.values())):
            assessment['passed'] = False
            assessment['issues'].append('task_object_occluded_or_tiny')
        imageio.imwrite(self.output / 'hard_head_rgb.png', rgb[..., :3])
        np.savez_compressed(self.output / 'hard_head_masks.npz', masks=masks, clutter=union, individual_clutter=np.stack(clutter), native_clutter=np.stack(native_clutter), table_union=table_union)
        record.update(assessment=assessment, rgb_file='hard_head_rgb.png', mask_file='hard_head_masks.npz')
        record['rgb_sha256'] = file_sha256(self.output / record['rgb_file'])
        record['mask_sha256'] = file_sha256(self.output / record['mask_file'])
        (self.output / 'hard_layout_quality.json').write_text(json.dumps(record, indent=2) + '\n')
        if not assessment['passed']:
            raise ValueError('Hard rendered layout rejected: ' + ', '.join(assessment['issues']))
        return dict(passed=True, file='hard_layout_quality.json', sha256=file_sha256(self.output / 'hard_layout_quality.json'), assessment=assessment)

    def close(self):
        try:
            for annotator in self.annotators:
                annotator.detach(self.product)
        finally:
            self.annotators.clear()
            if self.product is not None:
                self.product.destroy()
                self.product = None

def material_cache_key(asset):
    return digest(dict(asset=asset['sha256'], dependencies=asset.get('dependencies', {}), modules=asset.get('runtime_shader_modules', {})))

def material_evidence(asset, candidate):
    """Reuse a hash-bound source/material proof; changed inputs require re-audit."""
    cache = MATERIAL_CACHE / material_cache_key(asset)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _material_evidence_locked(asset, candidate, cache)

def _material_evidence_locked(asset, candidate, cache):
    from pxr import Usd
    from core.common.material_fidelity import assert_material_fidelity
    receipt = cache / 'proof.json'
    cached = cache / 'composed.usda'
    if receipt.is_file() and cached.is_file():
        record = _public_loads(receipt.read_text())
        if record.get('key') == material_cache_key(asset) and record.get('proof', {}).get('passed') is True and (file_sha256(cached) == record.get('composed_sha256')):
            try:
                os.link(cached, candidate)
            except OSError:
                shutil.copyfile(cached, candidate)
            return record['proof']
    composed = Usd.Stage.CreateInMemory()
    root = composed.DefinePrim('/Asset', 'Xform')
    root.GetReferences().AddReference(asset['resolved_path'])
    composed.SetDefaultPrim(root)
    composed.Flatten().Export(str(candidate))
    modules = asset.get('runtime_shader_modules', {})
    proof = assert_material_fidelity(asset['resolved_path'], candidate, source_modules=modules, candidate_modules=modules)
    cache.mkdir(parents=True, exist_ok=True)
    temporary = cache / 'composed.usda.tmp'
    shutil.copyfile(candidate, temporary)
    temporary.replace(cached)
    temporary = cache / 'proof.json.tmp'
    temporary.write_text(json.dumps(dict(key=material_cache_key(asset), proof=proof, composed_sha256=file_sha256(cached)), indent=2) + '\n')
    temporary.replace(receipt)
    return proof

def validate_episode(directory, result, slot, seed, *, require_success=True):
    """Re-read immutable evidence; the batch collector also calls this on resume."""
    directory = Path(directory)
    plan = _public_loads((directory / 'hard_scene.json').read_text())
    if result.get('dataset_split') != 'hard' or result.get('hard_task_policy') != POLICY or result.get('hard_episode_index') != slot or (result.get('hard_batch_seed') != seed) or (plan != _public_loads(json.dumps(result.get('hard_scene')))) or (plan.get('status') != 'applied') or (plan.get('policy_version') != POLICY_VERSION) or (plan.get('task_policy') != POLICY) or (plan.get('placement_policy') != PLACEMENT_POLICY) or (plan.get('lighting_generalization') != hard_lighting_assignment(slot, seed)) or (plan.get('config') != _public_loads(json.dumps(asdict(config_for_slot(slot))))) or (len(plan['distractors']) != plan.get('requested_distractor_count')):
        raise ValueError('T1 Hard scene/config/slot/lighting mismatch')
    if require_success and (result.get('success') is not True or result.get('physical_pick_place_verified') is not True or result.get('stage') != 'verified_object_in_container'):
        raise ValueError('Hard requires the original complete physical pick/place/home success')
    for (file, expected) in [('hard_scene_overrides.usda', plan['overrides_sha256']), ('distractor_catalog.json', plan['catalog']['sha256'])]:
        if file_sha256(directory / file) != expected:
            raise ValueError('Hard artifact hash mismatch: ' + file)
    texture = plan['table'].get('texture_file')
    if texture and file_sha256(directory / texture) != plan['applied_table']['texture_sha256']:
        raise ValueError('Hard table texture changed')
    quality = result.get('hard_layout_quality', {})
    if quality.get('passed') is not True or quality.get('file') != 'hard_layout_quality.json':
        raise ValueError('Missing Hard layout acceptance')
    if file_sha256(directory / quality['file']) != quality.get('sha256'):
        raise ValueError('Hard layout evidence hash mismatch')
    evidence = _public_loads((directory / quality['file']).read_text())
    if not assess_rendered_layout(evidence, limits=LIMITS)['passed'] or evidence.get('scene_plan_sha256') != plan['plan_sha256'] or len(evidence.get('visible_pixels_task_objects', {})) != 7 or any((v < LIMITS.min_object_pixels for v in evidence['visible_pixels_task_objects'].values())):
        raise ValueError('Hard layout quality gate rejected evidence')
    for (file, key) in [('hard_head_rgb.png', 'rgb_sha256'), ('hard_head_masks.npz', 'mask_sha256')]:
        if file_sha256(directory / file) != evidence.get(key):
            raise ValueError('Hard rendered evidence changed: ' + file)
    with np.load(directory / 'hard_head_masks.npz', allow_pickle=False) as masks:
        individual = masks['individual_clutter']
        native = masks['native_clutter']
        (union, table) = (masks['clutter'], masks['table_union'])
        if individual.shape != (len(plan['distractors']), 480, 640) or union.shape != (480, 640) or native.shape != (5, 480, 640) or any((n.sum() < LIMITS.min_object_pixels for n in native)) or (not np.array_equal(union, np.logical_or.reduce(np.concatenate([individual, native])))):
            raise ValueError('Hard semantic evidence dimensions mismatch')
        actual = dict(evidence, visible_pixels_per_object={item['asset']['id']: int(pixels.sum()) for (item, pixels) in zip(plan['distractors'], individual)}, clutter_coverage_of_table=float(union.sum() / max(1, table.sum())), occupied_grid_cells=sum((bool(np.count_nonzero(tile) >= LIMITS.min_object_pixels) for row in np.array_split(union, 3) for tile in np.array_split(row, 4, axis=1))))
        if not assess_rendered_layout(actual, limits=LIMITS)['passed']:
            raise ValueError('Hard rendered pixels fail frozen quality limits')
    materials = evidence.get('materials', [])
    if {m['id'] for m in materials} != {p['asset']['id'] for p in plan['distractors']}:
        raise ValueError('Hard material evidence is incomplete')
    for item in plan['distractors']:
        asset = item['asset']
        require_asset_quality(asset['quality_certificate'], current_sha256=file_sha256(asset['resolved_path']))
        material = next((m for m in materials if m['id'] == asset['id']))
        expected = 'hard_materials/' + asset['id'] + '.usda'
        if material.get('sha256') != asset['sha256'] or material.get('proof', {}).get('passed') is not True or material.get('composed_file') != expected or (file_sha256(directory / expected) != material.get('composed_sha256')):
            raise ValueError('Hard material proof changed: ' + asset['id'])
    guard = result.get('hard_runtime_validation', {})
    if guard.get('status') != 'passed' or guard.get('checked_view_frames', 0) < result.get('video_frames', 1) or guard.get('checked_physics_steps', 0) < result['steps'] + 1:
        raise ValueError('Incomplete Hard motion/view checks')
    return plan

def finalize_recording(recorder, writer, context, *, success, stage):
    from core.common.five_camera_dataset import validate_dataset
    frames = recorder.frame_count
    recorder.close()
    writer.close()
    writer.metadata.update(context, video_frames=frames)
    provisional = writer.result(success=False, stage='validating_hard_dataset')
    writer.metadata['dataset_validation'] = validate_dataset(writer.output, provisional, frames, writer.step_count)
    if context.get('hard_layout_quality', {}).get('passed') is True:
        validate_episode(writer.output, provisional, context['hard_episode_index'], context['hard_batch_seed'], require_success=False)
    elif success or not context.get('hard_smoke_test'):
        raise ValueError('Rejected Hard quality cannot be published as expert data')
    return writer.result(success=success, stage=stage)
