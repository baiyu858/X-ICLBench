"""Qualify clutter before recording with bounded, physics-checked visual retries."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json, os, shutil
from pathlib import Path
from core.common.hard_scene import apply_hard_scene, _hard_visual_metadata
from core.common.task_hard import RuntimeGuard, PLACEMENT_POLICY
from .clutter_layout import sample
from .unified_visual_quality import qualify

def apply_candidates(ep, visuals, config, placement, objects, task_bounds, camera):
    args = ep.args
    records = []
    appearance = {}
    checkpoint = os.environ.get('T13_ASSET_FREQUENCY_CHECKPOINT')
    if checkpoint:
        appearance = _public_loads(Path(checkpoint).read_text()).get('asset_appearance_counts', {})
    for candidate in range(6):
        directory = args.output_dir / 'clutter_candidates' / f'candidate_{candidate:02d}'
        directory.mkdir(parents=True, exist_ok=False)
        sampling_seed = (args.seed + candidate * 104729) % 2 ** 32
        record = dict(candidate=candidate, sampling_seed=sampling_seed, directory=str(directory))
        try:
            plan = apply_hard_scene(ep.native_env, directory, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, config=config, preserve_failed_layer=True, reuse_visual_layer=True, scene_sampler=lambda _seed, **kw: sample(sampling_seed, task_bounds=task_bounds, camera=camera, appearance_counts=appearance, **kw), **placement)
            plan['seed'] = args.seed
            plan['layout_generation']['sampling_seed'] = sampling_seed
            plan['placement_policy'] = PLACEMENT_POLICY
            plan['head_view_validation'] = dict(status='passed', method='complete_projected_AABBs', image_margin=0.02, task_bounds_world_m=[[lo.tolist(), hi.tolist()] for (lo, hi) in task_bounds])
            ep.hard_guard = RuntimeGuard(ep, objects, plan, camera)
            ep.hard_guard.check(check_view=True)
            quality = qualify(ep, plan, evidence_dir=directory)
        except (ValueError, RuntimeError) as exc:
            record.update(accepted=False, error=str(exc))
            quality_file = directory / 'unified_scene_quality.json'
            if quality_file.exists():
                record['rendered_quality'] = _public_loads(quality_file.read_text())
            records.append(record)
            ep.hard_guard = None
            authored = getattr(ep.native_env, '_shared_hard_layer', None) is not None
            shutil.rmtree(directory)
            (args.output_dir / 'clutter_candidate_search.json').write_text(json.dumps(records, indent=2) + '\n')
            if authored:
                try:
                    bodies = [obj for obj in ep.native_objects.values() if hasattr(obj, 'get_world_pose')]
                    if not bodies:
                        raise RuntimeError('No native rigid bodies available for health check')
                    for obj in bodies:
                        obj.get_world_pose()
                except Exception as health_error:
                    raise ValueError('Clutter scene requires fresh physics world: ' + str(exc) + '; physics health: ' + str(health_error)) from exc
                record['physics_views_healthy_after_rejection'] = True
            ep.result['clutter_candidate_search'] = records
            continue
        record.update(accepted=True, rendered_quality=quality)
        records.append(record)
        for name in ('hard_scene_overrides.usda', 'distractor_catalog.json', 'quality_initial_head.png'):
            shutil.copy2(directory / name, args.output_dir / name)
        texture = plan['table'].get('texture_file')
        if texture:
            shutil.copy2(directory / texture, args.output_dir / texture)
        quality['image'] = str(args.output_dir / 'quality_initial_head.png')
        (args.output_dir / 'unified_scene_quality.json').write_text(json.dumps(quality, indent=2) + '\n')
        (args.output_dir / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
        (args.output_dir / 'clutter_candidate_search.json').write_text(json.dumps(records, indent=2) + '\n')
        ep.result.update(dataset_split='hard', hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed, hard_scene=plan, hard_runtime_validation=ep.hard_guard.report, unified_scene_quality=quality, clutter_candidate_search=records, table_material_validation=dict(passed=True, source='shared Hard material verification', checked_prims=plan['applied_table']['verified_geometry_count'], table_path=plan['applied_table']['table_path'], color_rgb=plan['table']['base_color_rgb']))
        return _hard_visual_metadata(visuals, plan)
    raise ValueError('All six clutter proposals failed geometric/actual-render qualification; switch task layout')
