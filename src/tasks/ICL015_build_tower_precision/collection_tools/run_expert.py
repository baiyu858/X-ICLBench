"""Collect a physical six-piece tower episode using native CuRobo and shared data."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import sys, os, argparse, json, traceback, fcntl, hashlib, shutil, signal
from datetime import datetime
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ.setdefault('OMP_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
from runtime_scene import prepare_episode
from tower_expert import Episode
from tower_policy import plan_targets, MAX_DATA_SECONDS

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--render-gpu', required=True, type=int)
    p.add_argument('--seed', type=int, default=15000)
    p.add_argument('--planning-check', action='store_true')
    p.add_argument('--route-profile', type=int, choices=range(3), default=0)
    p.add_argument('--planning-strategy', choices=['layered', 'lookahead'], default='layered')
    p.add_argument('--motion-profile', choices=['compact70', 'standard'], default='compact70')
    p.add_argument('--arch-grasp-location', choices=['edge', 'center'], default='edge')
    p.add_argument('--arch-strategy', choices=['direct', 'handoff', 'single'], default='handoff')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--robodojo-root', type=Path, default=Path(_public_path('${ROBODOJO_ROOT}')))
    p.add_argument('--prepare-only', action='store_true', help='Generate the initial scene without launching the simulator')
    from core.common.task_hard import config_for_task, validate_episode
    p.add_argument('--hard', action='store_true')
    p.add_argument('--hard-episode-index', type=int, choices=range(75))
    p.add_argument('--hard-batch-seed', type=int, default=0)
    a = p.parse_args()
    if a.hard:
        if a.hard_episode_index is None or a.hard_batch_seed < 0:
            p.error('Hard collection requires a slot and a nonnegative batch seed')
        config_for_task('ICL015_build_tower_precision', a.hard_episode_index)
    a.task_root = ROOT
    a.output_dir = (a.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL015_build_tower_precision/expert')) / datetime.now().strftime('episode_%Y%m%d_%H%M%S')).resolve()
    a.output_dir.mkdir(parents=True, exist_ok=False)
    if a.prepare_only:
        layout, metadata = prepare_episode(a.seed, a.robodojo_root, a.output_dir)
        plan_targets(metadata['requested_positions_m'], metadata['object_dimensions_m'])
        return 0
    result = {'success': False, 'expert_data_eligible': False, 'failure_reasons': [], 'events': [], 'arch_strategy': a.arch_strategy, 'route_profile': a.route_profile, 'dataset_schema_version': 'shared_five_camera_three_trajectory_depth_parquet_v1'}
    result['dataset_split'] = 'hard' if a.hard else 'clean'
    app = ep = None
    lock = (_PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL015_build_tower_precision')) / f'.tower_worker_gpu{a.render_gpu}.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = a.output_dir / 'code_snapshot'
        snapshot.mkdir()
        result['code_snapshot_sha256'] = {}
        for source in sorted((ROOT / 'collection_tools').rglob('*.py')):
            name = source.relative_to(ROOT / 'collection_tools')
            destination = snapshot / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            result['code_snapshot_sha256'][str(name)] = hashlib.sha256(source.read_bytes()).hexdigest()
        layout, metadata = prepare_episode(a.seed, a.robodojo_root, a.output_dir)
        metadata.pop('expert_data_eligible', None)
        metadata.update(collection_mode='physical_tower_expert', eligibility_requires_physical_success=True)
        result['scene_metadata'] = metadata
        (a.output_dir / 'scene_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        plan_targets(metadata['requested_positions_m'], metadata['object_dimensions_m'])
        result['target_geometry_preflight_passed'] = True
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import launch_official_app
        selection = resolve_gpu_selection(a.render_gpu, graphics_order='kit_pci')
        result['gpu_selection'] = selection
        app = launch_official_app(a.robodojo_root, a.render_gpu, gpu_selection=selection, isolate_cuda=True)
        a.render_gpu = selection['cuda_gpu']

        def interrupted(signum, frame):
            from core.common.collection_guard import atomic_json
            result.update(success=False, expert_data_eligible=False, worker_finished=False, interrupted_signal=signum)
            result['failure_reasons'].append(f'Worker interrupted by signal {signum}')
            if ep is not None:
                result.update(steps_completed=ep.step_count, video_frames=ep.frame_count)
            atomic_json(a.output_dir / 'result.json', result)
            os._exit(128 + signum)
        signal.signal(signal.SIGTERM, interrupted)
        ep = Episode(a, app, result, layout, metadata)
        ep.run()
    except Exception as exc:
        from tower_diagnostics import failure_record
        event = result.get('events', [])[-1] if result.get('events') else {}
        result['terminal_failure'] = failure_record(exc, phase=event.get('phase', 'initialization_or_preflight'), label=event.get('target'), arm=event.get('arm'))
        result['success'] = False
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if ep is not None:
            result.update(steps_completed=ep.step_count, video_frames=ep.frame_count)
            try:
                ep.close()
            except Exception as exc:
                result['failure_reasons'].append('Cleanup: ' + str(exc))
                result['success'] = False
        if result['success']:
            from validate_episode import validate
            result['episode_validation'] = validate(a.output_dir, result)
            if not result['episode_validation']['passed']:
                result['success'] = False
                result['failure_reasons'].append('Independent saved-trajectory tower validation failed')
        from tower_policy import duration_check
        result['duration_validation'] = duration_check(result)
        if result['success'] and (not result['duration_validation']['passed']):
            result['failure_reasons'].append('ICL015 recording has invalid timing metadata')
            result['success'] = False
        if a.hard and result['success']:
            try:
                validate_episode(a.output_dir, result, 'ICL015_build_tower_precision',
                                 a.hard_episode_index, a.hard_batch_seed)
            except (ValueError, OSError) as exc:
                result.update(success=False, expert_data_eligible=False)
                result['failure_reasons'].append('Hard scene validation failed: ' + str(exc))
        result['expert_data_eligible'] = bool(result['success'] and result.get('dataset_validation', {}).get('passed') and result.get('trajectory_quality', {}).get('passed') and (not result.get('expert_collection_skipped')) and (not result['failure_reasons']))
        (a.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        lock.close()
        print('TOWER_RESULT', a.output_dir, result['success'], result['expert_data_eligible'], result['failure_reasons'], flush=True)
    passed = result['expert_data_eligible'] or (a.planning_check and result.get('planning_check_passed') and result.get('dataset_validation', {}).get('passed') and (not result['failure_reasons']))
    code = 0 if passed else 1
    if app is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code
if __name__ == '__main__':
    raise SystemExit(main())
