"""Check official xylophone scene, real cuRobo and synchronized five-camera dataset."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse, datetime, json, os, sys, traceback, signal, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
from tasks.ICL057_play_Xylophone.collection_tools.collection_control.fs_runtime import configure_fs_runtime
configure_fs_runtime(ROOT)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--render-gpu', type=int, required=True)
    p.add_argument('--seed', type=int, default=57000)
    p.add_argument('--output-dir', type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--layout-file', type=Path)
    p.add_argument('--robodojo-root', type=Path, default=Path(_public_path('${ROBODOJO_ROOT}')))
    p.add_argument('--mode', choices=['integration-check', 'expert'], default='integration-check')
    p.add_argument('--rejected-picks', type=Path, help='Measured failed grasps for this exact layout only')
    p.add_argument('--motion-speed', type=float, default=1.5, help='Travel speed multiplier 1..2; contact strikes retain their validated timing')
    p.add_argument('--max-duration-s', type=float, default=30.0, help='Maximum accepted simulated task duration; Hard is capped at 30s')
    p.add_argument('--strike-tempo', choices=['standard', 'brisk'], default='brisk')
    from tasks.ICL057_play_Xylophone.collection_tools.hard_interface import add_arguments, validate_arguments
    add_arguments(p)
    a = p.parse_args()
    validate_arguments(p, a)
    if not 1.0 <= a.motion_speed <= 2.0:
        p.error('--motion-speed must be in 1..2')
    if not 0.0 < a.max_duration_s <= 30.0:
        p.error('--max-duration-s must be in (0,30]')
    a.output_dir = (a.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL057_play_Xylophone')) / datetime.datetime.now().strftime('integration_%Y%m%d_%H%M%S')).resolve()
    a.output_dir.mkdir(parents=True, exist_ok=False)
    result = dict(task='ICL057_play_Xylophone', mode=a.mode, success=False, events=[], failure_reasons=[], seed=a.seed, dataset_schema_version='shared_five_camera_three_trajectory_depth_parquet_v1')
    from core.common.collection_guard import atomic_json
    result['worker_finished'] = False

    def checkpoint(stage):
        result.update(worker_stage=stage, worker_updated_at=time.time())
        atomic_json(a.output_dir / 'result.json', result)

    def interrupted(signum, frame):
        result['failure_reasons'].append(f'Worker interrupted by signal {signum}')
        result.update(worker_passed=False, expert_data_eligible=False)
        checkpoint('interrupted')
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    checkpoint('starting')
    app = episode = None
    try:
        from tasks.ICL057_play_Xylophone.collection_tools.bootstrap import configure
        result['curobo_source_root'] = configure(a.robodojo_root)
        from tasks.ICL057_play_Xylophone.collection_tools.scene import prepare
        if a.hard and a.layout_file is not None:
            raise ValueError("Hard collection generates its initial scene from --seed")
        layout, metadata = prepare(a.output_dir, a.layout_file, seed=a.seed)
        result['scene_metadata'] = metadata
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import launch_official_app
        selection = resolve_gpu_selection(a.render_gpu, graphics_order='kit_pci')
        result['gpu_selection'] = selection
        a.cuda_gpu = selection['cuda_gpu']
        checkpoint('launching_simulator')
        app = launch_official_app(a.robodojo_root, a.render_gpu, gpu_selection=selection, isolate_cuda=True, extra_kit_args='--/validate/p2p/enabled=false --/app/extensions/fsWatcherEnabled=false')
        if a.mode == 'expert' and (not a.hard_smoke_seconds):
            from tasks.ICL057_play_Xylophone.collection_tools.expert import ExpertEpisode as Episode
        else:
            from tasks.ICL057_play_Xylophone.collection_tools.runtime import Episode
        checkpoint('creating_episode')
        episode = Episode(a, app, result, layout, metadata)
        checkpoint('running_episode')
        if a.hard_smoke_seconds:
            episode.run_hard_smoke()
        else:
            episode.run()
    except BaseException as exc:
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        result['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        checkpoint('finalizing')
        if episode is not None:
            result.update(steps_completed=episode.step_count, video_frames=episode.frame_count)
            try:
                episode.close()
            except Exception as exc:
                result['failure_reasons'].append('close: ' + str(exc))
        completed = result.get('hard_smoke_passed') if a.hard_smoke_seconds else result.get('success') if a.mode == 'expert' else result.get('integration_check_passed')
        if a.hard and (not a.hard_smoke_seconds) and (episode is not None):
            result['task_duration_s'] = episode.step_count * episode.physics_dt
            result['max_duration_s'] = a.max_duration_s
            if result['task_duration_s'] > a.max_duration_s:
                result['failure_reasons'].append(f"Task duration {result['task_duration_s']:.3f}s exceeds {a.max_duration_s:.3f}s")
                completed = False
        passed = bool(completed and result.get('dataset_validation', {}).get('passed') and (not result['failure_reasons']))
        result.update(worker_passed=passed, expert_data_eligible=bool(a.mode == 'expert' and passed and (not a.hard_smoke_seconds)))
        if passed and (not a.hard_smoke_seconds):
            all_calls = [_public_loads(x) for x in (a.output_dir / 'curobo_planner_calls.jsonl').read_text().splitlines()]
            from tasks.ICL057_play_Xylophone.collection_tools.acceptance import planner_evidence, finish_passed
            result['planner_validation'] = planner_evidence(all_calls, result)
            result['planning_search_calls'] = result['planner_validation']['planning_search_calls']
            passed = passed and result['planner_validation']['passed'] and finish_passed(result)
            result['worker_passed'] = passed
            result['expert_data_eligible'] = bool(a.mode == 'expert' and passed)
        if passed and a.hard:
            try:
                from tasks.ICL057_play_Xylophone.collection_tools.hard_interface import validate_episode
                result['hard_validation'] = validate_episode(a.output_dir, result, a.hard_episode_index, a.hard_batch_seed, require_expert=bool(a.mode == 'expert' and (not a.hard_smoke_seconds)))
            except Exception as exc:
                passed = False
                result['failure_reasons'].append('hard validation: ' + str(exc))
                result.update(worker_passed=False, expert_data_eligible=False)
        result['worker_finished'] = not any(('Worker interrupted' in s for s in result['failure_reasons']))
        checkpoint('finished' if result['worker_finished'] else 'interrupted')
        print('[ICL057 RESULT]', json.dumps(dict(passed=passed, output=str(a.output_dir), failures=result['failure_reasons'])), flush=True)
    if app is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if passed else 1)
    return 0 if passed else 1
if __name__ == '__main__':
    raise SystemExit(main())
