"""Run one cuRobo-planned T20 red-blue-yellow-green button episode."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parents[1]))

def persist_result(result, output_dir):
    output_dir = Path(output_dir)
    files = ('source_layout.json', 'trajectory.jsonl', 'video.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4', 'video_frames.jsonl', 'video_left_front.mp4', 'video_right_front.mp4', 'joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet', 'action.parquet', 'camera_pose.parquet', 'modalities.json', 'curobo_planner_calls.jsonl', 'curobo_scene_snapshots.jsonl', 'curobo_nominal_paths.jsonl')
    result.setdefault('dataset_schema_version', 't20_shared_synchronized_v2')
    result['dataset_files'] = [name for name in files if (output_dir / name).is_file()] + ['result.json']
    temporary = output_dir / 'result.json.tmp'
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(output_dir / 'result.json')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True, help='Physical CUDA/Kit GPU index')
    parser.add_argument('--seed', type=int, required=True, help='Seed for the per-episode button layout')
    parser.add_argument('--layout-attempts', type=int, default=32, help='Maximum seeded candidate layouts to validate with cuRobo')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--source-episode', type=Path, help='Physically replay a saved successful episode without changing its layout')
    parser.add_argument('--batch-sources', type=Path, help='JSON source manifest; replay in one native environment')
    parser.add_argument('--time-scale', type=float, default=0.65, help='Replay simulation duration / source duration')
    parser.add_argument('--target-duration', type=float, default=20.0, help='Desired maximum simulation seconds')
    parser.add_argument('--isolate-gpu', action='store_true', default=True, help='Expose only --gpu to CUDA (always enabled); use logical cuda:0')
    from core.common.task_hard import config_for_task, validate_episode
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--hard-episode-index', type=int, choices=range(75))
    parser.add_argument('--hard-batch-seed', type=int, default=0)
    args = parser.parse_args()
    if args.hard:
        if args.hard_episode_index is None or args.hard_batch_seed < 0:
            parser.error('Hard collection requires a slot and a nonnegative batch seed')
        config_for_task('ICL020_press_button_sequence', args.hard_episode_index)
    if args.gpu < 0 or args.seed < 0 or args.layout_attempts < 1:
        parser.error('GPU and seed must be nonnegative; layout-attempts must be positive')
    if not 0 < args.time_scale <= 1 or not 0 < args.target_duration < float('inf'):
        parser.error('time-scale must be in (0, 1]; target-duration must be finite and positive')
    if args.hard and (args.source_episode or args.batch_sources):
        parser.error('Hard collection plans motions in the generated scene')
    if args.source_episode:
        args.source_episode = args.source_episode.resolve()
        source_result = _public_loads((args.source_episode / 'result.json').read_text())
        if source_result.get('success') is not True or source_result.get('seed') != args.seed:
            parser.error('Source must be a successful episode with the requested seed')
    try:
        from core.common.gpu_identity import resolve_gpu_selection
        selection = resolve_gpu_selection(args.gpu)
        visibility = selection['cuda_visible_devices']
        environment = os.environ.copy()
        environment['CUDA_VISIBLE_DEVICES'] = visibility
        environment['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        openmp = sorted((Path(sys.prefix) / 'lib').glob('python*/site-packages/torch/lib/libgomp*.so*'))
        if openmp and str(openmp[0]) not in environment.get('LD_PRELOAD', '').split(':'):
            environment['LD_PRELOAD'] = str(openmp[0]) + (':' + environment['LD_PRELOAD'] if environment.get('LD_PRELOAD') else '')
        if any((os.environ.get(key) != environment.get(key) for key in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'LD_PRELOAD'))):
            os.execve(sys.executable, [sys.executable, *sys.argv], environment)
    except Exception:
        traceback.print_exc()
        print('[T20 FATAL STARTUP] GPU identity resolution failed; stopping batch', flush=True)
        return 78
    args.output_dir = (args.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL020_press_button_sequence/expert')) / f"episode_seed_{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}").resolve()
    if args.output_dir.exists():
        parser.error(f'Output directory already exists: {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    result = {'success': False, 'seed': args.seed, 'layout_seed': args.seed, 'physical_gpu': args.gpu, 'planner_backend': 'curobo', 'expert_implementation': 't20_native_four_color_sequence_curobo_v1', 'failure_reasons': [], 'steps_completed': 0, 'video_frames': 0}
    result['dataset_split'] = 'hard' if args.hard else 'clean'
    app = episode = None
    overlay = None
    stage = 'gpu_preflight'
    fatal_startup = False
    try:
        from core.common.official_launch import launch_official_app
        result['gpu_selection'] = selection
        print('[T20 GPU CONFIG] ' + json.dumps(selection), flush=True)
        args.gpu = selection['cuda_gpu']
        import torch
        if not torch.cuda.is_available() or args.gpu >= torch.cuda.device_count():
            raise RuntimeError(f'Requested GPU is unavailable to PyTorch: logical={args.gpu}, device_count={torch.cuda.device_count()}')
        torch.cuda.set_device(args.gpu)
        torch.ones(1, device=f'cuda:{args.gpu}').sum().item()
        torch.cuda.synchronize(args.gpu)
        result['pytorch_preflight'] = {'version': torch.__version__, 'cuda': torch.version.cuda, 'device_name': torch.cuda.get_device_name(args.gpu), 'passed': True}
        print('[T20 PYTORCH PREFLIGHT] ' + json.dumps(result['pytorch_preflight']), flush=True)
        from tasks.ICL020_press_button_sequence.collection_tools.expert.scene import REPO, T20Episode, install_task_asset_overlay
        overlay = install_task_asset_overlay()
        result['task_local_asset_registration'] = 'temporary ROBODOJO_ASSET_ROOT overlay for local SpringButton indices 4 and 5'
        stage = 'isaac_startup'
        render_sync_settings = {'/physics/updateToUsd': True, '/physics/fabricUpdateTransformations': True, '/physics/fabricUpdateJointStates': True}
        result['render_sync_settings'] = render_sync_settings
        kit_overrides = ' '.join((f'--{key}={str(value).lower()}' for (key, value) in render_sync_settings.items()))
        app = launch_official_app(REPO, selection['physical_gpu'], isolate_cuda=args.isolate_gpu, gpu_selection=selection, extra_kit_args=kit_overrides)
        stage = 'episode_setup'
        if args.batch_sources:
            from tasks.ICL020_press_button_sequence.collection_tools.expert.batch_replay import run_batch
            stage = 'episode_execution'
            run_batch(args, app, result)
        else:
            episode = T20Episode(args, app, result)
            stage = 'episode_execution'
            episode.run()
    except BaseException as exc:
        fatal_startup = stage != 'episode_execution' or 'CUDA out of memory' in str(exc)
        result['failure_stage'] = stage
        result['fatal_startup'] = fatal_startup
        result['success'] = False
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if episode is not None:
            result['steps_completed'] = episode.step_count
            result['video_frames'] = episode.frame_count
            try:
                episode.close()
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append(f'Episode cleanup failed: {exc}')
        if args.hard and result['success']:
            try:
                validate_episode(args.output_dir, result, 'ICL020_press_button_sequence',
                                 args.hard_episode_index, args.hard_batch_seed)
            except (ValueError, OSError) as exc:
                result.update(success=False, expert_data_eligible=False)
                result['failure_reasons'].append('Hard scene validation failed: ' + str(exc))
        if overlay is not None:
            shutil.rmtree(overlay, ignore_errors=True)
        persist_result(result, args.output_dir)
        print('[T20 RESULT] ' + json.dumps({'success': result['success'], 'seed': args.seed, 'layout_seed': result.get('layout_seed'), 'output': str(args.output_dir), 'failure_reasons': result['failure_reasons']}), flush=True)
        exit_code = 78 if fatal_startup else 0 if result['success'] else 1
        if args.hard and app is not None:
            # The recording is finalized. Match the other isolated native
            # collectors and release Kit with the worker process.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)
        if app is not None:
            try:
                app.close(wait_for_replicator=False)
            except SystemExit:
                pass
            except Exception as exc:
                result['failure_reasons'].append(f'Isaac Sim shutdown failed: {exc}')
                persist_result(result, args.output_dir)
    return exit_code
if __name__ == '__main__':
    raise SystemExit(main())
