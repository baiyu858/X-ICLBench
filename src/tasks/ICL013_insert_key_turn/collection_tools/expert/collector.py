"""Run one T13 insert_key_turn simplified-padlock episode with cuRobo."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import sys
import traceback
PACKAGE = Path(__file__).resolve().parents[2]
ROBODOJO = PACKAGE.parents[1]
WORKSPACE = ROBODOJO.parents[3]
sys.path.insert(0, str(ROBODOJO))

def run_episode_with_app(args, app, selection):
    from .runtime_health import atomic_json
    from .dataset import SCHEMA_VERSION, CAMERAS, TABLES, validate_dataset
    result = {'task_id': 'ICL013', 'task': 'insert_key_turn', 'seed': args.seed, 'success': False, 'failure_reasons': [], 'environment': 'official', 'planner_backend': 'curobo', 'physical_gpu': selection['physical_gpu'], 'gpu_selection': selection, 'video_fps': 30, 'dataset_schema_version': SCHEMA_VERSION, 'dataset_complete': False, 'execution_profile': getattr(args, 'execution_profile', 'standard')}
    if getattr(args, 'hard', False):
        result.update(dataset_split='hard', hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed)
    episode = None
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        atomic_json(args.output_dir / 'lifecycle.json', dict(state='initializing', pid=os.getpid()))
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('T13 cuRobo collection requires CUDA')
        torch.cuda.set_device(args.curobo_gpu)
        from tasks.ICL013_insert_key_turn.collection_tools.expert.scene import Episode
        episode = Episode(args.robodojo_root, app, args, result)
        episode.run()
    except Exception as exc:
        result['success'] = False
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if episode is not None:
            result['steps_completed'] = episode.step_count
            result['video_frames'] = episode.frame_count
            from core.common.fast30 import enabled, finalize
            if enabled(args):
                finalize(result, episode)
            atomic_json(args.output_dir / 'result.json', {**result, 'success': False, 'lifecycle': 'finalizing'})
            atomic_json(args.output_dir / 'lifecycle.json', dict(state='finalizing', pid=os.getpid()))
            try:
                episode.close()
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append(f'Capture/environment cleanup failed: {exc}')
            if args.record_video and episode.recorder is not None:
                try:
                    report = validate_dataset(args.output_dir, result)
                    result['dataset_validation'] = report
                    result['camera_validation'] = report['camera_validation']
                    result['dataset_complete'] = True
                except Exception as exc:
                    result['success'] = False
                    result['failure_reasons'].append(f'Five-camera / Parquet validation: {exc}')
        result['dataset_files'] = ['source_layout.json', 'runtime_layout.json', 'key_stand.json', 'key_stand.usda', 'padlock_scene.usda', 'trajectory.jsonl', 'result.json']
        if getattr(args, 'adapt_workspace', False):
            result['dataset_files'] += ['workspace_search.json', 'workspace_adaptation.json']
        if result.get('human_correspondence'):
            result['dataset_files'] += ['human_correspondence.json', 'human_reference.png']
        if result.get('camera_videos'):
            result['dataset_files'] += list(CAMERAS.values()) + ['video_frames.jsonl', 'camera_pose.jsonl', 'modalities.json'] + [name + '.parquet' for name in TABLES]
        if getattr(args, 'hard', False):
            result['dataset_files'] += ['hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json', 'hard_placement_preflight.json']
            if result.get('hard_scene', {}).get('table', {}).get('texture_file'):
                result['dataset_files'].append(result['hard_scene']['table']['texture_file'])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result['lifecycle'] = 'completed'
        atomic_json(args.output_dir / 'result.json', result)
        atomic_json(args.output_dir / 'lifecycle.json', dict(state='completed', pid=os.getpid(), success=result['success']))
        print('[T13 RESULT] ' + json.dumps({'success': result['success'], 'preflight_only': result.get('preflight_only', False), 'preflight_passed': result.get('preflight_passed', False), 'output': str(args.output_dir), 'failure_reasons': result['failure_reasons']}), flush=True)
    diagnostic_passed = bool(result.get('preflight_only') and result.get('preflight_passed') and (not result['failure_reasons']))
    return (0 if result['success'] or diagnostic_passed else 1, result)

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, required=True, help='Physical GPU index')
    parser.add_argument('--isolate-gpu', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--layout-source', choices=['official', 'generated'], default='generated')
    parser.add_argument('--layout-episode', type=int, help='Exact human session ID0..99;095 is missing and cannot be substituted')
    parser.add_argument('--adapt-workspace', action='store_true', help='Search bounded pair transforms with grasp/lift IK screening')
    parser.add_argument('--preflight-only', action='store_true', help='Diagnostic: validate full route and render materials without executing or accepting a sample')
    parser.add_argument('--preflight-timeout', type=float, default=300.0, help='Complete pickup planning budget in wall seconds; excludes scene/camera startup')
    parser.add_argument('--execution-profile', choices=('standard', 'fast30'), default='standard', help='fast30 enforces real recorded motion and video <=30 seconds')
    parser.add_argument('--motion-time-scale', type=float, default=0.6, help='Transit duration multiplier [0.4,1]; contact phases retain original speed')
    parser.add_argument('--workspace-rank', type=int, default=0, help='CPU-feasible transform rank, ordered by deviation from human layout')
    parser.add_argument('--replan-success-source', type=Path, help='Replan using the exact saved successful layout')
    parser.add_argument('--replay-success', type=Path, help='Replay a same-human mechanically successful trajectory before fresh cleanup')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--robodojo-root', type=Path, default=WORKSPACE / 'RoboDojo')
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument('--record-video', dest='record_video', action='store_true')
    recording.add_argument('--no-record-video', dest='record_video', action='store_false')
    parser.set_defaults(record_video=True)
    parser.add_argument('--audit-only', action='store_true', help='Deprecated compatibility flag; failed episodes still return nonzero')
    parser.add_argument('--keep-debug', action='store_true')
    parser.add_argument('--hard', action='store_true', help='Enable the shared 75-slot Hard scene policy')
    parser.add_argument('--hard-episode-index', type=int, help='Stable accepted Hard slot 0..74')
    parser.add_argument('--hard-batch-seed', type=int, default=0, help='Frozen Hard batch lighting seed')
    return parser

def main(argv=None):
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.preflight_timeout <= 0:
        parser.error('--preflight-timeout must be positive')
    if not 0.4 <= args.motion_time_scale <= 1.0:
        parser.error('--motion-time-scale must be in [0.4,1]')
    if args.workspace_rank < 0 or (args.adapt_workspace and args.layout_source not in ('human', 'generated')):
        parser.error('Workspace adaptation requires generated layouts and a nonnegative rank')
    if args.render_gpu < 0 or (args.seed is not None and (not 0 <= args.seed < 2 ** 32)):
        parser.error('GPU must be nonnegative and seed must be in [0, 2**32-1]')
    if args.hard:
        if args.hard_episode_index is None or not 0 <= args.hard_episode_index < 75:
            parser.error('--hard requires --hard-episode-index in 0..74')
        if args.hard_batch_seed < 0:
            parser.error('--hard-batch-seed must be nonnegative')
        if args.replay_success or args.replan_success_source or args.preflight_only:
            parser.error('--hard cannot be combined with replay or preflight-only modes')
        if not args.record_video:
            parser.error('--hard requires five-camera recording for Hard dataset validation')
        from .hard import config_for_slot, ensure_batch_plan
        from core.common.hard_lighting import hard_lighting_assignment
        try:
            config_for_slot(args.hard_episode_index)
            hard_lighting_assignment(args.hard_episode_index, args.hard_batch_seed)
        except (ValueError, OSError, TypeError) as exc:
            parser.error(str(exc))
    elif args.hard_episode_index is not None or args.hard_batch_seed:
        parser.error('Hard slot options require --hard')
    from core.common.asset_paths import asset_root
    if not (asset_root(args.robodojo_root) / 'Robots/x5/ARX.usd').is_file():
        parser.error('--robodojo-root does not contain the shared X5 assets')
    args.seed = secrets.randbits(32) if args.seed is None else args.seed
    if args.layout_source in ('official', 'generated') and args.layout_episode is not None:
        parser.error('Use --seed instead of --layout-episode')
    args.curobo_gpu = args.render_gpu
    args.output_dir = (args.output_dir or PACKAGE / ('reports/insert_key_turn_bimanual_human_v4' if args.layout_source == 'human' else 'reports/insert_key_turn_bimanual_official_v4') / ('episode_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    if args.hard:
        try:
            ensure_batch_plan(args.output_dir.parent, args.hard_batch_seed)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    result = {'task_id': 'ICL013', 'task': 'insert_key_turn', 'seed': args.seed, 'success': False, 'failure_reasons': [], 'environment': 'official', 'planner_backend': 'curobo'}
    app = None
    try:
        from core.common.official_launch import prepare_cuda_launch, launch_official_app
        from core.common.gpu_identity import resolve_gpu_selection
        from .runtime_health import probe_cuda
        from .runtime_health import resolve_task_gpu
        selection = resolve_task_gpu(args.render_gpu) if args.isolate_gpu else prepare_cuda_launch(args.render_gpu, isolate_cuda=False)
        if args.isolate_gpu:
            selection['graphics_gpu'] = args.render_gpu
        preflight = probe_cuda(selection if args.isolate_gpu else dict(selection, cuda_visible_devices=str(args.render_gpu)))
        if not preflight['healthy']:
            result.update(failure_stage='infrastructure', cuda_preflight=preflight)
            raise RuntimeError('T13 cuRobo collection requires CUDA: allocation/kernel preflight failed')
        args.curobo_gpu = selection['cuda_gpu']
        app = launch_official_app(args.robodojo_root, args.render_gpu, isolate_cuda=args.isolate_gpu, gpu_selection=selection if args.isolate_gpu else None)
        native_close = app.close

        def audited_close(*close_args, **close_kwargs):
            result_path = args.output_dir / 'result.json'
            committed = result_path.exists() and _public_loads(result_path.read_text()).get('lifecycle') == 'completed'
            if not committed:
                from .runtime_health import atomic_json
                args.output_dir.mkdir(parents=True, exist_ok=True)
                atomic_json(args.output_dir / 'early_app_close.json', dict(stack=traceback.format_stack(), active_exception=traceback.format_exc()))
            return native_close(*close_args, **close_kwargs)
        app.close = audited_close
        (code, result) = run_episode_with_app(args, app, selection)
    except Exception as exc:
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if not (args.output_dir / 'result.json').exists():
            args.output_dir.mkdir(parents=True, exist_ok=True)
            from .runtime_health import atomic_json
            result.update(lifecycle='completed', failure_stage=result.get('failure_stage', 'infrastructure'))
            atomic_json(args.output_dir / 'result.json', result)
        if app is not None:
            app.close(wait_for_replicator=False)
    return 0 if result.get('success') or (result.get('preflight_only') and result.get('preflight_passed') and (not result['failure_reasons'])) else 1
if __name__ == '__main__':
    raise SystemExit(main())
