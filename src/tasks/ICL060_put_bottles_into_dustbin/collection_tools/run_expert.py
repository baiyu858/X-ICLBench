"""ICL060 two-bottle cuRobo expert with five-camera Parquet recording."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
import time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ.setdefault('OMP_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')

def json_default(value):
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Unsupported report value: {type(value).__name__}')

def validate_hard_recording(args, result):
    if not args.hard or not result['success']:
        return
    if args.control_check:
        result['video_duration_validation'] = dict(skipped=True, reason='control_check_has_no_video_recording')
        return
    from tasks.ICL060_put_bottles_into_dustbin.collection_tools.hard_video_limit import validate_video_limit
    result['video_duration_validation'] = validate_video_limit(args.output_dir, result.get('video_frames'), args.max_video_seconds)

def validated_initial_scene_diagnostic(args, result):
    """Scene-only diagnostics need actual native gates, and never become expert data."""
    if not (getattr(args, 'control_check', False) and getattr(args, 'scene_check', False)):
        return False
    gates = ('native_scene_admission', 'clean_task_metric_size_audit', 'initial_settling', 'dynamic_clutter_settling', 'dynamic_clutter_visual_acceptance', 'initial_clearance_after_settling')
    return all((result.get(key, {}).get('passed') is True for key in gates))

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, required=True)
    parser.add_argument('--robodojo-root', type=Path, default=Path(_public_path('${ROBODOJO_ROOT}')))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int, default=60000)
    parser.add_argument('--layout-file', type=Path)
    parser.add_argument('--hard', action='store_true', help='Hard: seeded train and eval scenes')
    parser.add_argument('--layout-index', type=int, choices=range(75), default=0, help='Stable Hard output slot')
    parser.add_argument('--hard-batch-seed', type=int, default=42)
    parser.add_argument('--max-video-seconds', type=float, default=40.0, help='Hard recording limit; attempts exceeding it are rejected')
    parser.add_argument('--transfer-mode', choices=('direct', 'legacy'), default='direct')
    parser.add_argument('--motion-profile', choices=('fast', 'conservative'), default='fast')
    parser.add_argument('--joint-speed', type=float)
    parser.add_argument('--ee-speed', type=float)
    parser.add_argument('--scene-check', action='store_true')
    parser.add_argument('--planning-check', action='store_true')
    parser.add_argument('--control-check', action='store_true', help='Physical control diagnostic without videos; never eligible expert data')
    parser.add_argument('--quality-validation', action='store_true', help='Five-camera quality pilot; always excluded from expert publication')
    parser.add_argument('--pregrasp-check', choices=('bottle0', 'bottle1', 'both'))
    parser.add_argument('--pickup-check', choices=('bottle0', 'bottle1'))
    parser.add_argument('--grasp-profile', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--grasp-hints-file', type=Path, help='Optional candidate-name ordering; every route is replanned and fully checked')
    parser.add_argument('--max-wall-seconds', type=float, default=1800.0)
    parser.add_argument('--search-seconds', type=float, default=600.0)
    parser.add_argument('--placement-seconds', type=float, default=40.0)
    args = parser.parse_args(argv)
    args.preferred_grasps = {}
    if args.grasp_hints_file:
        try:
            hints = _public_loads(args.grasp_hints_file.read_text())
            if not isinstance(hints, dict) or any((k not in ('bottle0', 'bottle1') or not isinstance(v, list) or any((not isinstance(n, str) for n in v)) for (k, v) in hints.items())):
                raise ValueError('Expected bottle0/bottle1 mapped to candidate-name lists')
            args.preferred_grasps = hints
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    args.started_monotonic = time.monotonic()
    if not (60 <= args.max_wall_seconds <= 1800 and 1 <= args.search_seconds <= 600 and (1 <= args.placement_seconds <= args.search_seconds)):
        parser.error('Expected wall budget 60..1800s, search 1..600s, placement <= search')
    defaults = {'fast': (2.0, 0.35), 'conservative': (1.0, 0.2)}[args.motion_profile]
    args.joint_speed = defaults[0] if args.joint_speed is None else args.joint_speed
    args.ee_speed = defaults[1] if args.ee_speed is None else args.ee_speed
    if args.render_gpu < 0 or not 0 <= args.seed < 2 ** 32 or args.hard_batch_seed < 0 or (not 0 < args.max_video_seconds <= 40) or (not 0 < args.joint_speed <= 2.0) or (not 0 < args.ee_speed <= 0.35):
        parser.error('Invalid GPU, seed or motion speed')
    args.output_dir = (args.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL060_put_bottles_into_dustbin/expert')) / datetime.now().strftime('episode_%Y%m%d_%H%M%S_%f')).resolve()
    return args

def main():
    args = parse_args()
    quality_hold = Path(_public_path('${XICLBENCH_TASK_PACKAGES}/ICL060_put_bottles_into_dustbin/QUALITY_HOLD.json')).exists()
    if args.hard and quality_hold and (not (args.control_check or args.quality_validation)):
        raise RuntimeError('ICL060 Hard quality hold: collection/publication require review; only control diagnostics or nonpublishable quality pilots are allowed')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source_files = {}
    for source in sorted((ROOT / 'collection_tools').rglob('*.py')):
        relative = source.relative_to(ROOT)
        target = args.output_dir / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_files[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    result = dict(task='ICL060_put_bottles_into_dustbin', success=False, failure_reasons=[], events=[], seed=args.seed, grasp_profile=args.grasp_profile, success_contract_version='icl060_two_bottle_physical_bin_v1', dataset_schema_version='shared_five_camera_three_trajectory_depth_parquet_v1', task_source_sha256=source_files, time_budgets_s=dict(wall=args.max_wall_seconds, search=args.search_seconds, placement=args.placement_seconds))
    if quality_hold:
        result['quality_hold_diagnostic'] = bool(args.control_check or args.quality_validation)
    result['quality_validation_only'] = args.quality_validation
    if args.preferred_grasps:
        result['grasp_search_hints'] = args.preferred_grasps
    if args.hard:
        result.update(max_video_seconds=args.max_video_seconds, motion_policy='clean_direct_first_then_explicit_handover_v1')
    app = episode = None

    def checkpoint(stage):
        result['last_stage'] = stage
        result.setdefault('expert_data_eligible', False)
        path = args.output_dir / 'result.json'
        temporary = path.with_suffix('.json.tmp')
        with temporary.open('w') as stream:
            json.dump(result, stream, indent=2, default=json_default)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    checkpoint('preparing_scene')
    try:
        from tasks.ICL060_put_bottles_into_dustbin.collection_tools.expert.scene import prepare_episode
        if args.hard:
            from tasks.ICL060_put_bottles_into_dustbin.collection_tools.hard_collection_policy import prepare_episode as prepare_hard
            (layout, metadata) = prepare_hard(args.layout_index, args.hard_batch_seed, args.seed, args.output_dir, args.layout_file)
            result.update(hard=True, layout_index=args.layout_index, hard_batch_seed=args.hard_batch_seed)
        else:
            (layout, metadata) = prepare_episode(args.robodojo_root, args.seed, args.output_dir, layout_file=args.layout_file)
        result['scene_metadata'] = metadata
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import launch_official_app
        selection = resolve_gpu_selection(args.render_gpu, graphics_order='kit_pci')
        result['gpu_selection'] = selection
        checkpoint('launching_app')
        app = launch_official_app(args.robodojo_root, args.render_gpu, gpu_selection=selection, isolate_cuda=True, extra_kit_args='--/validate/p2p/enabled=false')
        from tasks.ICL060_put_bottles_into_dustbin.collection_tools.startup_diagnostics import install
        install(app, args.output_dir)
        checkpoint('initializing_episode')
        args.render_gpu = selection['cuda_gpu']
        if args.hard:
            from tasks.ICL060_put_bottles_into_dustbin.collection_tools.expert.runtime_hard import Episode
        else:
            from tasks.ICL060_put_bottles_into_dustbin.collection_tools.expert.runtime import Episode
        episode = Episode(args, app, result, layout, metadata)
        checkpoint('executing_episode')
        episode.run()
    except BaseException as exc:
        result.update(success=False, traceback=traceback.format_exc())
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
        checkpoint('failed')
    finally:
        if episode is not None:
            result.update(steps_completed=episode.step_count, video_frames=episode.frame_count)
            try:
                episode.close()
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append('Recording/cleanup failed: ' + str(exc))
        if args.hard and result['success']:
            try:
                validate_hard_recording(args, result)
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append('Hard video duration validation failed: ' + str(exc))
        result['expert_data_eligible'] = bool(result['success'] and result.get('dataset_validation', {}).get('passed') and result.get('trajectory_quality', {}).get('passed') and (not result.get('expert_collection_skipped')) and (not quality_hold) and (not args.quality_validation))
        result['quality_validation_passed'] = bool(args.quality_validation and result['success'] and result.get('dataset_validation', {}).get('passed') and result.get('trajectory_quality', {}).get('passed') and result.get('video_duration_validation', {}).get('passed') and (not result['failure_reasons']))
        passed = bool(validated_initial_scene_diagnostic(args, result) or result['expert_data_eligible'] or result['quality_validation_passed'] or (args.control_check and result.get('control_check_passed') and result.get('trajectory_quality', {}).get('passed')) or (result.get('diagnostic_passed') and result.get('dataset_validation', {}).get('passed')) or (result.get('planning_check_passed') and result.get('dataset_validation', {}).get('passed')) or (result.get('pickup_check_passed') and result.get('dataset_validation', {}).get('passed')))
        passed = passed and (not result['failure_reasons'])
        result['worker_passed'] = passed
        result['last_stage'] = 'completed' if passed else 'failed'
        (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2, default=json_default) + '\n')
        print('[ICL060 RESULT] ' + json.dumps(dict(passed=passed, success=result['success'], output=str(args.output_dir), failure_reasons=result['failure_reasons'])), flush=True)
    if app is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if passed else 1)
    return 0 if passed else 1
if __name__ == '__main__':
    raise SystemExit(main())
