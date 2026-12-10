"""Isolated ICL062 official-scene worker; every route is planned with cuRobo."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from datetime import datetime
import json
import os
import hashlib
import shutil
from pathlib import Path
import sys
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, required=True, help='Physical nvidia-smi index')
    parser.add_argument('--robodojo-root', type=Path, default=Path(_public_path('${ROBODOJO_ROOT}')))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int, default=62000)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--layout-episode', type=int, choices=range(75))
    source.add_argument('--layout-file', type=Path)
    source.add_argument('--synthetic-layout', action='store_true', help='Explicit legacy diagnostic layout')
    parser.add_argument('--hard-layout-adjustments', type=Path, help='Audited XY bowl offsets; default limit 30 mm, explicit file limit up to 120 mm')
    parser.add_argument('--allow-layout-review', action='store_true', help='Allow flagged measured layouts after inspecting their observations')
    parser.add_argument('--motion-profile', choices=('fast', 'conservative'), default='fast')
    parser.add_argument('--recovery-mode', action='store_true', help='Use clearance-aware stack order and gentler release for failed layouts')
    parser.add_argument('--reverse-stack-order', action='store_true', help='Try the other bowl first during recovery')
    parser.add_argument('--preferred-rim-angle', type=int, choices=(-135, -90, -45, 0, 45, 90, 135, 180))
    parser.add_argument('--rim-angle-arm0', type=int, choices=(-135, -90, -45, 0, 45, 90, 135, 180), help='Preferred left-arm rim angle; overrides the shared preference')
    parser.add_argument('--rim-angle-arm1', type=int, choices=(-135, -90, -45, 0, 45, 90, 135, 180), help='Preferred right-arm rim angle; overrides the shared preference')
    parser.add_argument('--joint-speed', type=float)
    parser.add_argument('--ee-speed', type=float)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--scene-check', action='store_true', help='Five-camera/Parquet scene smoke; not expert data')
    mode.add_argument('--stack-check', action='store_true', help='Gravity nesting diagnostic; not robot expert data')
    mode.add_argument('--planning-check', action='store_true', help='cuRobo approach + rim contact preflight')
    from tasks.ICL062_stack_bowls.collection_tools.expert.hard import add_arguments
    add_arguments(parser)
    args = parser.parse_args()
    if args.hard:
        if args.hard_episode_index is None or not 0 <= args.hard_episode_index < 75 or args.hard_batch_seed < 0:
            parser.error('--hard requires --hard-episode-index 0..74 and nonnegative --hard-batch-seed')
        if args.layout_episode is not None or args.layout_file is not None or args.synthetic_layout or args.stack_check:
            parser.error('Hard slots select their own train/eval source; layout overrides and stack-check are incompatible')
    elif args.hard_episode_index is not None:
        parser.error('--hard-episode-index requires --hard')
    if args.hard_layout_adjustments is not None and (not args.hard):
        parser.error('--hard-layout-adjustments requires --hard')
    from tasks.ICL062_stack_bowls.collection_tools.expert.timing import DEFAULT_LIMITS
    defaults = DEFAULT_LIMITS[args.motion_profile]
    args.joint_speed = defaults[0] if args.joint_speed is None else args.joint_speed
    args.ee_speed = defaults[1] if args.ee_speed is None else args.ee_speed
    if args.render_gpu < 0 or not 0 <= args.seed < 2 ** 32 or (not 0 < args.joint_speed <= 1.5) or (not 0 < args.ee_speed <= 0.3):
        parser.error('Invalid GPU, uint32 seed or motion limit')
    args.output_dir = (args.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL062_stack_bowls/expert')) / datetime.now().strftime('episode_%Y%m%d_%H%M%S_%f')).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source_files = {}
    for source in sorted((ROOT / 'collection_tools').rglob('*.py')):
        relative = source.relative_to(ROOT)
        target = args.output_dir / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_files[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    result = dict(task='ICL062_stack_bowls', success=False, failure_reasons=[], events=[], seed=args.seed, success_contract_version='icl062_physical_rim_pinch_stable_stack_v2', dataset_schema_version='shared_five_camera_three_trajectory_depth_parquet_v1', task_source_sha256=source_files)
    result['dataset_split'] = 'hard' if args.hard else 'clean'
    app = episode = None
    try:
        from tasks.ICL062_stack_bowls.collection_tools.expert.scene import prepare_episode
        if args.hard:
            from tasks.ICL062_stack_bowls.collection_tools.expert import hard
            hard.ensure_batch_plan(args.output_dir, args.hard_batch_seed, layout_adjustments=args.hard_layout_adjustments)
            (layout, metadata) = hard.prepare_episode(args.robodojo_root, args.seed, args.output_dir, index=args.hard_episode_index, batch_seed=args.hard_batch_seed, layout_adjustments=args.hard_layout_adjustments)
        else:
            (layout, metadata) = prepare_episode(args.robodojo_root, args.seed, args.output_dir, stack_check=args.stack_check, layout_episode=args.layout_episode or 0, layout_file=args.layout_file, synthetic_layout=args.synthetic_layout, allow_layout_review=args.allow_layout_review)
        result['scene_metadata'] = metadata
        if args.prepare_only:
            result.update(preparation_passed=True, expert_collection_skipped=True)
        else:
            from core.common.gpu_identity import resolve_gpu_selection
            from core.common.official_launch import launch_official_app
            selection = resolve_gpu_selection(args.render_gpu, graphics_order='kit_pci')
            result['gpu_selection'] = selection
            app = launch_official_app(args.robodojo_root, args.render_gpu, gpu_selection=selection, isolate_cuda=True)
            args.render_gpu = selection['cuda_gpu']
            from tasks.ICL062_stack_bowls.collection_tools.expert.runtime import Episode
            episode = Episode(args, app, result, layout, metadata)
            episode.run()
    except BaseException as exc:
        result.update(success=False, traceback=traceback.format_exc())
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if episode is not None:
            result.update(steps_completed=episode.step_count, video_frames=episode.frame_count)
            try:
                episode.close()
            except Exception as exc:
                result.update(success=False)
                result['failure_reasons'].append('Recording/cleanup failed: ' + str(exc))
        if args.hard and (not args.prepare_only):
            from tasks.ICL062_stack_bowls.collection_tools.expert.policy import duration_check
            result['duration_validation'] = duration_check(result)
            if result['success'] and (not result['duration_validation']['passed']):
                result['failure_reasons'].append('Hard data duration exceeds clean fast 24-second standard')
        result['expert_data_eligible'] = bool(result['success'] and (not result['failure_reasons']) and result.get('dataset_validation', {}).get('passed') and result.get('trajectory_quality', {}).get('passed') and (not result.get('expert_collection_skipped')))
        if args.hard:
            from tasks.ICL062_stack_bowls.collection_tools.expert.hard import acceptance
            result['hard_acceptance_passed'] = acceptance({**result, 'worker_passed': not result['failure_reasons']}, args.hard_episode_index, args.hard_batch_seed)
            result['expert_data_eligible'] = bool(result['expert_data_eligible'] and result['hard_acceptance_passed'])
        passed = bool(result.get('expert_data_eligible') or result.get('preparation_passed') or ((result.get('diagnostic_passed') or result.get('planning_check_passed')) and result.get('dataset_validation', {}).get('passed')))
        passed = passed and (not result['failure_reasons'])
        result['worker_passed'] = passed
        (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print('[ICL062 RESULT] ' + json.dumps(dict(passed=passed, success=result['success'], output=str(args.output_dir), failure_reasons=result['failure_reasons'])), flush=True)
    if app is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if passed else 1)
    return 0 if passed else 1
if __name__ == '__main__':
    raise SystemExit(main())
