"""Run one T02 hanging attempt with shared X5 control and synchronized capture."""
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
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))

def run_episode_with_app(args, app, result=None):
    """Run and close one task environment while leaving the Isaac Sim app alive."""
    result = result or {'success': False, 'seed': args.seed, 'events': [], 'failure_reasons': [], 'physical_gpu': getattr(args, 'physical_gpu', args.render_gpu), 'physics_dt_s': 1 / 240, 'video_fps': 30, 'object_pose_commands_after_reset': 0, 'grasp_attachment_constraints': 0, 'layout_resampled': False, 'expert_implementation': 't02_native_curobo_verified_pick_online_hook_v2', 'planner_backend': args.planner}
    episode = None
    result['execution_profile'] = dict(motion_speed=getattr(args, 'motion_speed', 1.0), task_time_limit_s=getattr(args, 'task_time_limit_s', None), video_fps=30, contact_timing_unchanged=True, video_time_warp=False)
    try:
        if args.environment == 'official':
            from t02_native_execution import NativeHangingEpisode
            episode = NativeHangingEpisode(args, app, result)
        if args.scene_only:
            episode.preview()
        else:
            episode.run()
        if not args.audit_only and episode.frame_count == 0:
            raise RuntimeError('Expert attempt produced no recorded frames')
    except Exception as exc:
        result['success'] = False
        result['preview_success'] = False
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        result.setdefault('failure_tracebacks', []).append(traceback.format_exc())
        traceback.print_exc()
    finally:
        if episode is not None:
            (result['steps_completed'], result['video_frames']) = (episode.step_count, episode.frame_count)
            try:
                episode.close()
            except Exception as exc:
                result['success'] = False
                result['preview_success'] = False
                result['failure_reasons'].append('Capture cleanup failed: ' + str(exc))
            recorder = getattr(episode, 'recorder', None)
            if recorder is not None and hasattr(recorder, 'frame_count'):
                episode.frame_count = int(recorder.frame_count)
                result['video_frames'] = episode.frame_count
            camera_videos = getattr(recorder, 'camera_videos', None)
            result['camera_videos'] = {name: dict(item) for (name, item) in (camera_videos or {}).items()}
            from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES
            expected_files = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
            for (name, filename) in expected_files.items():
                result['camera_videos'].setdefault(name, {})
                result['camera_videos'][name]['file'] = filename
                result['camera_videos'][name]['frames'] = episode.frame_count
            if (result['success'] or result.get('preview_success')) and args.environment == 'official':
                from core.common.multi_camera_capture import validate_camera_videos
                try:
                    result['camera_validation'] = validate_camera_videos(args.output_dir, result, episode.frame_count, include_third_person=True)
                except Exception as exc:
                    result['success'] = False
                    result['preview_success'] = False
                    result['failure_reasons'].append(f'Five-camera validation: {exc}')
                if result['success']:
                    expected = episode.frame_count
                    depth = result.get('camera_depth', {})
                    depth_path = args.output_dir / 'depth.parquet'
                    try:
                        import pyarrow.parquet as pq
                        depth_rows = pq.read_table(depth_path, columns=['cam_name', 'frame_idx', 'depth_data']).to_pylist()
                    except Exception:
                        depth_rows = []
                    for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist', 'cam_left_front', 'cam_right_front'):
                        item = depth.get(name, {})
                        rows = [row for row in depth_rows if row.get('cam_name') == name]
                        if item.get('frames') != expected or len(rows) != expected or (not depth_path.is_file()) or (depth_path.stat().st_size == 0):
                            result['success'] = False
                            result['failure_reasons'].append(f"Depth validation: {name} has {item.get('frames')} frames; expected {expected}")
                            break
        result['environment'] = args.environment
        result['dataset_schema_version'] = 't02_native_five_camera_depth_cartesian_v3'
        result['dataset_files'] = ['trajectory.jsonl', 'joint_states.jsonl', 'ee_pose.jsonl', 'ee_delta.jsonl', 'joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet', 'scene_metadata.json', 'expert_plan.json', 'result.json']
        result['lerobot_features'] = {'observation.state.joint_positions': {'file': 'joint_states.jsonl', 'dtype': 'float32', 'axis': 'robots[].positions'}, 'observation.state.ee_pose_world': {'file': 'ee_pose.jsonl', 'dtype': 'float32', 'shape': [7], 'layout': 'xyz_wxyz'}, 'observation.state.ee_delta_world': {'file': 'ee_delta.jsonl', 'dtype': 'float32', 'shape': [6], 'layout': 'xyz_rotvec'}, 'observation.depth': {'file': 'depth.parquet', 'dtype': 'uint16', 'unit': 'millimetre', 'scale_m': 0.001}}
        meta_dir = args.output_dir / 'meta'
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / 'info.json').write_text(json.dumps({'codebase_version': 'lerobot-v2-compatible-t02', 'fps': 30, 'features': result['lerobot_features'], 'episode_index': result.get('episode_index'), 'success': bool(result.get('success'))}, indent=2) + '\n')
        result['dataset_files'].append('meta/info.json')
        for name in ('curobo_nominal_paths.jsonl', 'curobo_planner_calls.jsonl', 'curobo_scene_snapshots.jsonl'):
            if (args.output_dir / name).is_file():
                result['dataset_files'].append(name)
        if result.get('camera_videos'):
            result['dataset_files'] += ['video.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4', 'video_left_front.mp4', 'video_right_front.mp4', 'video_frames.jsonl', 'source_layout.json', 'official_scene.json']
        result['dataset_files'] += ['depth.parquet']
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
        print('[T02 RESULT] ' + json.dumps({'success': result['success'], 'preview_success': result.get('preview_success', False), 'audit_passed': result.get('audit_passed', False), 'output': str(args.output_dir), 'failure_reasons': result['failure_reasons']}), flush=True)
    code = 0 if result['success'] or result.get('preview_success') or (args.audit_only and result.get('audit_passed')) else 1
    return (code, result)

def parse_episode_args(argv=None):
    from core.common.asset_paths import asset_root
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, required=True)
    parser.add_argument('--task-time-limit-s', type=float, default=None, help='Maximum whole-episode simulated seconds; exceeding the budget fails the attempt')
    parser.add_argument('--motion-speed', type=float, default=1.0, help='Speed factor [1,2] for free-space and coarse carrying only; contact timing remains unchanged')
    parser.add_argument('--measured-carry-preflight', action='store_true', help='Verify every segment of a measured carrying family before physical execution')
    from t02_runtime_paths import ROBODOJO_ROOT, local_code_root
    parser.add_argument('--robodojo-root', type=Path, default=ROBODOJO_ROOT)
    parser.add_argument('--exclude-plan', type=Path, action='append', default=[], help='Previous failed plans whose selected grasp must not repeat')
    parser.add_argument('--exclude-failed-carry-grasps', action='store_true', help='Exclude grasps from supplied failed carry plans, rather than only their route')
    parser.add_argument('--highest-tier-hook', type=int, default=None, help='Diagnose one hook; must belong to the highest rack tier')
    parser.add_argument('--preferred-arm', type=int, choices=(0, 1), default=None, help='Prefer this arm among valid fixed-layout grasps; retain feasibility checks')
    parser.add_argument('--execution-policy', choices=('auto', 'clean'), default='auto', help='Use the existing Clean planner/controller with the requested physical layout')
    parser.add_argument('--candidate-variant', type=int, default=0, help='Distinct grasp/arm candidate rank for fixed-layout retries')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--layout-seed', type=int)
    parser.add_argument('--layout-index', type=int)
    parser.add_argument('--generated-hard', action='store_true', help='Sample clutter for the seed-generated task scene')
    parser.add_argument('--hard-episode-index', type=int, choices=range(75), default=0)
    parser.add_argument('--hard-batch-seed', type=int, default=0)
    parser.add_argument('--hard-layout-file', type=Path, help='Use this saved Hard train/eval layout without resampling')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--full-route-preflight', action=argparse.BooleanOptionalAction, default=True, help='Screen the entire Hard route before pickup; measured-state carry replanning remains enabled')
    parser.add_argument('--audit-only', action='store_true', help='Settle and plan; do not grasp or claim task success')
    parser.add_argument('--environment', choices=('official',), default='official')
    parser.add_argument('--planner', choices=('curobo',), default='curobo', help='Plan expert routes with the native official-scene cuRobo backend')
    parser.add_argument('--prepare-only', action='store_true', help='Export native layout/profile without launching physics')
    parser.add_argument('--scene-only', action='store_true', help='Record static native scene and three camera images; no expert actions')
    parser.add_argument('--headless', action='store_true', help='Compatibility flag; native collection is always headless')
    args = parser.parse_args(argv)
    import math
    if not math.isfinite(args.motion_speed) or not 1.0 <= args.motion_speed <= 2.0:
        parser.error('--motion-speed must be finite and in [1,2]')
    if args.task_time_limit_s is not None and (not math.isfinite(args.task_time_limit_s) or not 0 < args.task_time_limit_s <= 30):
        parser.error('--task-time-limit-s must be finite and in (0,30]')
    args.robodojo_root = local_code_root(args.robodojo_root)
    if args.scene_only and (args.audit_only or args.environment != 'official'):
        parser.error('--scene-only requires official environment and cannot be combined with --audit-only')
    if args.render_gpu < 0:
        parser.error('GPU must be nonnegative')
    if args.candidate_variant < 0:
        parser.error('candidate-variant must be nonnegative')
    if args.seed is not None and (not 0 <= args.seed <= 4294967295):
        parser.error('--seed must be between 0 and 2**32 - 1')
    if args.robodojo_root is None or not (asset_root(args.robodojo_root) / 'Robots/x5/ARX.usd').is_file():
        parser.error('--robodojo-root must contain the X5 robot assets')
    if (args.layout_seed is None) != (args.layout_index is None):
        parser.error('Specify layout-seed and layout-index together')
    if args.generated_hard and (args.hard_layout_file or args.layout_seed is not None):
        parser.error('Generated Hard uses --seed without a fixed layout')
    if args.hard_layout_file and args.layout_seed is not None:
        parser.error('Hard layout cannot be combined with official layout sampling')
    args.seed = secrets.randbits(32) if args.seed is None else args.seed
    default_reports = 'reports/preview' if args.scene_only else 'reports/expert_official'
    args.output_dir = (args.output_dir or ROOT / default_reports / ('episode_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    return args

def main():
    args = parse_episode_args()
    if args.prepare_only:
        from t02_official_scene import prepare_official_episode
        if args.hard_layout_file:
            from t02_hard_runtime import prepare_hard_episode
            prepare_hard_episode(args.output_dir, args.seed, args.robodojo_root, args.hard_layout_file)
        else:
            prepare_official_episode(args.output_dir, args.seed, args.robodojo_root, args.layout_seed, args.layout_index)
        print('[T02 PREPARE] ' + str(args.output_dir), flush=True)
        return 0
    result = {'success': False, 'seed': args.seed, 'events': [], 'failure_reasons': [], 'physical_gpu': args.render_gpu, 'physics_dt_s': 1 / 240, 'video_fps': 30, 'object_pose_commands_after_reset': 0, 'grasp_attachment_constraints': 0, 'layout_resampled': False, 'expert_implementation': 't02_native_curobo_verified_pick_online_hook_v2', 'planner_backend': args.planner}
    import shutil, hashlib
    snapshot = args.output_dir.parent / (args.output_dir.name + '.source_snapshot')
    snapshot.mkdir(parents=True, exist_ok=True)
    result['code_snapshot_sha256'] = {}
    for source in (ROOT / 'collection_tools').glob('*.py'):
        shutil.copy2(source, snapshot / source.name)
        result['code_snapshot_sha256'][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    result['code_snapshot_directory'] = str(snapshot)
    app = None
    try:
        os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
        from core.common.official_launch import prepare_cuda_launch, launch_official_app
        if args.hard_layout_file:
            from tasks.ICL005_beat_block_hammer.collection_tools.gpu_identity import resolve_t05_gpu
            selection = resolve_t05_gpu(args.render_gpu)
        else:
            selection = prepare_cuda_launch(args.render_gpu, isolate_cuda=True)
        result['gpu_selection'] = selection
        app = launch_official_app(args.robodojo_root, args.render_gpu, isolate_cuda=True, isaaclab_root=args.robodojo_root / 'third_party/IsaacLab', **dict(gpu_selection=selection, extra_kit_args='--/validate/p2p/enabled=false') if args.hard_layout_file else {})
        args.physical_gpu = args.render_gpu
        args.render_gpu = selection['cuda_gpu']
        (code, result) = run_episode_with_app(args, app, result)
    except Exception as exc:
        result['success'] = False
        result['preview_success'] = False
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if app is not None:
            try:
                app.close(wait_for_replicator=False)
            except SystemExit:
                pass
        if not (args.output_dir / 'result.json').is_file():
            result['environment'] = args.environment
            result['dataset_schema_version'] = 't02_native_five_camera_depth_cartesian_v3'
            result['dataset_files'] = ['result.json']
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
            print('[T02 RESULT] ' + json.dumps({'success': result['success'], 'output': str(args.output_dir), 'failure_reasons': result['failure_reasons']}), flush=True)
    return code if 'code' in locals() else 1
if __name__ == '__main__':
    raise SystemExit(main())
