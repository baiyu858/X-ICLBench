"""Run one T11 charger insertion attempt with shared X5 control and synchronized capture."""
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
import time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parents[1]))
from core.common.official_scene import DEFAULT_SCENE_PROFILE
from tasks.ICL011_plug_in_charger.collection_tools.expert.capture_contract import CAMERA_FILES, CAMERA_NAMES, CAPTURE_PROFILE, DATASET_SCHEMA
from tasks.ICL011_plug_in_charger.collection_tools.expert.timing import DEFAULT_EXECUTION_PROFILE, DEFAULT_MOTION_SPEED, MOTION_BUDGET_S, within_motion_budget
DEFAULT_TABLE_COLOR = DEFAULT_SCENE_PROFILE.fixed_table_color

def initial_result(args, physical_gpu=None):
    physical_gpu = args.render_gpu if physical_gpu is None else physical_gpu
    return {'success': False, 'seed': args.seed, 'events': [], 'failure_reasons': [], 'dataset_split': 'hard' if getattr(args, 'hard', False) else 'clean', 'hard_episode_index': getattr(args, 'hard_episode_index', None), 'hard_batch_seed': getattr(args, 'hard_batch_seed', None), 'capture_profile': CAPTURE_PROFILE, 'recording_camera_names': list(CAMERA_NAMES), 'physical_gpu': physical_gpu, 'physics_dt_s': 1 / 240, 'video_fps': 30, 'object_pose_commands_after_reset': 0, 'grasp_attachment_constraints': 0, 'layout_resampled': False, 'planner_backend': args.planner, 'environment': args.environment, 'expert_implementation': 't11_native_official_measured_expert_v1' if args.environment == 'official' else 't11_eval_layout_curobo_v1' if args.planner == 'curobo' else 't11_low_alignment_v3_entry_and_transfer'}

def run_episode_with_app(args, app, selection):
    """Run one seeded attempt using an already-running Isaac Sim app."""
    result = initial_result(args, selection['physical_gpu'])
    result['gpu_selection'] = selection
    episode = None
    has_recording = False
    started = time.monotonic()
    try:
        from core.common.asset_paths import asset_root
        sys.path.insert(0, str(args.robodojo_root))
        import env.global_configs as paths
        assets = asset_root(args.robodojo_root)
        paths.ASSETS_PATH = str(assets)
        paths.OBJECTS_PATH = str(assets / 'Object' / paths.BENCHMARK)
        paths.ROBOTS_PATH = str(assets / 'Robots')
        if args.planner == 'curobo':
            import torch
            if not torch.cuda.is_available() or args.render_gpu >= torch.cuda.device_count():
                raise RuntimeError('T11 cuRobo execution requires a working CUDA GPU')
            torch.cuda.set_device(args.render_gpu)
        print('[T11 GPU SELECTION] ' + json.dumps(selection), flush=True)
        from tasks.ICL011_plug_in_charger.collection_tools.expert.scene import NativeChargerEpisode
        episode = NativeChargerEpisode(args, app, result)
        episode.run()
        if not args.audit_only and episode.frame_count == 0:
            raise RuntimeError('Expert attempt produced no recorded frames')
    except Exception as exc:
        result['success'] = False
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if episode is not None:
            has_recording = episode.frame_count > 0
            (result['steps_completed'], result['video_frames']) = (episode.step_count, episode.frame_count)
            result['simulation_elapsed_s'] = episode.step_count * episode.physics_dt
            result['recorded_motion_duration_s'] = max(0, episode.step_count - result.get('video_start_step', 0)) * episode.physics_dt
            result['recorded_video_duration_s'] = episode.frame_count / result['video_fps']
            result['execution_profile'] = getattr(args, 'execution_profile', 'standard')
            if not args.audit_only:
                result['motion_budget_s'] = MOTION_BUDGET_S
                result['within_motion_budget'] = within_motion_budget(result)
                if not result['within_motion_budget']:
                    result['success'] = False
                    durations = (result['recorded_motion_duration_s'], result['recorded_video_duration_s'])
                    if any((value > MOTION_BUDGET_S for value in durations)):
                        result['failure_reasons'].append('Recorded physical execution exceeded the 30 second motion budget')
                    elif result['recorded_motion_duration_s'] <= 0:
                        result['motion_budget_status'] = 'not_executed'
                    else:
                        result['motion_budget_status'] = 'invalid_recording_duration'
            try:
                episode.close()
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append('Capture cleanup failed: ' + str(exc))
            if has_recording:
                from core.common.multi_camera_capture import validate_camera_videos
                try:
                    result['camera_validation'] = validate_camera_videos(args.output_dir, result, episode.frame_count, include_third_person=True)
                except Exception as exc:
                    result['success'] = False
                    result['failure_reasons'].append(f'Five-camera recording validation: {exc}')
            if has_recording and args.environment == 'official':
                try:
                    from core.common.five_camera_dataset import export_trajectories
                    from tasks.ICL011_plug_in_charger.collection_tools.expert.dataset import DATA_FILES
                    export_trajectories(args.output_dir)
                    result.setdefault('dataset_files', []).extend(name for name in DATA_FILES if name.endswith('.parquet'))
                    result['storage_profile'] = 't11_lerobot_parquet_v1'
                except Exception as exc:
                    result['success'] = False
                    result['failure_reasons'].append(f'Parquet export failed: {exc}')
        result['dataset_schema_version'] = DATASET_SCHEMA
        result['dataset_files'] = ['trajectory.jsonl', 'result.json']
        if result.get('camera_videos'):
            result['dataset_files'] += list(CAMERA_FILES.values()) + ['video_frames.jsonl']
        if has_recording and args.environment == 'official':
            result['dataset_files'] += ['joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet']
        if has_recording and args.environment == 'official':
            from tasks.ICL011_plug_in_charger.collection_tools.expert.scene import export_replay_reference
            try:
                result['replay_reference'] = export_replay_reference(args.output_dir, result)
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append(f'Replay export failed: {exc}')
        if has_recording and args.environment == 'official':
            from tasks.ICL011_plug_in_charger.collection_tools.audit_timeline import audit_episode
            try:
                timeline = audit_episode(args.output_dir, result=result)
                result['timeline_validation'] = {'file': 'timeline_verification.json', 'status': timeline['status'], 'usable_observation_rows': timeline['usable_observation_rows']}
                result['recording_complete'] = True
                result['dataset_files'] += ['observation_alignment.jsonl', 'timeline_verification.json']
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append(f'Timeline alignment validation failed: {exc}')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if getattr(args, 'hard', False):
            from tasks.ICL011_plug_in_charger.collection_tools.expert.hard import HARD_FILES, validate_episode
            result['dataset_files'] += [name for name in HARD_FILES if (args.output_dir / name).is_file()]
            texture = result.get('hard_scene', {}).get('table', {}).get('texture_file')
            if texture and (args.output_dir / texture).is_file():
                result['dataset_files'].append(texture)
            if result.get('success'):
                try:
                    validate_episode(args.output_dir, result, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    result['success'] = False
                    result['failure_reasons'].append(f'Hard scene validation failed: {exc}')
        result['wall_elapsed_s'] = time.monotonic() - started
        if not args.keep_debug:
            from tasks.ICL011_plug_in_charger.collection_tools.expert.dataset import compact_episode
            try:
                result = compact_episode(args.output_dir, result)
            except (OSError, ValueError) as exc:
                result['storage_warning'] = f'Could not compact episode: {exc}'
        (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print('[T11 RESULT] ' + json.dumps({'success': result['success'], 'audit_passed': result.get('audit_passed', False), 'output': str(args.output_dir), 'failure_reasons': result['failure_reasons']}), flush=True)
    return (0 if result['success'] or (args.audit_only and result.get('audit_passed')) or (result.get('hard_smoke_passed') and (not result['failure_reasons'])) else 1, result)

def main():
    total_started = time.monotonic()
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    from core.common.asset_paths import asset_root
    parser = argparse.ArgumentParser(description=__doc__)
    from tasks.ICL011_plug_in_charger.collection_tools.expert.hard import add_hard_arguments
    add_hard_arguments(parser)
    parser.add_argument('--render-gpu', type=int, required=True)
    parser.add_argument('--isolate-gpu', action='store_true', help='Expose only render-gpu to CUDA and use logical cuda:0; fresh process required')
    workspace = _PublicPath(_public_path('${ROBODOJO_ROOT}')).parent
    parser.add_argument('--robodojo-root', type=Path, default=workspace / 'RoboDojo' if workspace else None)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--layout-seed', type=int)
    parser.add_argument('--layout-index', type=int)
    parser.add_argument('--initial-layout', type=Path, help='Fresh planning from an explicitly authored initial scene JSON; no saved actions')
    parser.add_argument('--source-episode', type=Path, help='Replay an existing successful episode using its saved source_layout.json and replay_actions.json')
    parser.add_argument('--replay-time-scale', type=float, default=1.0, help='Physical replay duration factor in (0,1]; compression requires fast30 and a source episode')
    parser.add_argument('--replay-timing', choices=('uniform', 'phase-aware'), default='uniform', help='phase-aware reserves grasp/contact time within the fast30 budget')
    parser.add_argument('--replay-pose-feedback', action='store_true', help='Use measured local motor corrections for phase-aware alignment and insertion')
    parser.add_argument('--replay-wake-alignment', action='store_true', help='Wake sleeping native articulation when issuing small measured replay corrections')
    parser.add_argument('--replay-servo-gain', type=float, default=1.0, help='Bounded alignment increment gain [1,3]; physical success gates unchanged')
    parser.add_argument('--replay-clearance-alignment', action='store_true', help='Retract 12 mm along socket axis before correcting a jammed insertion entry; success gates unchanged')
    parser.add_argument('--replay-tracking-feedback', action='store_true', help='Bounded motor tracking-bias compensation in replay alignment')
    parser.add_argument('--replay-contact-slow', action='store_true', help='Slow approach, insertion, release and withdrawal for failed replay recovery')
    parser.add_argument('--replay-base-budget-s', type=float, default=29.0, help='Base phase-aware replay duration in [28,29.4]; reserve the rest of 30s for alignment and settling')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--audit-only', action='store_true', help='Settle and plan; do not grasp or claim task success')
    parser.add_argument('--planner', choices=('curobo',), default='curobo')
    parser.add_argument('--environment', choices=('official',), default='official', help='Shared native official environment')
    parser.add_argument('--table-color', type=float, nargs=3, default=DEFAULT_TABLE_COLOR)
    parser.add_argument('--keep-debug', action='store_true', help='Keep planner diagnostics in successful official episodes')
    parser.add_argument('--motion-speed', type=float, default=DEFAULT_MOTION_SPEED, help='Transit/alignment speed factor in [1,2]; 1 restores original timing; insertion unchanged')
    parser.add_argument('--execution-profile', choices=('standard', 'fast30', 'swift'), default=DEFAULT_EXECUTION_PROFILE, help='fast30 honors the reference route, shortens transit/dwell, and requires recorded execution <=30s')
    parser.add_argument('--isaaclab-root', type=Path, default=os.environ.get('ROBODOJO_ISAACLAB_ROOT'), help='Use an existing local IsaacLab SDK')
    from tasks.ICL011_plug_in_charger.collection_tools.expert.route_reference import DEFAULT_REFERENCE_EPISODE, load_route_reference
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument('--reference-episode', type=Path, default=DEFAULT_REFERENCE_EPISODE, help='Prefer this episode task-space strategy; replan for current mounts and object poses')
    reference.add_argument('--no-reference-route', dest='reference_episode', action='store_const', const=None, help='Use the unrestricted direct-route-first search')
    args = parser.parse_args()
    if not 0 <= args.hard_smoke_seconds <= 30 or (args.hard_smoke_seconds and (not args.hard)):
        parser.error('--hard-smoke-seconds requires --hard and a value in 0..30')
    if args.hard:
        from tasks.ICL011_plug_in_charger.collection_tools.expert.hard import batch_plan
        try:
            if args.hard_episode_index is None:
                raise ValueError('--hard requires an explicit --hard-episode-index in 0..74')
            from core.common.hard_lighting import hard_lighting_assignment
            hard_lighting_assignment(args.hard_episode_index, args.hard_batch_seed)
            batch_plan(args.hard_batch_seed)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    elif args.hard_episode_index is not None or args.hard_batch_seed != 0:
        parser.error('Hard slot/seed options require --hard')
    if args.initial_layout is not None:
        if args.source_episode is not None or args.layout_seed is not None or args.layout_index is not None:
            parser.error('--initial-layout cannot be combined with replay or official layout IDs')
        args.initial_layout = args.initial_layout.resolve()
        try:
            from tasks.ICL011_plug_in_charger.collection_tools.expert.initial_layout import validate_layout
            validate_layout(args.initial_layout)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f'Invalid initial layout: {exc}')
    if not 1.0 <= args.replay_servo_gain <= 3.0:
        parser.error('--replay-servo-gain must be in [1,3]')
    if args.replay_tracking_feedback and (not args.replay_pose_feedback):
        parser.error('--replay-tracking-feedback requires --replay-pose-feedback')
    if args.replay_contact_slow and (not args.replay_pose_feedback):
        parser.error('--replay-contact-slow requires --replay-pose-feedback')
    if not 28.0 <= args.replay_base_budget_s <= 29.4:
        parser.error('--replay-base-budget-s must be in [28,29.4]')
    if args.replay_timing == 'phase-aware' and (args.source_episode is None or args.execution_profile != 'fast30'):
        parser.error('Phase-aware replay requires --source-episode and --execution-profile fast30')
    if args.replay_pose_feedback and args.replay_timing != 'phase-aware':
        parser.error('--replay-pose-feedback requires --replay-timing phase-aware')
    if not 0.0 < args.replay_time_scale <= 1.0:
        parser.error('--replay-time-scale must be in (0,1]')
    if args.replay_time_scale != 1.0 and (args.source_episode is None or args.execution_profile != 'fast30'):
        parser.error('Compressed replay requires --source-episode and --execution-profile fast30')
    if args.source_episode is not None:
        source = args.source_episode.expanduser().resolve()
        if not source.is_dir():
            parser.error(f'Source episode directory does not exist: {source}')
        try:
            source_result = _public_loads((source / 'result.json').read_text())
            reference = _public_loads((source / 'replay_reference.json').read_text())
            from tasks.ICL011_plug_in_charger.collection_tools.expert.dataset import sha256
            layout_path = (source / reference.get('layout', 'source_layout.json')).resolve()
            actions_path = (source / reference.get('trajectory', 'replay_actions.json')).resolve()
            if source not in layout_path.parents or source not in actions_path.parents:
                parser.error('Replay manifest paths must remain inside the source episode')
            if source_result.get('success') is not True:
                parser.error('Refusing to replay an episode that was not marked successful')
            if not layout_path.is_file() or not actions_path.is_file():
                parser.error('Source episode is missing its saved layout or replay actions')
            if reference.get('layout_sha256') and sha256(layout_path) != reference['layout_sha256']:
                parser.error('Saved source layout hash does not match replay_reference.json')
            if reference.get('trajectory_sha256') and sha256(actions_path) != reference['trajectory_sha256']:
                parser.error('Saved replay action hash does not match replay_reference.json')
            replay_data = _public_loads(actions_path.read_text())
            actions = replay_data.get('action')
            if not isinstance(actions, list) or len(actions) < 2 or any((not isinstance(row, list) or len(row) != 14 for row in actions)):
                parser.error('Replay action file must contain at least two 14-joint command rows')
            source_trajectory = source / 'trajectory.jsonl'
            if not source_trajectory.is_file():
                parser.error('Source episode is missing trajectory.jsonl needed to validate/recheck success')
            lift_steps = []
            source_phases = []
            source_objects = []
            trajectory_rows = 0
            with source_trajectory.open() as stream:
                for (step_index, line) in enumerate(stream):
                    trajectory_rows += 1
                    row = _public_loads(line)
                    source_phases.append([robot.get('phase', '') for robot in row.get('robots', [])])
                    if args.replay_pose_feedback:
                        source_objects.append(row['objects'])
                    if any((robot.get('phase') == 'lift' for robot in row.get('robots', []))):
                        lift_steps.append(step_index)
            if len(lift_steps) < 2 or trajectory_rows != len(actions):
                parser.error('Source trajectory and replay action rows do not align or have no measured lift phase')
            source_contract = source_result.get('success_contract', {})
            if source_contract.get('success') is not True or not source_contract.get('socket_pair'):
                parser.error('Source episode lacks a passed physical success contract/socket pair')
            source_seed = int(reference['seed'])
            if args.seed is not None and args.seed != source_seed:
                parser.error(f'--seed {args.seed} differs from source episode seed {source_seed}')
            args.seed = source_seed
            args.source_episode = source
            args.source_layout_path = layout_path
            args.replay_actions_path = actions_path
            args.source_trajectory_path = source_trajectory
            args.source_lift_steps = lift_steps
            args.source_phases = source_phases
            args.source_objects = source_objects
            args.source_success_contract = source_contract
            args.source_replay_reference = reference
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f'Cannot validate source episode for replay: {exc}')
        if args.layout_seed is not None or args.layout_index is not None:
            parser.error('Do not pass official layout IDs with --source-episode; saved layout will be restored')
    try:
        args.route_reference = load_route_reference(args.reference_episode) if args.reference_episode else None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f'Cannot load reference route: {exc}')
    from tasks.ICL011_plug_in_charger.collection_tools.expert.timing import validate_speed
    try:
        args.motion_speed = validate_speed(args.motion_speed)
    except ValueError as exc:
        parser.error(str(exc))
    from core.common.official_environment import validate_table_color
    try:
        args.table_color = validate_table_color(args.table_color)
    except ValueError as exc:
        parser.error(str(exc))
    if args.environment == 'official' and args.planner != 'curobo':
        parser.error('Official environment requires --planner curobo')
    if args.render_gpu < 0 or (args.seed is not None and args.seed < 0):
        parser.error('GPU and seed must be nonnegative')
    if args.robodojo_root is None or not (asset_root(args.robodojo_root) / 'Robots/x5/ARX.usd').is_file():
        parser.error('--robodojo-root must contain the X5 robot assets')
    if (args.layout_seed is None) != (args.layout_index is None):
        parser.error('Specify layout-seed and layout-index together')
    args.seed = secrets.randbits(63) if args.seed is None else args.seed
    default_root = _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL011_plug_in_charger/expert/hard')) if args.hard else _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL011_plug_in_charger/expert'))
    args.output_dir = (args.output_dir or default_root / ('episode_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    result = initial_result(args)
    app = None
    try:
        from core.common.official_launch import prepare_cuda_launch, launch_official_app
        from core.common.gpu_identity import resolve_gpu_selection
        physical_gpu = result['physical_gpu']
        selection = (resolve_gpu_selection(physical_gpu, graphics_order='kit_pci') if args.isolate_gpu
                     else prepare_cuda_launch(physical_gpu))
        args.render_gpu = selection['cuda_gpu']
        app = launch_official_app(args.robodojo_root, physical_gpu, isolate_cuda=args.isolate_gpu,
                                  gpu_selection=selection if args.isolate_gpu else None,
                                  isaaclab_root=args.isaaclab_root, extra_kit_args='--/validate/p2p/enabled=false')
        (code, result) = run_episode_with_app(args, app, selection)
    except Exception as exc:
        result['success'] = False
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        if app is not None:
            try:
                app.close(wait_for_replicator=False)
            except SystemExit:
                pass
        if not (args.output_dir / 'result.json').exists():
            args.output_dir.mkdir(parents=True, exist_ok=True)
            result['dataset_schema_version'] = DATASET_SCHEMA
            result['dataset_files'] = ['trajectory.jsonl', 'result.json']
            (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        result['total_wall_elapsed_s'] = time.monotonic() - total_started
        (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return 0 if result['success'] or (args.audit_only and result.get('audit_passed')) or (result.get('hard_smoke_passed') and (not result['failure_reasons'])) else 1
if __name__ == '__main__':
    raise SystemExit(main())
