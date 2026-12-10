"""T20-style T05 collector with episode outputs."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse, json, os, secrets, sys, traceback
from datetime import datetime
from pathlib import Path
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parents[1]))

def persist(result, output):
    files = ('source_layout.json', 'planned_layout.json', 'official_layout.json', 'contact_samples.jsonl', 'trajectory.jsonl', 'joint_states.jsonl', 'ee_pose.jsonl', 'ee_delta.jsonl', 'joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet', 'video.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4', 'video_left_front.mp4', 'video_right_front.mp4', 'video_frames.jsonl', 'curobo_planner_calls.jsonl', 'curobo_scene_snapshots.jsonl', 'curobo_nominal_paths.jsonl', 'hard_batch_plan.json', 'hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json', 'hard_clutter_pool.json')
    result['dataset_schema_version'] = 't05_beat_block_hammer_episode_v1'
    result['lerobot_features'] = {'observation.state.joint_positions': {'file': 'joint_states.jsonl', 'dtype': 'float32', 'axis': 'robots[].positions'}, 'observation.state.ee_pose_world': {'file': 'ee_pose.jsonl', 'dtype': 'float32', 'shape': [7], 'layout': 'xyz_wxyz'}, 'observation.state.ee_delta_world': {'file': 'ee_delta.jsonl', 'dtype': 'float32', 'shape': [6], 'layout': 'xyz_rotvec'}, 'observation.depth': {'file': 'depth.parquet', 'dtype': 'uint16', 'unit': 'millimetre', 'scale_m': 0.001}}
    result['dataset_files'] = [x for x in files if (output / x).is_file()] + ['result.json']
    texture = result.get('hard_scene', {}).get('table', {}).get('texture_file')
    if texture and (output / texture).is_file():
        result['dataset_files'].append(texture)
    (output / 'result.json.tmp').write_text(json.dumps(result, indent=2) + '\n')
    (output / 'result.json.tmp').replace(output / 'result.json')

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', '--render-gpu', dest='gpu', type=int, required=True)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--head-cradle', '--upright-rack', dest='upright_rack', action='store_true', help='Use the inclined tabletop-supported hammer pose (no cradle)')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--layout-file', type=Path, help='Use this fixed high-level T05 layout instead of sampling')
    p.add_argument('--preview-only', action='store_true', help='Render and validate the initial pose without executing the arm')
    p.add_argument('--hard', action='store_true', help='Apply the shared Hard table/lighting/clutter contract to a physical T05 layout (not the static first-frame catalog)')
    p.add_argument('--episode-index', type=int, default=None, help='Stable Hard slot, 0..74 (default: 0)')
    p.add_argument('--batch-seed', type=int, default=None, help='Frozen shared Hard lighting schedule seed (default: 0)')
    p.add_argument('--hard-clutter-pool', type=Path, help='Optional frozen train50/eval25 task pool; uses shared 9-11 clutter policy instead of the compatible default 2-5')
    p.add_argument('--isolate-gpu', action='store_true', default=True)
    p.add_argument('--skip-p2p-validation', action='store_true', help='Skip Kit cross-GPU performance validation for this single-GPU process')
    p.add_argument('--stack-dump-after', type=float, default=0.0, help='Opt-in diagnostic stack dump delay in seconds; disabled for normal collection')
    p.add_argument('--planning-only', action='store_true', help='Validate the full native route without executing the task; never a successful trajectory')
    p.add_argument('--motion-profile', choices=('reference', 'fast'), default='fast', help='Task timing profile; both preserve all native planner knots')
    p.add_argument('--worker-slot', type=int, help='Unique supervised worker slot for shared use of one GPU')
    p.add_argument('--parallel-gpu-lock', action='store_true', help='Share the task lock while exclusively reserving this GPU for one T05 worker')
    a = p.parse_args(argv)
    if a.worker_slot is not None and (not a.hard or not 0 <= a.worker_slot <= 9):
        p.error('--worker-slot requires Hard and a slot in 0..9')
    if a.planning_only and (not a.hard or a.preview_only):
        p.error('--planning-only requires Hard and cannot be combined with preview')
    if a.gpu < 0 or (a.seed is not None and a.seed < 0):
        p.error('GPU and seed must be nonnegative')
    if not a.hard and (a.episode_index is not None or a.batch_seed is not None or a.hard_clutter_pool is not None):
        p.error('--episode-index, --batch-seed and --hard-clutter-pool require --hard')
    if a.hard and a.upright_rack:
        p.error('--hard cannot be combined with --head-cradle/--upright-rack')
    if a.episode_index is not None and (not 0 <= a.episode_index < 75):
        p.error('--episode-index must be 0..74')
    if a.batch_seed is not None and a.batch_seed < 0:
        p.error('--batch-seed must be nonnegative')
    a.episode_index = 0 if a.episode_index is None else a.episode_index
    a.batch_seed = 0 if a.batch_seed is None else a.batch_seed
    if a.hard and a.hard_clutter_pool is None:
        from ..hard_visuals import POOL
        a.hard_clutter_pool = POOL
    if a.hard_clutter_pool is not None:
        from core.common.clutter_selection import clutter_config_for_episode
        try:
            pool = _public_loads(a.hard_clutter_pool.read_text())
            if pool.get('task_id') != 'ICL005_beat_block_hammer':
                raise ValueError('Hard clutter pool must belong to ICL005_beat_block_hammer')
            clutter_config_for_episode(pool, a.episode_index, catalog_path=_public_path('${ROBODOJO_CLUTTER_CATALOG}'))
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    if a.seed is None:
        a.seed = 505000 + a.batch_seed * 75 + a.episode_index if a.hard else secrets.randbits(32)
    a.input_layout = None
    if a.layout_file is not None:
        from tasks.ICL005_beat_block_hammer.collection_tools.hard_runtime import validate_expert_layout
        try:
            a.input_layout = validate_expert_layout(_public_loads(a.layout_file.read_text()))
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    return (p, a)

def main(argv=None):
    (p, a) = parse_args(argv)
    import fcntl
    lock_path = _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL005_beat_block_hammer/expert/.t05_collection.lock'))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    collection_lock = lock_path.open('a+')
    try:
        fcntl.flock(collection_lock, (fcntl.LOCK_SH if a.parallel_gpu_lock or a.worker_slot is not None else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error('Another T05 collector holds the task lock; refusing duplicate launch')
    if a.parallel_gpu_lock or a.worker_slot is not None:
        gpu_lock = (_PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL005_beat_block_hammer/expert')) / f'.t05_gpu{a.gpu}.lock').open('a+')
        try:
            fcntl.flock(gpu_lock, (fcntl.LOCK_SH if a.worker_slot is not None else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f'Another T05 collector holds GPU {a.gpu}')
    if a.worker_slot is not None:
        worker_lock = (_PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL005_beat_block_hammer/expert')) / f'.t05_gpu{a.gpu}_worker{a.worker_slot}.lock').open('a+')
        slot_lock = (_PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL005_beat_block_hammer/expert')) / f'.t05_batch{a.batch_seed}_ep{a.episode_index:03d}.lock').open('a+')
        try:
            fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(slot_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('Another supervised worker already holds this worker or episode slot')
    prefix = f'hard_ep_{a.episode_index:03d}_' if a.hard else ''
    output = (a.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL005_beat_block_hammer/expert')) / f"{prefix}episode_seed_{a.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}").resolve()
    if output.exists():
        p.error(f'Output directory already exists: {output}')
    output.mkdir(parents=True)
    a.output_dir = output
    result = {'success': False, 'task': 'ICL005_beat_block_hammer', 'seed': a.seed, 'physical_gpu': a.gpu, 'planner_backend': 'curobo', 'failure_reasons': [], 'collection_status': 'starting'}
    import hashlib
    source_files = sorted((ROOT / 'collection_tools').rglob('*.py'))
    result['execution_source_sha256'] = hashlib.sha256(b''.join((str(path.relative_to(ROOT)).encode() + b'\x00' + path.read_bytes() for path in source_files))).hexdigest()
    result['dataset_split'] = 'hard' if a.hard else 'clean'
    result['planning_only'] = a.planning_only
    if a.hard:
        from tasks.ICL005_beat_block_hammer.collection_tools.hard_runtime import save_hard_schedule
        save_hard_schedule(output, a.batch_seed)
        result.update(episode_index=a.episode_index, batch_seed=a.batch_seed, hard_mode='shared_appearance_on_physical_task_layout')
        if a.hard_clutter_pool is not None:
            pool = _public_loads(a.hard_clutter_pool.read_text())
            (output / 'hard_clutter_pool.json').write_text(json.dumps(pool, indent=2) + '\n')
    persist(result, output)
    app = episode = None
    try:
        from tasks.ICL005_beat_block_hammer.collection_tools.gpu_identity import resolve_t05_gpu
        try:
            selection = resolve_t05_gpu(a.gpu)
        except Exception as exc:
            selection = {'physical_gpu': a.gpu, 'cuda_gpu': 0, 'graphics_gpu': a.gpu, 'isolated_cuda': False, 'cuda_visible_devices': str(a.gpu), 'resolution_fallback': str(exc)}
        selection['graphics_gpu'] = selection['physical_gpu']
        result['gpu_selection'] = selection
        if not selection.get('resolution_fallback'):
            a.gpu = selection['cuda_gpu']
        from core.common.official_launch import launch_official_app
        from core.common.asset_paths import official_object_paths
        from tasks.ICL005_beat_block_hammer.collection_tools.t05_layout import sample_layout
        from tasks.ICL005_beat_block_hammer.collection_tools.expert.scene import T05Episode, REPO, CUROBO_SOURCE_ROOT
        result['curobo_source_root'] = str(CUROBO_SOURCE_ROOT)
        print('[T05 CUROBO SOURCE] ' + str(CUROBO_SOURCE_ROOT), flush=True)
        from tasks.ICL005_beat_block_hammer.collection_tools.t05_assets import prepare_t05_assets
        prepare_t05_assets(REPO, upright=False)
        from tasks.ICL005_beat_block_hammer.collection_tools.manipulation_geometry import LayoutReachabilityScreen
        if a.layout_file is not None:
            from tasks.ICL005_beat_block_hammer.collection_tools.human_layouts import screen_fixed_layout
            layout = a.input_layout
            result['layout_file'] = str(a.layout_file.resolve())
            if a.hard:
                result['physical_layout_seed'] = layout['seed']
                layout['seed'] = a.seed
                result['hard_task_source'] = layout.get('hard_task_source', dict(kind='explicit_physical_layout', path=str(a.layout_file)))
            else:
                a.seed = int(layout['seed'])
                result['seed'] = a.seed
            layout = screen_fixed_layout(layout, LayoutReachabilityScreen(REPO))
            result['human_correspondence'] = layout.get('human_correspondence', {})
        elif a.upright_rack:
            from tasks.ICL005_beat_block_hammer.collection_tools.t05_layout import head_cradle_layout
            layout = head_cradle_layout(a.seed, route_screen=LayoutReachabilityScreen(REPO))
        else:
            layout = sample_layout(a.seed, route_screen=LayoutReachabilityScreen(REPO))
        assets = {'hammer': {k: str(v) for (k, v) in official_object_paths(REPO, 'hammer', 0).items()}, 'block': {k: str(v) for (k, v) in official_object_paths(REPO, 'block', 1).items()}}
        result['asset_validation'] = {'passed': True, 'objects': assets}
        (output / 'source_layout.json').write_text(json.dumps(layout, indent=2) + '\n')
        print('[T05] Layout screened: ' + json.dumps(dict(output=str(output), physical_gpu=selection['physical_gpu'], seed=a.seed, randomization=layout['randomization'])), flush=True)
        app = launch_official_app(REPO, selection['physical_gpu'], extra_kit_args='--/validate/p2p/enabled=false' if a.skip_p2p_validation else '', isolate_cuda=a.isolate_gpu and (not selection.get('resolution_fallback')), gpu_selection=None if selection.get('resolution_fallback') else selection)
        import faulthandler, signal
        faulthandler.register(signal.SIGUSR1, all_threads=False)
        if a.stack_dump_after > 0:
            faulthandler.dump_traceback_later(a.stack_dump_after, repeat=False)
        from tasks.ICL005_beat_block_hammer.collection_tools.runtime_diagnostics import install_frame_module_lookup
        install_frame_module_lookup()
        episode = T05Episode(a, app, result, layout)
        import logging
        logging.getLogger('curobo').setLevel(logging.WARNING)
        result['collection_status'] = 'running'
        persist(result, output)
        episode.run()
    except BaseException as exc:
        result['collection_status'] = 'failed'
        result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
        result['traceback'] = traceback.format_exc()
    finally:
        import faulthandler
        faulthandler.cancel_dump_traceback_later()
        result['finalization_status'] = 'pending'
        persist(result, output)
        if episode is not None:
            try:
                episode.close(close_environment=False)
            except Exception as exc:
                result['failure_reasons'].append(f'cleanup: {exc}')
            if getattr(episode, 'recorder', None) is not None:
                result['video_frames'] = int(episode.recorder.frame_count)
                result['camera_videos'] = {name: dict(item) for (name, item) in episode.recorder.camera_videos.items()}
                try:
                    from core.common.multi_camera_capture import validate_camera_videos
                    result['camera_validation'] = validate_camera_videos(output, result, result['video_frames'], include_third_person=True)
                    import pyarrow.parquet as pq
                    depth_rows = pq.read_table(output / 'depth.parquet', columns=['cam_name', 'frame_idx']).to_pylist()
                    required = ('cam_head', 'cam_left_wrist', 'cam_right_wrist', 'cam_left_front', 'cam_right_front')
                    for name in required:
                        frames = sorted((r['frame_idx'] for r in depth_rows if r['cam_name'] == name))
                        if frames != list(range(result['video_frames'])):
                            raise ValueError(f'{name}: depth frame index/count mismatch')
                    result['depth_validation'] = {name: result['video_frames'] for name in required}
                    if a.hard:
                        from tasks.ICL005_beat_block_hammer.collection_tools.hard_runtime import validate_hard_state_alignment
                        result['state_alignment'] = validate_hard_state_alignment(output, result['video_frames'])
                except Exception as exc:
                    result['success'] = False
                    result['failure_reasons'].append(f'Five-camera validation: {exc}')
        if a.hard and result['collection_status'] in ('completed', 'preview_completed', 'planning_completed'):
            from tasks.ICL005_beat_block_hammer.collection_tools.hard_runtime import validate_hard_artifacts
            try:
                result['hard_validation'] = validate_hard_artifacts(output, result)
            except Exception as exc:
                result['success'] = False
                result['collection_status'] = 'failed'
                result['failure_reasons'].append(f'Hard validation: {exc}')
        if a.hard and result['failure_reasons']:
            result['success'] = False
            if result['collection_status'] in ('preview_completed', 'planning_completed'):
                result['collection_status'] = 'failed'
        result['finalization_status'] = 'completed'
        persist(result, output)
        print('[T05 RESULT] ' + json.dumps({'success': result['success'], 'status': result['collection_status'], 'output': str(output), 'failure_reasons': result['failure_reasons']}), flush=True)
        if app is not None:
            if episode is not None and getattr(episode, 'native_env', None) is not None:
                try:
                    episode.native_env.close()
                except Exception:
                    pass
            try:
                app.close(wait_for_replicator=False)
            except Exception:
                pass
    return 0 if result['success'] or result['collection_status'] in ('preview_completed', 'planning_completed') else 1
if __name__ == '__main__':
    raise SystemExit(main())
