"""Collect a seed-generated stack_blocks episode with cuRobo."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import traceback
ROOT = Path(__file__).resolve().parents[1]
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')

@contextmanager
def defer_startup_stop():
    """Keep IsaacLab's SIGTERM handler from closing Kit during cuRobo warmup."""
    stopped = False

    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    previous = signal.signal(signal.SIGTERM, request_stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
    if stopped:
        raise InterruptedError('Stop requested during ICL003 scene initialization')

def main():
    scratch = _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL003_stack_blocks_three/.tmp'))
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(scratch)
    import tempfile
    tempfile.tempdir = str(scratch)
    from scene import REPO, load_layout, prepare_pool, prepare_runtime_layout, RUNTIME_LAYOUT_POLICY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, default=0)
    parser.add_argument('--worker-lane', type=int, choices=range(4), help='Isolated lane for four-way reference collection')
    parser.add_argument('--seed', type=int, default=3000)
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--hard-episode-index', type=int, choices=range(75), default=0)
    parser.add_argument('--hard-batch-seed', type=int, default=3)
    parser.add_argument('--layout-index', type=int, choices=range(55))
    parser.add_argument('--layout-variant', type=int, choices=range(3))
    parser.add_argument('--robodojo-root', type=Path, default=REPO)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Cameras and cuRobo motor check; never accepted expert data')
    args = parser.parse_args()
    if min(args.seed, args.hard_batch_seed, args.render_gpu) < 0:
        parser.error('Seeds and GPU must be nonnegative')
    args.output_dir = (args.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL003_stack_blocks_three')) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.hard:
        prepare_pool()
    from core.common.seeded_scene import perturb_xy
    index = args.seed % 55 if args.layout_index is None else args.layout_index
    variant = (args.seed // 55) % 3 if args.layout_variant is None else args.layout_variant
    (layout, provenance) = load_layout(args.robodojo_root, index, variant)
    perturb_xy(layout, args.seed, ('block_0', 'block_1', 'block_2'), radius=0.005)
    provenance.update(generated_seed=args.seed)
    (args.output_dir / 'source_layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    (layout, corrections) = prepare_runtime_layout(layout, provenance['dimensions_m'])
    provenance.update(runtime_layout_policy=RUNTIME_LAYOUT_POLICY, runtime_layout_corrections=corrections)
    (args.output_dir / 'layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    (args.output_dir / 'layout_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    result = dict(task_id='ICL003_stack_blocks_three', task_name='stack_blocks', mode='hard' if args.hard else 'clean', dataset_split='hard' if args.hard else 'clean', success=False, expert_data_eligible=False, failure_reasons=[], events=[], seed=args.seed, physical_gpu=args.render_gpu, dataset_schema_version='shared_five_camera_three_trajectory_depth_parquet_v1')
    if args.hard:
        result.update(hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed)
    app = episode = None

    def save():
        temp = args.output_dir / 'result.tmp'
        temp.write_text(json.dumps(result, indent=2) + '\n')
        temp.replace(args.output_dir / 'result.json')
    try:
        if args.prepare_only:
            result.update(preflight_passed=True, collection_status='prepare_only')
            save()
            return 0
        import fcntl
        lock = _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL003_stack_blocks_three/.gpu_worker.lock')).open('a')
        fcntl.flock(lock, (fcntl.LOCK_SH if args.worker_lane is not None else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        if args.worker_lane is not None:
            lane_lock = (_PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL003_stack_blocks_three')) / f'.reference_worker_lane{args.worker_lane}.lock').open('a')
            fcntl.flock(lane_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result['worker_lane'] = args.worker_lane
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import launch_official_app
        selection = resolve_gpu_selection(args.render_gpu, graphics_order='kit_pci')
        result['gpu_selection'] = selection
        args.cuda_gpu = selection['cuda_gpu']
        import shutil, hashlib
        snapshot = args.output_dir / 'code_snapshot'
        snapshot.mkdir()
        result['code_snapshot_sha256'] = {}
        for source in (ROOT / 'collection_tools').glob('*.py'):
            shutil.copy2(source, snapshot / source.name)
            result['code_snapshot_sha256'][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
        if args.hard:
            shutil.copy2(ROOT / 'assets/clutter_pool.json', snapshot / 'clutter_pool.json')
        save()
        sys.path.insert(0, str(args.robodojo_root))
        app = launch_official_app(args.robodojo_root, args.render_gpu, gpu_selection=selection, isolate_cuda=True, extra_kit_args='--/log/file=' + str(args.output_dir / 'kit.log'))
        from episode import Episode
        episode = Episode.__new__(Episode)
        with defer_startup_stop():
            episode.__init__(args, app, result, layout, provenance)
        episode.run()
    except BaseException as exc:
        result.update(success=False, error=f'{type(exc).__name__}: {exc}')
        result['failure_reasons'].append(result['error'])
        traceback.print_exc()
    finally:
        if episode is not None:
            result.update(steps_completed=episode.step_count, video_frames=episode.frame_count)
            try:
                episode.close()
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append('Cleanup: ' + str(exc))
                traceback.print_exc()
        if result['success']:
            from validate_episode import validate
            try:
                result['episode_validation'] = validate(args.output_dir, result)
            except Exception as exc:
                result['success'] = False
                result['failure_reasons'].append('Validation: ' + str(exc))
                traceback.print_exc()
        result['expert_data_eligible'] = bool(result['success'] and result.get('episode_validation', {}).get('passed'))
        save()
    code = 0 if result['expert_data_eligible'] or (args.smoke and result.get('smoke_passed') and result.get('dataset_validation', {}).get('passed') and (not result['failure_reasons'])) else 1
    print('ICL003_RESULT', args.output_dir, code, result['failure_reasons'], flush=True)
    if app is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code
if __name__ == '__main__':
    raise SystemExit(main())
