"""T32 batch collector entrypoint.

The preflight phase is intentionally usable without Isaac Sim: it resolves the
cached USDZ assets and checks nominal waypoints against the table bounds.
This rectangular check does not establish robot IK or collision reachability;
runtime screens both endpoints with IK, then executes cuRobo paths.
Runtime collection is selected with
--run-isaac and records camera/trajectory/result files in the same episode dir.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse, json, os, secrets, subprocess, sys, traceback
from datetime import datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
REPO = _PublicPath(_public_path('${ROBODOJO_ROOT}'))
sys.path.insert(0, str(ROOT.parents[1]))

def preflight(seed, output):
    from tasks.ICL032_sort_blocks_size.collection_tools.t32_layout_sampling import sample
    from tasks.ICL032_sort_blocks_size.collection_tools.t32_curobo_planning import plan
    layout = sample(seed)
    routes = plan(layout)
    if len(routes['routes']) != 5:
        raise RuntimeError('Curobo preflight did not produce five routes')
    for (block, route) in zip(layout['blocks'], routes['routes']):
        if block['asset_usd'] and (not Path(block['asset_usd']).is_file()):
            raise FileNotFoundError(block['asset_usd'])
        for phase in route['phases']:
            (x, y, z) = phase['pose_xyz']
            if not (-0.28 <= x <= 0.28 and -0.28 <= y <= 0.2 and (0.765 <= z <= 1.05)):
                raise ValueError(f"unreachable waypoint {block['name']}:{phase['name']}")
    (output / 'source_layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    (output / 'curobo_nominal_routes.json').write_text(json.dumps(routes, indent=2) + '\n')
    return (layout, routes)

def collect(args, out, *, episode_runner=None, session_factory=None, validator=None):
    """Run consecutive attempts in one process; never relaunch Kit per episode."""
    import copy
    import signal
    import time
    from contextlib import redirect_stdout, redirect_stderr
    from tasks.ICL032_sort_blocks_size.collection_tools.supervise_collection import recoverable_failure, validate_episode
    if episode_runner is None:
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_isaac_episode import run_episode
        episode_runner = run_episode
    if session_factory is None:
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_persistent import T32Session
        session_factory = T32Session
    validator = validator or validate_episode
    batch = args.count > 1 or args.max_attempts > 1
    session = session_factory() if args.run_isaac else None
    report = {'success': False, 'target_successes': args.count, 'attempts': [], 'accepted': [], 'lifecycle': 'one_app_one_scene_pose_only_reset', 'pid': os.getpid()}

    def progress(state, **extra):
        report.update(state=state, updated_at=time.time(), **extra)
        temp = out / 'batch_result.tmp'
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(out / 'batch_result.json')
        temp = out / 'progress.tmp'
        temp.write_text(json.dumps({'state': state, 'attempts': len(report['attempts']), 'successes': len(report['accepted']), 'target_successes': args.count, 'max_attempts': args.max_attempts, 'updated_at': report['updated_at'], 'active_directory': report.get('active_directory'), 'attempt_started_at': report.get('attempt_started_at')}, indent=2) + '\n')
        temp.replace(out / 'progress.json')
    hard = getattr(args, 'hard', False)
    if getattr(args, 'resume', False) and (out / 'batch_result.json').exists():
        report = _public_loads((out / 'batch_result.json').read_text())
        if report['target_successes'] != args.count:
            raise ValueError('Cannot change resumed target')
    if hard:
        from tasks.ICL032_sort_blocks_size.collection_tools.t32_hard import prepare_batch, validate_accepted_slots
        from core.common.clutter_selection import episode_split
        hard_plan = prepare_batch(out, args.hard_batch_seed, args.seed, args.clutter_pool, episode_index=args.hard_episode_index, count=args.count)
        args.clutter_pool = out / 'clutter_pool.json'
        if getattr(args, 'resume', False):
            from tasks.ICL032_sort_blocks_size.collection_tools.t32_hard import validate_episode as validate_hard
            rechecked = []
            for (offset, entry) in enumerate(report['accepted']):
                actual = validator(Path(entry['directory']))
                actual.update(validate_hard(entry['directory'], args.hard_episode_index + offset, args.hard_batch_seed, args.clutter_pool))
                rechecked.append(actual)
            validate_accepted_slots(rechecked, hard_plan)
            validate_accepted_slots(report['accepted'], hard_plan)
            if batch:
                for directory in sorted(out.glob('episode_[0-9][0-9][0-9]*'), key=lambda p: int(p.name.split('_')[1])):
                    index = int(directory.name.split('_')[1])
                    if index < len(report['attempts']):
                        continue
                    if index != len(report['attempts']):
                        raise ValueError('Interrupted attempt directories are not consecutive')
                    slot = args.hard_episode_index + len(report['accepted'])
                    attempt = dict(directory=str(directory), seed=args.seed + index, accepted=False, hard_episode_index=slot, dataset_split=episode_split(slot), recovered_after_interruption=True)
                    try:
                        accepted = validator(directory)
                        accepted.update(validate_hard(directory, slot, args.hard_batch_seed, args.clutter_pool))
                        validate_accepted_slots(report['accepted'] + [accepted], hard_plan)
                    except Exception as exc:
                        attempt['validation_error'] = str(exc)
                    else:
                        report['accepted'].append(accepted)
                        attempt['accepted'] = True
                    report['attempts'].append(attempt)
                progress('resumed')
    previous_handlers = {}

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'T32 received signal {signum}')
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[sig] = signal.signal(sig, interrupted)
    try:
        if len(report['accepted']) >= args.count:
            if hard:
                validate_accepted_slots(report['accepted'], hard_plan, complete=True)
            report['success'] = True
            progress('target_reached')
            return 0
        for index in range(len(report['attempts']), args.max_attempts):
            if (out / 'STOP').exists():
                progress('stopped_by_request')
                break
            directory = out / f'episode_{index:03d}' if batch else out
            if batch:
                directory.mkdir(exist_ok=False)
            episode_args = copy.copy(args)
            episode_args.seed = args.seed + index
            if hard:
                episode_args.hard_episode_index = args.hard_episode_index + len(report['accepted'])
            result = {'success': False, 'task': 'ICL032_sort_blocks_size', 'seed': episode_args.seed, 'physical_gpu': args.physical_gpu, 'failure_reasons': [], 'collector_version': 't32_persistent_collector_v3'}
            progress('collecting', active_directory=str(directory), attempt_started_at=time.time())
            with (directory / 'run.log').open('w') as handle, redirect_stdout(handle), redirect_stderr(handle):
                try:
                    (layout, routes) = preflight(args.seed + episode_args.hard_episode_index if hard else episode_args.seed, directory)
                    result.update(preflight_passed=True, asset_root=layout['asset_root'], route_count=len(routes['routes']))
                    if args.run_isaac:
                        result.update(episode_runner(episode_args, directory, layout, routes, gpu_selection=args.gpu_selection, session=session))
                    else:
                        result.update(collection_status='preflight_only', failure_reasons=['isaac_run_not_requested'])
                except Exception as exc:
                    runtime = directory / 'runtime_result.json'
                    if runtime.exists():
                        result.update(_public_loads(runtime.read_text()))
                    result.update(success=False, traceback=traceback.format_exc())
                    result.setdefault('failure_reasons', []).append(f'{type(exc).__name__}: {exc}')
                (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            attempt = {'directory': str(directory), 'seed': episode_args.seed, 'accepted': False}
            if hard:
                attempt.update(hard_episode_index=episode_args.hard_episode_index, dataset_split=episode_split(episode_args.hard_episode_index))
            if args.run_isaac:
                try:
                    accepted = validator(directory)
                    if hard:
                        from tasks.ICL032_sort_blocks_size.collection_tools.t32_hard import validate_episode
                        accepted.update(validate_episode(directory, episode_args.hard_episode_index, args.hard_batch_seed, args.clutter_pool))
                        validate_accepted_slots(report['accepted'] + [accepted], hard_plan)
                except Exception as exc:
                    attempt['validation_error'] = str(exc)
                    can_continue = not session.broken and (directory / 'runtime_result.json').exists() and recoverable_failure(directory)
                else:
                    report['accepted'].append(accepted)
                    attempt['accepted'] = True
                    can_continue = True
            else:
                can_continue = result.get('preflight_passed', False)
            report['attempts'].append(attempt)
            progress('episode_finished')
            print('[T32 BATCH] ' + json.dumps(attempt), flush=True)
            if len(report['accepted']) >= args.count:
                if hard:
                    validate_accepted_slots(report['accepted'], hard_plan, complete=True)
                report['success'] = True
                progress('target_reached')
                break
            if not can_continue:
                progress('stopped_with_error', error='Non-recoverable runtime or recording failure')
                break
        else:
            progress('attempt_limit_reached')
    except KeyboardInterrupt as exc:
        progress('stopped_by_request', error=str(exc))
        raise
    except BaseException as exc:
        progress('stopped_with_error', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for (sig, handler) in previous_handlers.items():
            signal.signal(sig, handler)
        if session is not None:
            session.close()
    return 0 if report['success'] or not args.run_isaac else 1

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--render-gpu', type=int, required=True)
    p.add_argument('--robodojo-root', type=Path)
    p.add_argument('--seed', type=int)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--count', type=int, help='Target accepted episodes; defaults to remaining shared Hard slots or one Clean episode')
    p.add_argument('--max-attempts', type=int, help='Total layout attempts; default three times --count')
    p.add_argument('--hard', action='store_true')
    p.add_argument('--hard-episode-index', type=int, default=0)
    p.add_argument('--hard-batch-seed', type=int, default=0)
    from tasks.ICL032_sort_blocks_size.collection_tools.t32_hard import POOL
    p.add_argument('--clutter-pool', type=Path, default=POOL)
    p.add_argument('--resume', action='store_true', help='Resume an existing Hard batch with identical seed/config/source')
    p.add_argument('--camera-smoke', action='store_true')
    p.add_argument('--run-isaac', action='store_true')
    p.add_argument('--unisolated', action='store_true')
    a = p.parse_args()
    from core.common.hard_lighting import HARD_BATCH_SIZE
    if a.count is None:
        a.count = HARD_BATCH_SIZE - a.hard_episode_index if a.hard else 1
    if a.resume and a.seed is None:
        p.error('--resume requires the original --seed')
    a.seed = secrets.randbits(32) if a.seed is None else a.seed
    a.max_attempts = a.max_attempts if a.max_attempts is not None else a.count * 3 if a.count > 1 else 1
    if min(a.count, a.max_attempts) < 1 or a.render_gpu < 0 or a.seed < 0:
        p.error('count/max-attempts must be positive; GPU and seed must be nonnegative')
    if a.hard and (not 0 <= a.hard_episode_index < HARD_BATCH_SIZE or a.hard_episode_index + a.count > HARD_BATCH_SIZE or a.hard_batch_seed < 0):
        p.error('Hard slot range must fit the shared batch and batch seed must be nonnegative')
    if a.resume and (not a.hard or not a.output_dir or a.seed is None):
        p.error('--resume requires Hard output and original seed')
    out = (a.output_dir or _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL032_sort_blocks_size/expert')) / ('batch_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    lock = None
    if a.run_isaac:
        import fcntl
        lock_path = _PublicPath(_public_path('${XICLBENCH_CACHE_ROOT}/ICL032_sort_blocks_size/expert/.t32_single_collection.lock'))
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = lock_path.open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('Another T32 collector holds the single-instance lock')
    try:
        out.mkdir(parents=True, exist_ok=a.resume)
        a.physical_gpu = a.render_gpu
        a.gpu_selection = None
        if a.run_isaac and (not a.unisolated):
            from core.common.gpu_identity import resolve_gpu_selection
            a.gpu_selection = resolve_gpu_selection(a.render_gpu, graphics_order='kit_pci')
            a.render_gpu = a.gpu_selection['cuda_gpu']
        return collect(a, out)
    finally:
        if lock is not None:
            lock.close()
if __name__ == '__main__':
    raise SystemExit(main())
