"""One isolated ICL038 Hard rollout using the unchanged Clean action policy."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
from tasks.ICL038_retrieve_use_return_tool.hard.interface import batch_plan, config_for_slot, source_hashes, validate_episode

def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hard', action='store_true', required=True)
    p.add_argument('--hard-episode-index', type=int, required=True)
    p.add_argument('--hard-batch-seed', type=int, default=0)
    p.add_argument('--render-gpu', type=int, default=4)
    p.add_argument('--seed', type=int, default=383000)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--until', choices=('initial', 'drawer', 'pickup', 'wipe', 'complete'), default='complete')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    if not 0 <= a.hard_episode_index < 75 or a.hard_batch_seed < 0 or a.render_gpu < 0 or (not 0 <= a.seed < 2 ** 32):
        p.error('Require slot 0..74, nonnegative GPU/batch seed and uint32 scene seed')
    a.layout_variant = 'cabinet_left' if a.hard_episode_index % 2 == 0 else 'cabinet_right'
    a.layout_jitter = a.hard_episode_index != 0
    a.expert = True
    a.planning_check = False
    a.motion_only = False
    a.output_dir = a.output_dir.resolve()
    if str(a.output_dir).startswith(('/nas/', '/autodl-nas/')):
        p.error('Use local staging for Hard attempts; publish via hard/collect.py')
    return a

def main(argv=None):
    args = arguments(argv)
    config_for_slot(args.hard_episode_index)
    if args.dry_run:
        print(json.dumps(dict(launches_gpu=False, split='hard', slot=args.hard_episode_index, layout=args.layout_variant, batch=batch_plan(args.hard_batch_seed)), indent=2))
        return 0
    from tasks.ICL038_retrieve_use_return_tool.collection_tools import run_expert as clean
    from tasks.ICL038_retrieve_use_return_tool.collection_tools import layout_variation
    from tasks.ICL038_retrieve_use_return_tool.hard.runtime import HardEpisode
    from core.common.collection_guard import atomic_json
    original_plan = dict(layout_variation.configure(args.seed, args.layout_variant, args.layout_jitter))
    anchors = json.loads((ROOT / 'hard/recovery_anchors.json').read_text())
    anchor = anchors[str(args.hard_episode_index % 2)]
    layout_variation.PLAN = copy.deepcopy(anchor['layout_variation'])
    layout_variation.PLAN.update(
        seed=args.seed,
        recovery_source_slot=args.hard_episode_index,
        recovery_anchor_slot=anchor['anchor_slot'],
        recovery_anchor_episode=anchor['anchor_episode'],
        original_seeded_plan=original_plan,
        policy='failed slot task pose adjusted to same-side physically successful anchor; independent new clutter',
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sources = {}
    for source in sorted((ROOT / 'collection_tools').glob('*.py')):
        dest = args.output_dir / 'source_snapshot' / source.name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(source.read_bytes())
        sources[source.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    for source in sorted((ROOT / 'hard').iterdir()):
        if source.suffix not in ('.py', '.npz', '.json'):
            continue
        dest = args.output_dir / 'hard_source_snapshot' / source.name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(source.read_bytes())
    result = dict(task='ICL038', success=False, passed=False, expert_data_eligible=False, full_robot_sequence_tested=False, seed=args.seed, until=args.until, dataset_split='hard', hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed, hard_source_sha256=source_hashes(), source_sha256=sources, test_type='robot_expert' if args.until == 'complete' else 'hard_partial_diagnostic', dataset_schema_version='shared_five_camera_three_trajectory_depth_parquet_v1')

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Hard worker interrupted by {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    app = episode = None
    started = time.monotonic()
    try:
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import launch_official_app
        selection = resolve_gpu_selection(args.render_gpu, graphics_order='kit_pci')
        result['gpu_selection'] = selection
        app = launch_official_app(clean.REPO, args.render_gpu, gpu_selection=selection, isolate_cuda=True, extra_kit_args='--/validate/p2p/enabled=false')
        args.cuda_gpu = selection['cuda_gpu']
        with clean.robot_contact_reports():
            episode = HardEpisode(args, app, result)
        episode.run()
    except BaseException:
        result['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if episode is not None:
            try:
                episode.close()
            except BaseException:
                result['cleanup_error'] = traceback.format_exc()
                traceback.print_exc()
        result['wall_time_before_finalization_s'] = time.monotonic() - started
        try:
            validate_episode(args.output_dir, result, args.hard_episode_index, args.hard_batch_seed)
            result['expert_data_eligible'] = True
        except (ValueError, OSError, KeyError, TypeError) as exc:
            result['admission_failure'] = str(exc)
        result['passed'] = result['expert_data_eligible']
        result['preview_passed'] = bool(args.until == 'initial' and (not result.get('traceback')) and (not result.get('cleanup_error')) and result.get('hard_render_quality', {}).get('passed'))
        atomic_json(args.output_dir / 'result.json', result)
        print('[ICL038 HARD RESULT]', json.dumps(dict(passed=result['passed'], preview_passed=result['preview_passed'], output_dir=str(args.output_dir), last_phase=result.get('last_phase'), admission_failure=result.get('admission_failure'))), flush=True)
        code = 0 if result['passed'] or result['preview_passed'] else 1
        if app is not None:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    return code
if __name__ == '__main__':
    raise SystemExit(main())
