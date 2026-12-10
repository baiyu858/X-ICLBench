"""Replay an explicit immutable list of successful sources in one native scene."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
from pathlib import Path
import shutil
import time
from .collector import persist_result
from .scene import T20Episode

def run_batch(args, app, root_result):
    root = args.output_dir
    sources = _public_loads(args.batch_sources.read_text())
    episode = None
    completed = []
    state = dict(status='running', total=len(sources), completed=completed)

    def save():
        tmp = root / 'batch.json.tmp'
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(root / 'batch.json')
    save()
    try:
        for (index, item) in enumerate(sources):
            if shutil.disk_usage(root).free < 30 * 1024 ** 3:
                raise RuntimeError('Less than 30 GiB free; stopping replay without deleting data')
            local = copy.copy(args)
            local.seed = item['seed']
            local.source_episode = Path(item['source'])
            local.output_dir = root / f'episode_{index:03d}'
            local.output_dir.mkdir()
            result = {k: copy.deepcopy(root_result[k]) for k in ('physical_gpu', 'gpu_selection', 'pytorch_preflight', 'render_sync_settings')}
            result.update(success=False, seed=local.seed, failure_reasons=[], planner_backend='recorded_curobo')
            state.update(current=index, current_source=item['source'])
            save()
            start = time.monotonic()
            try:
                if episode is None:
                    episode = T20Episode(local, app, result)
                else:
                    episode.restart_replay(local, result)
                episode.run()
            except BaseException as exc:
                result['success'] = False
                result['failure_reasons'].append(f'{type(exc).__name__}: {exc}')
                raise
            finally:
                if episode is not None:
                    result.update(steps_completed=episode.step_count, video_frames=episode.frame_count)
                    try:
                        episode.close(close_environment=False)
                    except Exception as exc:
                        result['success'] = False
                        result['failure_reasons'].append(f'cleanup: {exc}')
                result['wall_duration_s'] = time.monotonic() - start
                persist_result(result, local.output_dir)
            completed.append(dict(source=item['source'], output=str(local.output_dir), success=result['success'], task_duration_s=result.get('task_duration_s'), dataset_passed=result.get('dataset_validation', {}).get('passed'), failure_reasons=result['failure_reasons']))
            save()
            print('[T20 REPLAY PROGRESS] ' + json.dumps(completed[-1]), flush=True)
            if not result['success'] or not result.get('dataset_validation', {}).get('passed'):
                raise RuntimeError('Replay failed physical reward or dataset validation; batch stopped for diagnosis')
        state['status'] = 'completed'
        save()
        root_result.update(success=True, replayed_count=len(completed), batch_index='batch.json')
    except BaseException as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        save()
        raise
    finally:
        if episode is not None:
            episode.frame_count = 0
            episode.close()
