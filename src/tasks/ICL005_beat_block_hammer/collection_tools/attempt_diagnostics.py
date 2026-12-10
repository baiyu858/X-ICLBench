"""Small atomic progress files survive interrupted simulation and cleanup."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from datetime import datetime, timezone
import json
from pathlib import Path

def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)

def checkpoint(env, stage, **details):
    result = env.result
    result['last_checkpoint'] = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **details)
    fields = ('task', 'seed', 'episode_index', 'batch_seed', 'collection_status', 'failure_reasons', 'last_checkpoint', 'route_preflight_attempts', 'human_policy_preflight_attempts', 'complete_route_preflight', 'route_execution', 'motion_execution', 'motion_profile', 'table_placement', 'return_to_origin', 'impact', 'grasp_events')
    snapshot = {k: result[k] for k in fields if k in result}
    snapshot['diagnostic_only'] = True
    snapshot['acceptance_claimed'] = False
    atomic_json(env.args.output_dir / 'attempt_diagnostics.json', snapshot)

def failure_stage(result, exit_code=0, log_text=''):
    reasons = ' '.join(result.get('failure_reasons', []))
    if 'Assertion (m_recursive) failed' in log_text or 'Press ABORT' in log_text:
        return 'runtime_error'
    if exit_code < 0 or not result:
        return 'runtime_error'
    if result.get('collection_status') not in ('failed', 'completed'):
        return 'interrupted'
    if 'CPU screening' in reasons or 'reachability screening' in reasons:
        return 'cpu_rejected'
    if 'No complete T05' in reasons:
        return 'native_route_failed'
    if 'settle on table' in reasons or 'stability' in reasons:
        return 'placement_failed'
    if 'return-to-origin' in reasons:
        return 'home_failed'
    if 'validation' in reasons.lower() or 'Parquet export' in reasons:
        return 'acceptance_failed'
    return 'execution_failed'
