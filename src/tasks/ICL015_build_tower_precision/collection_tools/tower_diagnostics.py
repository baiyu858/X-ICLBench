"""Structured failures shared by candidate preflight and motor execution."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import re

def failure_record(error, *, phase, label=None, arm=None, **context):
    message = str(error)
    lower = message.lower()
    category = 'device' if any((x in lower for x in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))) else 'finger_geometry' if any((x in lower for x in ('finger collision', 'open finger mesh', 'gripper opening'))) else 'self_collision' if 'self collision' in lower else 'payload_collision' if any((x in lower for x in ('payload clearance', 'carried object would intersect'))) else 'planning' if any((x in lower for x in ('planning failed', 'segmented pickup', 'route corridor', 'winding route'))) else 'grasp' if any((x in lower for x in ('did not lift', 'empty gripper', 'grasp slip'))) else 'tracking' if any((x in lower for x in ('tracking error', 'measured ee error'))) else 'placement' if 'released tower quality' in lower else 'other'
    point = re.search('waypoint (\\d+)', message)
    row = dict(phase=phase, label=label, arm=arm, category=category, error=message, waypoint_index=int(point.group(1)) if point else None)
    row.update(getattr(error, 'diagnostic_context', {}))
    row.update(context)
    return row

def record_failure(episode, error, *, phase, label=None, arm=None, **context):
    row = failure_record(error, phase=phase, label=label, arm=arm, **context)
    if hasattr(episode, 'result'):
        episode.result.setdefault('motion_failures', []).append(row)
    output = getattr(getattr(episode, 'args', None), 'output_dir', None)
    if output is not None:
        with (output / 'motion_failures.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
    return row

def release_recovery_allowed(check, label, placed, attempts, maximum_offset_m=0.008, maximum_orientation_deg=6.0):
    """Recover only a stable, supported, slightly offset newly placed piece."""
    c = check['checks'][label]
    others_ok = all((v['pose_passed'] and v['support_passed'] for (name, v) in check['checks'].items() if name in placed and name != label))
    return bool(others_ok and c['stable'] and c['support_passed'] and (c['position_error_xy_m'] <= maximum_offset_m) and (c['orientation_error_deg'] <= maximum_orientation_deg) and (attempts.get(label, 0) < 1))

def collision_error(message, **context):
    error = RuntimeError(message)
    error.diagnostic_context = context
    return error
