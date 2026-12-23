"""clean072: retain proven transport targets, measure both vulnerable finishes."""
from pathlib import Path
import gzip
import hashlib
import json
import types
import numpy as np
import hotload

HERE = Path(__file__).resolve().parent


def replay(c, rows):
    for row in rows:
        target = np.asarray(row['target'])
        for offset, side in ((0, 'left'), (9, 'right')):
            assert target[offset + 7] == target[offset + 8]
            c.targets[side] = target[offset:offset + 7].copy()
            c.grips[side] = float(target[offset + 7])
        c.tick(row['phase'])


def measured_finish(c, i):
    nut, bolt = 'nut' + str(i), 'bolt' + str(i)
    metric = c.metric(i)
    if metric['depth_m'] < .0025 or metric['xy_m'] >= .003 or metric['axis_deg'] >= 15:
        raise RuntimeError('Thread contact lost before measured finish: ' + str(metric))
    side = 'left' if c.pose(bolt)[0][0] < 0 else 'right'
    c.joint_velocity_limits = np.full(7, 1.8)
    for attempt in range(3):
        metric = c.metric(i)
        if metric['depth_m'] >= .0055:
            break
        if metric['xy_m'] >= .003 or metric['axis_deg'] >= 15:
            raise RuntimeError('Thread contact lost during measured deeper entry: ' + str(metric))
        hp, tool = c.hand(side)
        position, _ = c.pose(nut)
        bp, _ = c.pose(bolt)
        entry = np.r_[bp[:2], c.box(bolt)[1][2] - c.bounds[nut][0][2] - .006]
        delta = entry - position
        delta *= min(1., .004 / max(float(np.linalg.norm(delta)), 1e-12))
        c.local(side, hp + delta, tool, f'{nut}_measured_deeper_entry', duration=.25)
        c.tick(f'{nut}_measured_deeper_entry_settle', 24)
        c.report.setdefault('measured_deeper_entry_v112', []).append({'nut': nut, 'attempt': attempt, 'before': metric, 'after': c.metric(i)})
        c.save()
    _, tool = c.hand(side)
    feedback = hotload.load('two_live_feedback_v112_' + nut, HERE / 'adaptive_segment_feedback_strategy_v20.py')
    fine = hotload.load('two_live_fine_v112_' + nut, HERE / 'scoped_fine_contact_feedback_v54.py')
    feed = hotload.load('two_live_feed_v112_' + nut, HERE / 'second_pair_measured_feed_v75.py')
    measured = feed.build_finish(fine.build_finish, feedback)
    scope = dict(measured.__globals__)
    scope['_finished'] = lambda metric: metric['depth_m'] >= .0091 and metric['xy_m'] < .003 and metric['axis_deg'] < 15
    finish = types.FunctionType(measured.__code__, scope, measured.__name__, measured.__defaults__, measured.__closure__)
    helix = feedback.helix
    original = helix._integrated_finish
    sentinel = object()
    previous_entry = c.__dict__.get('entry_depth_override_m', sentinel)
    try:
        helix._integrated_finish = finish
        c.entry_depth_override_m = {i: .006}
        helix.finish_pair(c, i, tool)
    finally:
        helix._integrated_finish = original
        if previous_entry is sentinel:
            c.__dict__.pop('entry_depth_override_m', None)
        else:
            c.entry_depth_override_m = previous_entry


def run(c, start_index=0):
    assert start_index == 0 and c.effective['delivery_relative'] == 'clean/episode072'
    baseline = c.TASK / 'reports/qualified_reference_revisions/v112_072_before_two_feedback/qualification'
    prior = json.loads((baseline / 'result.json').read_text())
    source = json.loads((baseline / 'effective_scene.json').read_text())
    identity = hotload.load('two_live_identity_v112', HERE / 'layout_identity.py')
    assert prior['accepted'] and prior['frames'] == 2710
    assert identity.adjustments_valid(c.effective) and identity.layout_sha256(source) == identity.layout_sha256(c.effective)
    path = baseline / 'trajectory.jsonl'
    raw = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes())
    trace = [json.loads(line) for line in raw.splitlines()]
    assert trace[1287]['phase'] == 'nut1_tighten_grasp' and trace[1417]['phase'].startswith('nut2_handoff') and trace[1962]['phase'] == 'nut2_deeper_entry_feedback'
    c.report['two_live_finishes_v112'] = {
        'baseline': str(baseline), 'trace_sha256': hashlib.sha256(raw).hexdigest(),
        'first_prefix_frames': 1287, 'third_transport_source_interval': [1417, 1962],
        'new_measured_finishes': [1, 2], 'entry_target_m': .006, 'entry_settle_frames': 24,
        'feedback_angle_deg': 15, 'finish_depth_m': .0091, 'maximum_causal_attempts': 1,
        'source_scene_native_collisions_drives_and_final_contract_unchanged': True,
    }
    replay(c, trace[:1287])
    metric = c.metric(0)
    if metric['depth_m'] < .008 or metric['xy_m'] >= .003 or metric['axis_deg'] >= 15:
        raise RuntimeError('Released pair failed two-live prefix: ' + str(metric))
    c.report.setdefault('released_pairs', []).append(metric)
    measured_finish(c, 1)
    replay(c, trace[1417:1962])
    measured_finish(c, 2)
    routing = hotload.load('two_live_home_v112', HERE / 'routing.py')
    for side in c.robots:
        c.grips[side] = .04
        routing.home(c, side, 'both_arms_home_' + side)
    c.tick('final_stable', 60)
