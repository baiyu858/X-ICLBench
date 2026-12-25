"""clean044: replay the proven third entry and change only final feedback."""
from pathlib import Path
import hashlib
import json
import tarfile
import types
import numpy as np
import hotload

HERE = Path(__file__).resolve().parent
ARCHIVE = 'clean_episode044_20261121T154711.tar.gz'
ARCHIVE_SHA = '03b621f2cc41ed728a1dff39994dca6a2ce6d7cf12859e46cb18d8467a281a42'


def run(c, start_index=0):
    assert start_index == 0 and c.effective['delivery_relative'] == 'clean/episode044'
    archive = c.TASK / 'reports/deferred_evidence' / ARCHIVE
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA
    with tarfile.open(archive) as tar:
        prior = json.load(tar.extractfile('qualification/result.json'))
        source = json.load(tar.extractfile('qualification/effective_scene.json'))
        raw = tar.extractfile('qualification/trajectory.jsonl').read()
    identity = hotload.load('frozen_third_entry_identity_v109', HERE / 'layout_identity.py')
    assert not prior['accepted'] and prior['frames'] == 2488
    assert identity.adjustments_valid(c.effective) and identity.layout_sha256(source) == identity.layout_sha256(c.effective)
    trace = [json.loads(line) for line in raw.splitlines()]
    end = next(i for i, row in enumerate(trace) if row['phase'] == 'nut2_tighten_grasp')
    assert end == 2348 and trace[end - 1]['phase'] == 'nut2_entry_converge'
    c.report['frozen_third_entry_v109'] = {
        'archive': str(archive), 'archive_sha256': ARCHIVE_SHA,
        'reference_trace_sha256': hashlib.sha256(raw).hexdigest(),
        'prior_full_attempt_accepted': False, 'prefix_frames': end,
        'all_prefix_targets_and_timing_preserved': True,
        'changed_pair': 2, 'entry_target_m': .006, 'feedback_angle_deg': 15,
        'finish_depth_m': .0097, 'maximum_causal_attempts': 1,
        'source_layout_native_collisions_drives_and_final_contract_unchanged': True,
    }
    for row in trace[:end]:
        target = np.asarray(row['target'])
        for offset, side in ((0, 'left'), (9, 'right')):
            assert target[offset + 7] == target[offset + 8]
            c.targets[side] = target[offset:offset + 7].copy()
            c.grips[side] = float(target[offset + 7])
        c.tick(row['phase'])
    for i in range(2):
        metric = c.metric(i)
        if metric['depth_m'] < .008 or metric['xy_m'] >= .003 or metric['axis_deg'] >= 15:
            raise RuntimeError('Released pair failed frozen third-entry prefix: ' + str(metric))
        c.report.setdefault('released_pairs', []).append(metric)
    metric = c.metric(2)
    if metric['depth_m'] < .0025 or metric['xy_m'] >= .003 or metric['axis_deg'] >= 15:
        raise RuntimeError('Thread contact lost at frozen third-entry prefix: ' + str(metric))
    side = 'left' if c.pose('bolt2')[0][0] < 0 else 'right'
    c.joint_velocity_limits = np.full(7, 1.8)
    hp, tool = c.hand(side)
    position, _ = c.pose('nut2')
    bp, _ = c.pose('bolt2')
    entry = np.r_[bp[:2], c.box('bolt2')[1][2] - c.bounds['nut2'][0][2] - .006]
    delta = entry - position
    assert np.linalg.norm(delta) < .006
    c.local(side, hp + delta, tool, 'nut2_deeper_entry_feedback', duration=.25)
    c.tick('nut2_deeper_entry_feedback_settle', 12)
    c.report.setdefault('entry_metrics', []).append(c.metric(2))
    feedback = hotload.load('frozen_third_feedback_v109', HERE / 'adaptive_segment_feedback_strategy_v20.py')
    fine = hotload.load('frozen_third_fine_v109', HERE / 'scoped_fine_contact_feedback_v54.py')
    feed = hotload.load('frozen_third_feed_v109', HERE / 'second_pair_measured_feed_v75.py')
    measured = feed.build_finish(fine.build_finish, feedback)
    scope = dict(measured.__globals__)
    scope['_finished'] = lambda metric: metric['depth_m'] >= .0097 and metric['xy_m'] < .003 and metric['axis_deg'] < 15
    finish = types.FunctionType(measured.__code__, scope, measured.__name__, measured.__defaults__, measured.__closure__)
    helix = feedback.helix
    original = helix._integrated_finish
    sentinel = object()
    previous_entry = c.__dict__.get('entry_depth_override_m', sentinel)
    try:
        helix._integrated_finish = finish
        c.entry_depth_override_m = {2: .006}
        helix.finish_pair(c, 2, tool)
    finally:
        helix._integrated_finish = original
        if previous_entry is sentinel:
            c.__dict__.pop('entry_depth_override_m', None)
        else:
            c.entry_depth_override_m = previous_entry
    routing = hotload.load('frozen_third_home_v109', HERE / 'routing.py')
    for side in c.robots:
        c.grips[side] = .04
        routing.home(c, side, 'both_arms_home_' + side)
    c.tick('final_stable', 60)
