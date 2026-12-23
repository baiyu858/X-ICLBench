"""clean044: physically replay its successful first two pairs before nut2 repair."""
from pathlib import Path
import hashlib
import json
import tarfile
import numpy as np
import hotload

ARCHIVE = 'clean_episode044_20261121T154711.tar.gz'
ARCHIVE_SHA = '03b621f2cc41ed728a1dff39994dca6a2ce6d7cf12859e46cb18d8467a281a42'


def prefix(task, effective):
    archive = Path(task) / 'reports/deferred_evidence' / ARCHIVE
    if not archive.exists():
        from offload_closed_diagnostics import restore
        restore(archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA
    with tarfile.open(archive) as tar:
        prior = json.load(tar.extractfile('qualification/result.json'))
        source = json.load(tar.extractfile('qualification/effective_scene.json'))
        raw = tar.extractfile('qualification/trajectory.jsonl').read()
    identity = hotload.load('frozen_pair_prefix_identity_v99', Path(task) / 'code/layout_identity.py')
    assert identity.adjustments_valid(effective) and identity.layout_sha256(source) == identity.layout_sha256(effective)
    assert prior['source_layout_sha256'] == effective['original_layout_sha256'] and not prior['accepted']
    trace = [json.loads(line) for line in raw.splitlines()]
    end = next(i for i, row in enumerate(trace) if row['phase'].startswith('nut2_'))
    rows = trace[:end]
    assert end == 1848 and rows[-1]['phase'] == 'nut1_home_settle'
    for i in range(2):
        metric = rows[-1]['pairs'][i]
        assert metric['depth_m'] >= .008 and metric['xy_m'] < .003 and metric['axis_deg'] < 15
    return rows, {'archive': str(archive), 'archive_sha256': ARCHIVE_SHA,
                  'reference_trace_sha256': hashlib.sha256(raw).hexdigest(),
                  'prior_full_attempt_accepted': False, 'prefix_frames': end,
                  'all_prefix_targets_and_timing_preserved': True,
                  'new_full_physical_qualification_required': True,
                  'maximum_causal_attempts': 1}


def run(c, start_index=0):
    assert not c.capture and start_index == 0 and c.effective['delivery_relative'] == 'clean/episode044'
    rows, evidence = prefix(c.TASK, c.effective)
    c.report['frozen_two_pair_prefix_v99'] = evidence
    for row in rows:
        target = np.asarray(row['target'])
        for offset, side in ((0, 'left'), (9, 'right')):
            assert target[offset + 7] == target[offset + 8]
            c.targets[side] = target[offset:offset + 7].copy()
            c.grips[side] = float(target[offset + 7])
        c.tick(row['phase'])
    for i in range(2):
        metric = c.metric(i)
        if metric['depth_m'] < .008 or metric['xy_m'] >= .003 or metric['axis_deg'] >= 15:
            raise RuntimeError('Released pair failed frozen prefix qualification: ' + str(metric))
        c.report.setdefault('released_pairs', []).append(metric)
    c.save()
    policy = hotload.load('frozen_pair_prefix_tail_v99', Path(c.TASK) / 'code/third_measured_feed_v97.py')
    return policy.run(c, start_index=2)
