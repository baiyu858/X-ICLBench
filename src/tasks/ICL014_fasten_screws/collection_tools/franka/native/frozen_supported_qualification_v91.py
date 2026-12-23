"""Physically qualify clean043's prior targets with a complete stable tail."""
from pathlib import Path
import hashlib
import json
import tarfile
import numpy as np
import hotload

ARCHIVE = 'clean_episode043_20261121T114622.tar.gz'
ARCHIVE_SHA = 'd6130059e8fad864a339a8512c89b81a92d31d7fc1ae4e81e82bcdd26399ffd8'


def proposed_schedule(task, effective):
    task = Path(task)
    archive = task / 'reports/deferred_evidence' / ARCHIVE
    if not archive.is_file():
        from offload_closed_diagnostics import restore
        restore(archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA
    with tarfile.open(archive) as tar:
        raw = tar.extractfile('qualification/trajectory.jsonl').read()
        prior = json.loads(tar.extractfile('qualification/result.json').read())
        source_effective = json.loads(tar.extractfile('qualification/effective_scene.json').read())
    identity = hotload.load('frozen_supported_identity_v91', task / 'code/layout_identity.py')
    assert identity.adjustments_valid(effective)
    assert identity.layout_sha256(source_effective) == identity.layout_sha256(effective)
    assert prior['source_layout_sha256'] == effective['original_layout_sha256']
    assert prior['accepted'] is False and prior['frames'] == 3600
    trace = [json.loads(line) for line in raw.splitlines()]
    assert len(trace) == 3600
    output, removed, first = [], [], 0
    while first < len(trace):
        end = first + 1
        phase = trace[first]['phase']
        while end < len(trace) and trace[end]['phase'] == phase:
            end += 1
        segment = trace[first:end]
        eligible = phase in ('nut0_home_settle', 'nut1_home_settle', 'nut2_home_settle')
        if eligible:
            assert all(row['target'] == trace[first - 1]['target'] for row in segment)
            assert all(row['target'][at] >= .035 for row in segment for at in (7, 8, 16, 17))
            count = max(0, len(segment) - 2)
            output.extend(segment[count:])
            removed.append({'phase': phase, 'constant_open_gripper_frames_removed': count})
        else:
            output.extend(segment)
        first = end
    tail = sum(row['phase'] == 'final_stable' for row in trace)
    assert tail == 34 and all(row['phase'] == 'final_stable' for row in trace[-tail:])
    output.extend([dict(trace[-1], phase='final_stable') for _ in range(60 - tail)])
    assert len(output) <= 3600
    for pair in range(3):
        begin = next(i for i, row in enumerate(trace) if row['phase'] == f'nut{pair}_grasp')
        end = max(i for i, row in enumerate(trace) if row['phase'] == f'nut{pair}_release') + 1
        expected = trace[begin:end]
        actual = [row for row in output if begin <= row['frame_idx'] < end]
        assert actual == expected
    return output, {'archive': str(archive), 'archive_sha256': ARCHIVE_SHA,
                    'reference_trace_sha256': hashlib.sha256(raw).hexdigest(),
                    'prior_reference_accepted': False, 'new_physical_qualification_required': True,
                    'all_three_grasp_to_release_schedules_identical': True,
                    'changed_only_open_gripper_home_holds_and_stable_tail': True,
                    'removed': removed, 'appended_final_stable_frames': 60 - tail,
                    'proposed_frames': len(output), 'formal_frame_cap': 2400,
                    'no_object_pose_writes_or_video_speed_changes': True,
                    'maximum_causal_attempts': 1}


def run(c, start_index=0):
    assert not c.capture and start_index == 0
    assert c.effective['delivery_relative'] == 'clean/episode043'
    rows, evidence = proposed_schedule(c.TASK, c.effective)
    c.report['frozen_supported_qualification_v91'] = evidence
    c.save()
    for row in rows:
        targets = np.asarray(row['target'])
        for offset, side in ((0, 'left'), (9, 'right')):
            assert abs(targets[offset + 7] - targets[offset + 8]) < 1e-9
            c.targets[side] = targets[offset:offset + 7].copy()
            c.grips[side] = float(targets[offset + 7])
        c.tick(row['phase'])
        if row['phase'] == 'final_stable':
            for i in range(3):
                metric = c.metric(i)
                if metric['xy_m'] >= .003 or metric['axis_deg'] >= 15 or metric['depth_m'] < .008:
                    raise RuntimeError('Released pair failed frozen supported qualification: ' + str(metric))
    for side, robot in c.robots.items():
        assert np.max(np.abs(np.asarray(c.rm.get_joint(robot)[0]) - c.home[side])) < .05
    c.report['released_pairs'] = [c.metric(i) for i in range(3)]
    c.save()
