"""Replay clean051 peers with the receiver contact schedule restored in full."""
from pathlib import Path
import json
import numpy as np
import hotload

LAYOUT = '62b20bc5c999526144084a9b2d2b6bda89fd98f394cbd385aba5620bdcf557c8'


def run(c):
    assert c.report['source_layout_sha256'] == LAYOUT
    path = c.TASK / 'inputs/franka' / c.effective['delivery_relative'] / 'replay_plan.json'
    plan = json.loads(path.read_text())
    proof = plan['receiver_contact_schedule_restoration_v73']
    assert proof['restored_full_receiver_contact_schedule'] and plan['frames'] <= 2400
    baseline = Path(plan['baseline'])
    source = baseline / 'trajectory.jsonl'
    raw = source.read_bytes() if source.exists() else __import__('gzip').decompress(source.with_suffix('.jsonl.gz').read_bytes())
    trace = [json.loads(line) for line in raw.splitlines()]
    wanted = [row for row in trace if row['phase'].startswith('nut1_') and not row['phase'].startswith(('nut1_retreat', 'nut1_home'))]
    actual = [row for row in plan['frames_data'] if row['phase'].startswith('nut1_') and not row['phase'].startswith(('nut1_retreat', 'nut1_home'))]
    assert len(wanted) == len(actual)
    for expected, frame in zip(wanted, actual):
        assert frame['source_frame'] == expected['frame_idx'] and frame['phase'] == expected['phase']
        assert np.array_equal(frame['target'], expected['target'])
    c.report['receiver_contact_hold_replay_v73'] = dict(proof, receiver_frames_checked=len(wanted))
    replay = hotload.load('receiver_hold_replay_v73', c.TASK / 'code/replay_policy.py')
    return replay.run(c)
