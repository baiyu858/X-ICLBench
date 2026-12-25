"""Keep the measured first pickup/entry candidate before supported feedback."""
from pathlib import Path
import hashlib
import json
import tarfile
import numpy as np
import hotload


def run(c, start_index=0):
    assert start_index == 0 and c.effective['delivery_relative'] == 'clean/episode043'
    task = Path(c.TASK)
    archive = task / 'reports/deferred_evidence/clean_episode043_20261121T194446.tar.gz'
    digest = '2ae875ee168d8c7885cb6a987b13d76308ee0426ad4af9ab5e3198d79245c2c2'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    with tarfile.open(archive) as tar:
        prior = json.load(tar.extractfile('qualification/result.json'))
        effective = json.load(tar.extractfile('qualification/effective_scene.json'))
        raw = tar.extractfile('qualification/trajectory.jsonl').read()
    identity = hotload.load('frozen_supported_identity_v118', task / 'code/layout_identity.py')
    assert not prior['accepted'] and prior['frames'] == 466
    assert identity.adjustments_valid(c.effective) and identity.layout_sha256(effective) == identity.layout_sha256(c.effective)
    trace = [json.loads(line) for line in raw.splitlines()]
    end = next(i for i, row in enumerate(trace) if row['phase'] == 'nut0_tighten_grasp')
    assert end == 337
    policy = hotload.load('frozen_supported_policy_v118', task / 'code/supported_measured_feed_v92.py')
    deeper = policy
    while Path(deeper.__file__).name != 'fine_contact_deeper_entry_v66.py':
        deeper = deeper.base
    pickup = deeper.base.base.continuation.base
    original_builder = deeper.build_route

    def builder(original, entry_depth_m=.005, entry_xy_m=.003):
        tail = original_builder(original, entry_depth_m, entry_xy_m)

        def route(control, start_index=0):
            assert start_index == 0
            for row in trace[:end]:
                target = np.asarray(row['target'])
                for offset, side in ((0, 'left'), (9, 'right')):
                    assert target[offset + 7] == target[offset + 8]
                    control.targets[side] = target[offset:offset + 7].copy()
                    control.grips[side] = float(target[offset + 7])
                control.tick(row['phase'])
            metric = control.metric(0)
            if metric['depth_m'] < .0025 or metric['xy_m'] >= .004 or metric['axis_deg'] >= 15:
                raise RuntimeError('Thread contact lost at frozen supported entry: ' + str(metric))
            control.report.setdefault('entry_metrics', []).append(metric)
            control.report['grasp_offsets'] = [item for item in prior['grasp_offsets'] if item['nut'] == 'nut0']
            _, tool = control.hand('right')
            pickup.finish_pair(control, 0, tool)
            return tail(control, start_index=1)

        return route

    sentinel = object()
    previous_depth = c.__dict__.get('source_entry_target_v114_m', sentinel)
    previous_xy = c.__dict__.get('source_entry_xy_v116_m', sentinel)
    c.report['frozen_supported_entry_v118'] = {
        'archive': str(archive), 'archive_sha256': digest,
        'reference_trace_sha256': hashlib.sha256(raw).hexdigest(),
        'prior_full_attempt_accepted': False, 'frozen_candidate_frames': end,
        'full_new_qualification_required': True, 'maximum_causal_attempts': 1,
        'source_layout_native_collisions_and_final_contract_unchanged': True,
    }
    try:
        deeper.build_route = builder
        c.source_entry_target_v114_m = .0075
        c.source_entry_xy_v116_m = .004
        return policy.run(c, start_index=start_index)
    finally:
        deeper.build_route = original_builder
        for key, value in (('source_entry_target_v114_m', previous_depth), ('source_entry_xy_v116_m', previous_xy)):
            if value is sentinel:
                c.__dict__.pop(key, None)
            else:
                setattr(c, key, value)
