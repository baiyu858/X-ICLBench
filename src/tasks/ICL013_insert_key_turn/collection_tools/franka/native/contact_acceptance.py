"""Reject actual unintended robot contacts in the current physical timeline."""

CRITICAL_KINDS = frozenset({'same_arm', 'inter_arm', 'key_arm_to_padlock', 'lock_arm_to_key'})


def critical_rows(report, origin):
    return [row for row in report['rows']
            if row.get('last_step', 0) >= origin
            and row['kind'] in CRITICAL_KINDS
            and row.get('max_impulse_Ns', 0.) > 1e-7]


def validate(report, origin):
    assert not report.get('errors'), ('Contact observer errors', report['errors'])
    rows = critical_rows(report, origin)
    assert not rows, ('Actual unintended contact after timeline origin', rows)
    return dict(passed=True, timeline_origin_sim_step=origin, critical_contacts=[],
                actual_contact_kinds=sorted(CRITICAL_KINDS), impulse_noise_floor_Ns=1e-7)
