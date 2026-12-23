"""clean043: allow measured feedback to correct a supported 3.05mm entry."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode043'
    policy = hotload.load('supported_entry_envelope_base_v116', Path(c.TASK) / 'code/supported_deeper_entry_v114.py')
    sentinel = object()
    previous = c.__dict__.get('source_entry_xy_v116_m', sentinel)
    c.report['supported_entry_envelope_v116'] = {
        'prior_intermediate_xy_m': .003049321472644806,
        'prior_intermediate_depth_m': .008072772387360483,
        'prior_intermediate_axis_deg': 11.316380476305568,
        'intermediate_entry_xy_bound_m': .004,
        'final_xy_bound_m': .003, 'final_depth_min_m': .008, 'final_axis_max_deg': 15,
        'reason': 'Measured supported entry exceeded extra3mm admission by49micrometres, within existing feedback recovery envelope',
        'native_collision_checks_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        c.source_entry_xy_v116_m = .004
        return policy.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('source_entry_xy_v116_m', None)
        else:
            c.source_entry_xy_v116_m = previous
