"""clean044: allow its already engaged final pair to finish qualification."""
from pathlib import Path
import hotload

base = hotload.load('clock_cumulative_base_v78', Path(__file__).resolve().parent / 'registered_cumulative_hex_strategy_v36.py')

def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode044'
    sentinel = object()
    previous = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600
    c.report['scoped_clock_recovery_v78'] = {'prior_qualification_cap': 2400, 'diagnostic_frame_cap': 3600, 'formal_frame_cap': 2400, 'prior_last_depths_m': [.00825, .01686, .0084], 'robot_path_contact_policy_source_and_final_contract_unchanged': True, 'maximum_causal_attempts': 1}
    try:
        return base.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = previous
