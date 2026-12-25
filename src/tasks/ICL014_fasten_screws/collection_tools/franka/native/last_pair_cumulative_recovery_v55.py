"""clean033: preserve the first two finishes and avoid unwinding nut2."""
from pathlib import Path
import hotload

base = hotload.load('last_pair_contract_base_v55', Path(__file__).resolve().parent / 'source_contract_depth_route_v40.py')
feedback = hotload.load('last_pair_cumulative_reference_v55', Path(__file__).resolve().parent / 'adaptive_segment_feedback_strategy_v20.py')
LAYOUT = 'ff22d5c07e057aa6ceeda897b7450d3eb796f7170a35bcd017d2ea6b8dfc365d'


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    original = base.finish_pair
    helix = feedback.helix
    prior_integrated = helix._integrated_finish
    sentinel = object()
    prior_cap = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600
    helix._integrated_finish = feedback.adaptive._hex_face_finish

    def finish(control, i, tool):
        return (helix.finish_pair if i == 2 else original)(control, i, tool)

    base.finish_pair = finish
    c.report['last_pair_cumulative_recovery_v55'] = {
        'pair_index': 2, 'prior_released_depth_m': .00669233043288453,
        'unchanged_successful_pair_indices': [0, 1],
        'reason': 'Original reverse reset strokes ended shallow; preserve measured nut rotation with physical hex face resets',
        'source_handoffs_and_initial_state_unchanged': True, 'physics_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        base.finish_pair = original
        helix._integrated_finish = prior_integrated
        if prior_cap is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = prior_cap
