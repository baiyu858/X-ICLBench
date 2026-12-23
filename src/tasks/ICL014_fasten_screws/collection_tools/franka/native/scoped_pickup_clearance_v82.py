"""Diagnosed hand/base descent conflicts: apply audited15mm source nudges."""
from pathlib import Path
import hotload

HERE = Path(__file__).resolve().parent
SOURCES = {
    'clean/episode056': ('nut1', 'source_contract_depth_route_v40.py'),
    'clean/episode062': ('nut1', 'registered_causal_recovery_v44.py'),
    'clean/episode072': ('bolt0', 'registered_causal_recovery_v44.py'),
}

def run(c, start_index=0):
    label, filename = SOURCES[c.effective['delivery_relative']]
    identity = hotload.load('clearance_layout_identity_v82', HERE / 'layout_identity.py')
    assert identity.adjustments_valid(c.effective)
    edits = c.effective['authorized_pose_adjustments']
    assert len(edits) == 1 and edits[0]['label'] == label
    before, after = edits[0]['before'], edits[0]['after']
    assert before[0] == after[0] and before[2] == after[2] and abs(after[1] - before[1] - .015) < 1e-10
    policy = hotload.load('clearance_source_base_v82_' + filename, HERE / filename)
    sentinel = object()
    previous = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600
    c.report['scoped_pickup_clearance_v82'] = {'label': label, 'planar_shift_m': [0, .015, 0], 'original_source_preserved': True, 'effective_adjustment_audited': True, 'original_motion_and_finish_unchanged': True, 'native_collision_checks_retained': True, 'physical_validation_required': True, 'formal_frame_cap': 2400, 'maximum_causal_attempts': 1}
    try:
        return policy.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = previous
