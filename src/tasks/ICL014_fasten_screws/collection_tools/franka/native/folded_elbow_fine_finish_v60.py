"""clean005: retain the verified entry nudge and replace its unstable long stroke."""
from pathlib import Path
import hotload

base = hotload.load('folded_fine_layout_base_v60', Path(__file__).resolve().parent / 'folded_elbow_layout_recovery_v52.py')
fine = hotload.load('folded_fine_feedback_reference_v60', Path(__file__).resolve().parent / 'scoped_fine_contact_feedback_v54.py')


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    feedback = base.base.feedback
    adaptive = feedback.adaptive
    original = adaptive._hex_face_finish
    segmented = fine.build_finish(feedback)

    def finish(control, i, tool):
        return (segmented if i == 0 else original)(control, i, tool)

    adaptive._hex_face_finish = finish
    c.report['folded_elbow_fine_finish_v60'] = {
        'pair_index': 0, 'maximum_feedback_segment_deg': 15,
        'prior_qualification_transient_tilt_deg': 26.325,
        'prior_capture_release_tilt_deg': 56.53946186659556,
        'reason': 'Exact replay exposed instability already present inside the qualified long stroke',
        'authorized_bolt0_10mm_shift_retained': True,
        'other_pair_policies_unchanged': True, 'source_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        adaptive._hex_face_finish = original
