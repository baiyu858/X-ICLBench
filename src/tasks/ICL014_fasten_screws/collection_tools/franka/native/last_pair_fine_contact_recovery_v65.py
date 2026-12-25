"""clean033: observe nut2 contact inside the long stroke that diverged on replay."""
from pathlib import Path
import hotload

base = hotload.load('last_pair_fine_base_v65', Path(__file__).resolve().parent / 'last_pair_cumulative_recovery_v55.py')
fine = hotload.load('last_pair_fine_reference_v65', Path(__file__).resolve().parent / 'scoped_fine_contact_feedback_v54.py')


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    adaptive = base.feedback.adaptive
    original = adaptive._hex_face_finish
    adaptive._hex_face_finish = fine.build_finish(base.feedback)
    c.report['last_pair_fine_contact_recovery_v65'] = {
        'pair_index': 2, 'maximum_feedback_segment_deg': 15,
        'prior_qualification_third_stroke_depth_m': .008296,
        'prior_formal_third_stroke_depth_m': .002986,
        'prior_formal_release_depth_m': .004298468022819191,
        'reason': 'The long third stroke seated in qualification but lost engagement on formal replay; measure and recenter during the stroke',
        'first_two_pair_finish_functions_unchanged': True,
        'source_handoffs_initial_state_and_physics_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        adaptive._hex_face_finish = original
