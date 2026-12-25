"""clean043: restore the measured pickup offset before closing each nut0 reset."""
from pathlib import Path
import types
import numpy as np
import hotload

base = hotload.load('measured_regrasp_base_v74', Path(__file__).resolve().parent / 'fine_contact_deeper_entry_v66.py')


def restore_grasp(c):
    records = [item for item in c.report['grasp_offsets'] if item['nut'] == 'nut0']
    offset = np.asarray(records[-1]['hand_relative_nut'])
    assert .09 < np.linalg.norm(offset) < .12
    position, _ = c.pose('nut0')
    hand, rotation = c.hand('right')
    goal = position - rotation @ offset
    error = float(np.linalg.norm(hand - goal))
    if error <= .002:
        return
    metric = c.metric(0)
    if metric['xy_m'] >= .003 or metric['axis_deg'] >= 15 or metric['depth_m'] < .0025:
        raise RuntimeError('Thread contact lost outside supported nut0 regrasp recovery')
    c.grips['right'] = .035
    c.line_hand('right', goal, rotation, 'nut0_v74_supported_regrasp_height', speed=.12)
    after = float(np.linalg.norm(c.hand('right')[0] - goal))
    c.report.setdefault('measured_regrasp_height_checks_v74', []).append({
        'frame': c.frames, 'before_offset_error_m': error, 'after_hand_error_m': after,
        'reference_hand_relative_nut_m': offset.tolist(), 'native_collision_checks_retained': True,
    })
    c.save()
    if after > .005:
        raise RuntimeError('Tracking error nut0 measured regrasp height: ' + str(after))
    c.grips['right'] = 0.


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == base.LAYOUT
    original = c.tick
    sentinel = object()
    previous = c.__dict__.get('tick', sentinel)
    regrasp_started = False

    def tick(self, phase, n=1):
        nonlocal regrasp_started
        if phase == 'nut0_ratchet_regrasp':
            if not regrasp_started:
                regrasp_started = True
                restore_grasp(self)
        elif 'v74_supported_regrasp_height' not in phase:
            regrasp_started = False
        return original(phase, n)

    c.tick = types.MethodType(tick, c)
    c.report['measured_regrasp_height_v74'] = {
        'pair_index': 0, 'prior_failed_reset_frame': 1403,
        'prior_pickup_offset_norm_m': .107173,
        'prior_command_offset_after_tenth_reset_m': .068913,
        'reason': 'Open resets drifted the hand below its original measured grasp offset while the nut remained supported; restore that offset before closing',
        'fifteen_degree_feedback_five_mm_entry_and_other_pair_policies_retained': True,
        'robot_actuation_only_no_object_pose_writes': True,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('tick', None)
        else:
            c.tick = previous
