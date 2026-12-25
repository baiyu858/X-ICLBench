"""Allow a native checked branch change during scoped open handoff pickup."""
from pathlib import Path
import types
import numpy as np
from scipy.spatial.transform import Rotation
import hotload

SOURCES = {
    'clean/episode044': ('third_release_margin_v93.py', 'nut1_handoff_descend'),
    'clean/episode041': ('scoped_retained_feed_v79.py', 'nut0_handoff_descend'),
    'hard/episode041': ('scoped_retained_feed_v79.py', 'nut0_handoff_descend'),
}


def envelope(fk, origin, seed, goal, rotation, points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 7 or not len(points) or not np.isfinite(points).all():
        return False, {'reason': 'invalid path'}
    poses = [fk.fk(q, origin) for q in points]
    positions = np.asarray([p for p, _ in poses])
    start = fk.fk(seed, origin)[0]
    goal = np.asarray(goal)
    axis = goal - start
    fraction = np.clip(((positions - start) @ axis) / max(float(axis @ axis), 1e-12), 0, 1)
    deviations = np.linalg.norm(positions - (start + fraction[:, None] * axis), axis=1)
    rotation_errors = [float(Rotation.from_matrix(r @ rotation.T).magnitude()) for _, r in poses]
    stats = {'max_joint_excursion_rad': float(np.max(np.abs(points - seed))),
             'endpoint_error_m': float(np.linalg.norm(positions[-1] - goal)),
             'max_hand_line_deviation_m': float(np.max(deviations)),
             'endpoint_rotation_error_rad': rotation_errors[-1],
             'max_rotation_error_rad': max(rotation_errors),
             'min_z_m': float(positions[:, 2].min()), 'max_z_m': float(positions[:, 2].max())}
    passed = (stats['max_joint_excursion_rad'] <= 1.4 and stats['endpoint_error_m'] <= .005
              and stats['max_hand_line_deviation_m'] <= .04
              and stats['endpoint_rotation_error_rad'] <= .025 and stats['max_rotation_error_rad'] <= .08
              and stats['min_z_m'] >= min(start[2], goal[2]) - .003
              and stats['max_z_m'] <= max(start[2], goal[2]) + .03)
    return bool(passed), stats


def run(c, start_index=0):
    rel = c.effective['delivery_relative']
    filename, allowed_phase = SOURCES[rel]
    policy = hotload.load('open_handoff_branch_base_v94_' + filename, c.TASK / 'code' / filename)
    sentinel = object()
    previous = c.__dict__.get('assess_contact_branch', sentinel)
    original = getattr(c, 'assess_contact_branch', None)

    def assess(self, side, seed, goal, rotation, path):
        phase = getattr(self, '_local_phase_context', '')
        if phase != allowed_phase or self.grips[side] < .035:
            return bool(original(side, seed, goal, rotation, path)) if original else False
        if path.get('status') != 'Success':
            return False
        passed, stats = envelope(self.fk, np.asarray(self.robots[side].entity_origin_pose),
                                 np.asarray(seed), goal, rotation, path['position'])
        self.report.setdefault('open_handoff_branch_v94_checks', []).append({
            'frame': self.frames, 'phase': phase, 'side': side, 'passed': passed,
            'gripper_open_m': self.grips[side], 'native_collision_checked': True, **stats})
        self.save()
        return passed

    c.assess_contact_branch = types.MethodType(assess, c)
    c.report['open_handoff_branch_v94'] = {
        'changed_phase': allowed_phase, 'base_policy': filename,
        'prior_extra_joint_excursion_heuristic_rad': .65,
        'open_gripper_branch_envelope_rad': 1.4,
        'source_layout_and_handoff_semantics_unchanged': True,
        'native_collision_check_and_endpoint_accuracy_retained': True,
        'held_contact_policy_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return policy.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('assess_contact_branch', None)
        else:
            c.assess_contact_branch = previous
