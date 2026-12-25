"""clean019: preserve the receiver's top-down pose through its transfer."""
from pathlib import Path
import types
import numpy as np
from scipy.spatial.transform import Rotation
import hotload

base = hotload.load('receiver_cartesian_base_v64', Path(__file__).resolve().parent / 'receiver_transfer_first_pair_feedback_v59.py')
LAYOUT = '194c4abe914f5c77487b8b057ba67985000eeaba858ebd6708abae10e4c24f3d'


def prepare(c, side, selected):
    origin, _ = c.hand(side)
    measured = np.asarray(c.rm.get_joint(c.robots[side])[0])
    robot_base = np.asarray(c.robots[side].entity_origin_pose)
    goal, rotation = c.fk.fk(np.asarray(selected['position'])[-1], robot_base)
    seed = measured.copy()
    positions = []
    count = max(1, int(np.ceil(np.linalg.norm(goal - origin) / .012)))
    for fraction in np.linspace(0, 1, count + 1)[1:]:
        path, seed = c.contact_plan(side, seed, origin + fraction * (goal - origin), rotation)
        positions.extend(path['position'])
    # The selected free-space branch was preflighted by v28. Cartesian
    # continuation may select a different redundant branch, so prove its
    # entry and first usable rotation from its own endpoint before moving.
    for fraction in (1 / 3, 2 / 3, 1):
        _, seed = c.contact_plan(side, seed, goal - [0, 0, .025 * fraction], rotation)
    position, _ = c.pose('nut1')
    _, current_rotation = c.hand(side)
    relative = current_rotation.T @ (position - origin)
    bolt_position, _ = c.pose('bolt1')
    centre = np.r_[bolt_position[:2], c.box('bolt1')[1][2] - c.bounds['nut1'][0][2] - .0035]
    degrees = 0.
    reason = None
    for angle in np.radians(np.arange(5, 181, 5)):
        rotated = Rotation.from_rotvec([0, 0, -angle]).as_matrix() @ rotation
        try:
            _, seed = c.contact_plan(side, seed, centre - [0, 0, .003 * angle / (2 * np.pi)] - rotated @ relative, rotated)
        except RuntimeError as exc:
            if (c.RUNTIME / 'POISONED').exists() or 'CUDA' in str(exc):
                raise
            reason = str(exc)
            break
        degrees = float(np.degrees(angle))
    proof = {
        'frame': c.frames, 'cartesian_waypoints': count,
        'origin_hand_m': origin.tolist(), 'goal_hand_m': goal.tolist(),
        'verified_entry_and_rotation_degrees': degrees,
        'rotation_limit_reason': reason, 'native_collision_checks_retained': True,
        'physical_steps_during_preflight': 0,
    }
    c.report.setdefault('receiver_cartesian_carry_preflight_v64', []).append(proof)
    c.save()
    if degrees < 30:
        raise RuntimeError('No collision-checked usable Cartesian receiver transfer/entry/rotation continuation nut1')
    return {'status': 'Success', 'position': positions}, float(np.linalg.norm(goal - origin) / .25)


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    sentinel = object()
    previous = c.__dict__.get('run_path', sentinel)
    original = c.run_path

    def run_path(self, side, path, phase, duration=None, settle=True):
        if phase == 'nut1_transfer':
            assert side == 'right' and self.grips[side] == .010
            path, minimum = prepare(self, side, path)
            duration = max(duration or 0, minimum)
        return original(side, path, phase, duration, settle=settle)

    c.run_path = types.MethodType(run_path, c)
    c.report['receiver_cartesian_carry_v64'] = {
        'changed_phase': 'nut1_transfer', 'cartesian_speed_limit_m_s': .25,
        'prior_maximum_hand_axis_deviation_deg': 22.95051858047673,
        'prior_transfer_relative_shift_m': .1725156585189302,
        'reason': 'The receiver lost its nut during a curved joint path with large hand tilt; retain the top-down carrying pose',
        'first_pair_feedback_receiver_grip_and_release_margin_retained': True,
        'new_cartesian_branch_entry_and_rotation_preflight_required': True,
        'source_initial_state_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('run_path', None)
        else:
            c.run_path = previous
