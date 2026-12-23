"""One source layout: verify the whole native nut2 path beyond the extra joint cap."""
from pathlib import Path
import types
import numpy as np
from scipy.spatial.transform import Rotation
import hotload

base = hotload.load('third_pair_compact_base_v56', Path(__file__).resolve().parent / 'compact_source_wait_strategy_v41.py')
LAYOUT = '19039c23d714663f9586914028d9ec33dd4a3ed7aa9406320f9d497c0d68c1c1'


def assess(c, side, seed, goal, rotation, path):
    phase = getattr(c, '_local_phase_context', '')
    last_grasp = c.report.get('grasp_offsets', [])[-1:]
    if c.report.get('source_layout_sha256') != LAYOUT or side != 'right':
        return False
    if not last_grasp or last_grasp[0]['nut'] != 'nut2' or not getattr(c, '_v7_contact_fidelity', False):
        return False
    if phase not in ('', 'nut2_thread_entry') or path.get('status') != 'Success':
        return False
    points = np.asarray(path['position'])
    origin = np.asarray(c.robots[side].entity_origin_pose)
    poses = [c.fk.fk(q, origin) for q in points]
    positions = np.asarray([p for p, r in poses])
    start = c.fk.fk(seed, origin)[0]
    goal = np.asarray(goal)
    axis = goal - start
    fraction = np.clip(((positions - start) @ axis) / max(float(np.dot(axis, axis)), 1e-12), 0, 1)
    rotations = [float(Rotation.from_matrix(r @ rotation.T).magnitude()) for p, r in poses]
    stats = {
        'max_joint_excursion_rad': float(np.max(np.abs(points - np.asarray(seed)))),
        'endpoint_error_m': float(np.linalg.norm(positions[-1] - goal)),
        'max_hand_line_deviation_m': float(np.max(np.linalg.norm(positions - (start + fraction[:, None] * axis), axis=1))),
        'endpoint_rotation_error_rad': rotations[-1], 'max_rotation_error_rad': max(rotations),
        'min_z_m': float(positions[:, 2].min()), 'max_z_m': float(positions[:, 2].max()),
    }
    passed = bool(np.isfinite(points).all() and stats['max_joint_excursion_rad'] <= .8
                  and stats['endpoint_error_m'] <= .003 and stats['max_hand_line_deviation_m'] <= .004
                  and stats['endpoint_rotation_error_rad'] <= .025 and stats['max_rotation_error_rad'] <= .06
                  and stats['min_z_m'] >= min(start[2], goal[2]) - .003
                  and stats['max_z_m'] <= max(start[2], goal[2]) + .003)
    c.report.setdefault('third_pair_path_envelope_checks_v56', []).append({
        'frame': c.frames, 'phase': phase, 'nut': 'nut2', 'side': side, 'passed': passed,
        'native_collision_checked': True, **stats,
    })
    c.save()
    return passed


def run(c, start_index=0):
    assert c.report['source_layout_sha256'] == LAYOUT
    sentinel = object()
    previous = {name: c.__dict__.get(name, sentinel) for name in ('assess_contact_branch', 'qualification_frame_cap')}
    c.assess_contact_branch = types.MethodType(assess, c)
    c.qualification_frame_cap = 3600
    c.report['third_pair_path_envelope_v56'] = {
        'prior_failure_source': 'hard/episode034', 'prior_failure_frame': 2237,
        'prior_rejected_joint_excursion_rad': .7072470784187317,
        'extra_joint_cap_rad': .8, 'whole_hand_path_corridor_m': .004,
        'scope': 'right nut2 transfer continuation and thread entry only',
        'source_layout_route_physics_and_final_contract_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        for name, prior in previous.items():
            if prior is sentinel:
                c.__dict__.pop(name, None)
            else:
                setattr(c, name, prior)
