"""Human 2+2+1+1 tower targets and measured support/stability contract."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from core.common.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M as TABLE_Z
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
LABELS = ('arch_red', 'arch_blue', 'support_a', 'support_b', 'beam', 'top')
LAYERS = (('arch_red', 'arch_blue'), ('support_a', 'support_b'), ('beam',), ('top',))
SUPPORTS = {'arch_red': (), 'arch_blue': (), 'support_a': ('arch_red',), 'support_b': ('arch_blue',), 'beam': ('support_a', 'support_b'), 'top': ('beam',)}
LIMITS = {'joint_speed': 1.8, 'ee_speed': 0.35}
CONTACT_LIMITS = {'joint_speed': 0.8, 'ee_speed': 0.055}
CARRY_LIMITS = {'joint_speed': 1.2, 'ee_speed': 0.22}
PROFILE = {'approach_min_s': 0.12, 'transfer_min_s': 0.12, 'contact_min_s': 0.12, 'retreat_min_s': 0.1, 'close_wait_s': 0.16, 'release_wait_s': 0.1, 'waypoint_settle_max_s': 0.12, 'initial_wait_s': 0.2, 'stable_window_s': 0.5, 'final_wait_max_s': 5.0, 'lift_clearance_m': 0.085, 'release_gap_m': 0.001}
STABILITY_WINDOW_LIMITS = {'position_excursion_m': 0.00025, 'orientation_excursion_deg': 0.25}
BASE_PICK_CLEARANCE_M = 0.015
MAX_DATA_SECONDS = None
COMPACT_LIMITS = {'joint_speed': 2.4, 'ee_speed': 0.45}

def duration_check(result):
    steps = result.get('steps_completed')
    dt = result.get('physics_dt_s')
    valid = isinstance(steps, (int, float)) and (not isinstance(steps, bool)) and isinstance(dt, (int, float)) and (not isinstance(dt, bool)) and np.isfinite(steps) and np.isfinite(dt) and (steps > 0) and (dt > 0)
    trajectory_seconds = float(steps * dt) if valid else None
    frames = result.get('video_frames')
    video_seconds = None
    if frames is not None:
        valid = valid and isinstance(frames, int) and (not isinstance(frames, bool)) and (frames > 0)
        if isinstance(frames, int) and frames > 0:
            video_seconds = frames / 30.0
    seconds = max(trajectory_seconds, video_seconds or 0.0) if trajectory_seconds is not None else None
    return dict(passed=bool(valid and seconds is not None and np.isfinite(seconds) and (MAX_DATA_SECONDS is None or seconds <= MAX_DATA_SECONDS)), duration_s=seconds, trajectory_duration_s=trajectory_seconds, video_duration_s=video_seconds, maximum_duration_s=MAX_DATA_SECONDS)

def execution_limits(profile, phase, loaded, label):
    precision = phase.startswith(('grasp', 'seat', 'placement_correction', 'release', 'handoff_receiver_', 'handoff_donor_clear', 'retry_putback'))
    if profile == 'compact70':
        limits = dict(joint_speed=1.4, ee_speed=0.12) if precision else dict(joint_speed=1.8, ee_speed=0.32) if loaded else COMPACT_LIMITS.copy()
        if phase == 'handoff_receiver_approach' and (not loaded):
            limits = dict(joint_speed=1.8, ee_speed=0.24)
        if loaded and label == 'beam':
            limits = dict(joint_speed=min(limits['joint_speed'], 1.2), ee_speed=min(limits['ee_speed'], 0.2))
    else:
        limits = (CONTACT_LIMITS if precision else CARRY_LIMITS if loaded else LIMITS).copy()
        if loaded and label == 'beam':
            limits = dict(joint_speed=min(limits['joint_speed'], 0.8), ee_speed=min(limits['ee_speed'], 0.14))
    return limits

def pose_motion_states(states, previous, dt):
    """Measure actual world motion; retain SDK velocities in the raw recordings."""
    if dt <= 0:
        raise ValueError('Motion measurement requires a positive sample interval')
    out = {}
    for (label, s) in states.items():
        before = previous[label]
        value = dict(s)
        value['linear_velocity'] = (np.asarray(s['position']) - before['position']) / dt
        value['angular_velocity'] = Rotation.from_matrix(np.asarray(s['rotation']) @ np.asarray(before['rotation']).T).as_rotvec() / dt
        out[label] = value
    return out

def evaluate_stability_window(history):
    """Bound motion over the complete stable window, in addition to frame speeds."""
    if not history:
        return {'passed': False, 'checks': {}, 'limits': STABILITY_WINDOW_LIMITS}
    checks = {}
    for label in LABELS:
        p = np.array([s[label]['position'] for s in history])
        r = Rotation.from_matrix([s[label]['rotation'] for s in history])
        position = float(np.max(np.linalg.norm(p - p[0], axis=1)))
        angle = float(np.degrees((r[0].inv() * r).magnitude().max()))
        checks[label] = {'position_excursion_m': position, 'orientation_excursion_deg': angle, 'passed': position <= STABILITY_WINDOW_LIMITS['position_excursion_m'] and angle <= STABILITY_WINDOW_LIMITS['orientation_excursion_deg']}
    return {'passed': all((s['passed'] for s in checks.values())), 'checks': checks, 'limits': STABILITY_WINDOW_LIMITS}

def rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            r = np.eye(3)[:, perm] * signs
            if np.linalg.det(r) > 0.99:
                out.append(r)
    return out

def dimensions_in_world(dimensions, rotation):
    return np.abs(rotation) @ np.asarray(dimensions)

def plan_targets(initial, dimensions, table_z=TABLE_Z, *, yaw_deg=0.0):
    """Destination only: no edits to the source arrangement or calibrated layouts."""
    from forward_workspace import TOWER_CENTER
    center = TOWER_CENTER.copy()
    d = {k: np.asarray(v, float) for (k, v) in dimensions.items()}
    r = {k: np.eye(3) for k in LABELS}
    for name in ['arch_red', 'arch_blue']:
        r[name] = np.eye(3)
    best = None
    for (ra, rb) in itertools.product(rotations(), repeat=2):
        (da, db) = (dimensions_in_world(d['support_a'], ra), dimensions_in_world(d['support_b'], rb))
        gap = abs(d['arch_red'][2] + da[2] - d['arch_blue'][2] - db[2])
        score = gap + 5e-05 * (Rotation.from_matrix(ra).magnitude() + Rotation.from_matrix(rb).magnitude())
        if best is None or score < best[0]:
            best = (score, ra, rb, gap)
    (_, r['support_a'], r['support_b'], level_gap) = best
    if level_gap > 0.002:
        raise ValueError(f'Support tops differ by {level_gap:.4f}m; geometry needs review')
    size = {k: dimensions_in_world(d[k], r[k]) for k in LABELS}
    separation = (size['arch_red'][0] + size['arch_blue'][0]) / 2 + BASE_PICK_CLEARANCE_M
    targets = {}
    for (label, sgn) in [('arch_red', -1), ('arch_blue', 1)]:
        targets[label] = {'position': np.r_[center + [sgn * separation / 2, 0], table_z + size[label][2] / 2], 'rotation': r[label]}
    for (label, base) in [('support_a', 'arch_red'), ('support_b', 'arch_blue')]:
        pos = targets[base]['position'].copy()
        pos[2] += size[base][2] / 2 + size[label][2] / 2
        targets[label] = {'position': pos, 'rotation': r[label]}
    top = max((targets[k]['position'][2] + size[k][2] / 2 for k in ['support_a', 'support_b']))
    targets['beam'] = {'position': np.r_[center, top + size['beam'][2] / 2], 'rotation': r['beam']}
    targets['top'] = {'position': np.r_[center, top + size['beam'][2] + size['top'][2] / 2], 'rotation': r['top']}
    check = evaluate_structure(targets, d, table_z, require_stability=False)
    if not check['structure_passed']:
        raise ValueError('Target geometry does not form supported human tower: ' + str(check))
    if yaw_deg:
        rg = Rotation.from_euler('z', yaw_deg, degrees=True).as_matrix()
        anchor = np.r_[center, table_z]
        for target in targets.values():
            target['position'] = anchor + rg @ (target['position'] - anchor)
            target['rotation'] = rg @ target['rotation']
    return targets

def polygon(p, r, d):
    vertices = np.array(list(itertools.product([-1, 1], repeat=3))) * np.asarray(d) / 2
    points = np.unique((vertices @ np.asarray(r).T + np.asarray(p))[:, :2], axis=0)
    return points[ConvexHull(points).vertices]

def polygon_area(points):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        return 0.0
    points = points - points[0]
    return float(abs(np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1))) / 2)

def intersection_area(subject, clip):
    """Float64 convex polygon clipping for millimetre-scale support footprints.

 Both polygons are counter-clockwise. Keep double precision throughout;
 OpenCV's float32 intersection is unstable for these nearly parallel edges.
 """
    subject = np.asarray(subject, dtype=np.float64)
    clip = np.asarray(clip, dtype=np.float64)
    origin = clip[0].copy()
    output = subject - origin
    clip = clip - origin
    for (a, b) in zip(clip, np.roll(clip, -1, axis=0)):
        if len(output) == 0:
            return 0.0
        edge = b - a
        incoming = output
        points = []
        for (p, q) in zip(incoming, np.roll(incoming, -1, axis=0)):
            dp = edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])
            dq = edge[0] * (q[1] - a[1]) - edge[1] * (q[0] - a[0])
            inside_p = dp >= -1e-14
            inside_q = dq >= -1e-14
            if inside_p:
                points.append(p)
            if inside_p != inside_q and abs(dp - dq) > 1e-18:
                points.append(p + (q - p) * dp / (dp - dq))
        output = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return polygon_area(output)

def bounds(state, d):
    p = np.asarray(state['position'])
    r = np.asarray(state['rotation'])
    h = dimensions_in_world(d, r) / 2
    return (p - h, p + h)

def evaluate_structure(states, dimensions, table_z=TABLE_Z, *, require_stability=True, targets=None):
    checks = {}
    d = {k: np.asarray(v, float) for (k, v) in dimensions.items()}
    if set(states) != set(LABELS):
        return {'success': False, 'structure_passed': False, 'missing_objects': sorted(set(LABELS) - set(states))}
    boxes = {k: bounds(states[k], d[k]) for k in LABELS}
    for k in LABELS:
        s = states[k]
        r = np.asarray(s['rotation'])
        orientation = 0.0
        if targets is not None:
            orientation = float(np.degrees(Rotation.from_matrix(r @ targets[k]['rotation'].T).magnitude()))
        else:
            orientation = float(np.degrees(np.arccos(np.clip(np.max(np.abs(r[2])), 0, 1))))
        poserr = 0.0 if targets is None else float(np.linalg.norm(np.asarray(s['position'])[:2] - targets[k]['position'][:2]))
        speed = float(np.linalg.norm(s.get('linear_velocity', [0, 0, 0])))
        angular = float(np.linalg.norm(s.get('angular_velocity', [0, 0, 0])))
        checks[k] = {'position_error_xy_m': poserr, 'orientation_error_deg': orientation, 'speed_m_s': speed, 'angular_speed_rad_s': angular, 'pose_passed': bool(poserr <= 0.003 and orientation <= 4.0), 'stable': bool(speed <= 0.008 and angular <= 0.15), 'supports': []}
        if not SUPPORTS[k]:
            checks[k]['table_gap_m'] = float(boxes[k][0][2] - table_z)
            checks[k]['support_passed'] = abs(checks[k]['table_gap_m']) <= 0.002
        else:
            for base in SUPPORTS[k]:
                gap = float(boxes[k][0][2] - boxes[base][1][2])
                footprint = polygon(s['position'], r, d[k])
                base_footprint = polygon(states[base]['position'], states[base]['rotation'], d[base])
                area = intersection_area(footprint, base_footprint)
                denom = min(polygon_area(footprint), polygon_area(base_footprint))
                fraction = float(area / max(denom, 1e-12))
                required = 0.25 if k == 'beam' else 0.5 if k.startswith('support_') else 0.8
                checks[k]['supports'].append({'label': base, 'gap_m': gap, 'overlap_fraction': fraction, 'passed': bool(abs(gap) <= 0.002 and fraction >= required)})
            checks[k]['support_passed'] = all((x['passed'] for x in checks[k]['supports']))
    structure = all((c['pose_passed'] and c['support_passed'] for c in checks.values()))
    stable = all((c['stable'] for c in checks.values()))
    return {'success': bool(structure and (stable or not require_stability)), 'structure_passed': bool(structure), 'stable': stable, 'checks': checks, 'layer_counts': [2, 2, 1, 1], 'contract_version': 'icl015_human_tower_v2_pose_stability'}
