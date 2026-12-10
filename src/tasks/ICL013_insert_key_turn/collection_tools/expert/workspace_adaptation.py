"""Bounded human-layout adaptation; source objects and table stay immutable."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
VERSION = 't13_reachable_pair_v1'
COMPACT_VERSION = 't13_compact_pair_v2'
MAX_SHIFT = 0.24
MAX_YAW = 30.0

def transform_layout(source, metadata, shift, yaw, separation_scale=1.0, *, allow_compact=False):
    shift = np.asarray(shift, float)
    if shift.shape != (2,) or not np.isfinite(shift).all() or np.linalg.norm(shift) > MAX_SHIFT + 1e-09:
        raise ValueError('Workspace translation exceeds 24 cm')
    if not np.isfinite(yaw) or abs(yaw) > MAX_YAW:
        raise ValueError('Workspace rotation exceeds 30 degrees')
    minimum_scale = 0.4 if allow_compact else 0.8
    if not np.isfinite(separation_scale) or not minimum_scale <= separation_scale <= 1.0:
        raise ValueError(f'Object separation scale must be in [{minimum_scale}, 1]')
    (layout, meta) = (copy.deepcopy(source), copy.deepcopy(metadata))
    key = next((x for group in layout['Rigid'].values() for x in group if x.get('label') == 'key'))
    lock = meta['padlock_body_pose']
    pivot = (np.array(key['default_pos'][:2]) + np.array(lock['position_m'][:2])) / 2
    rot = Rotation.from_euler('z', yaw, degrees=True)
    r = rot.as_matrix()
    matrix = np.eye(4)
    matrix[:3, :3] = r
    matrix[:2, :2] *= separation_scale
    matrix[:2, 3] = pivot + shift - matrix[:2, :2] @ pivot

    def pose(p, q):
        point = matrix[:3, :3] @ np.asarray(p) + matrix[:3, 3]
        quat = np.roll((rot * Rotation.from_quat(np.roll(q, -1))).as_quat(), 1)
        return (point.tolist(), quat.tolist())
    for group_name in ('Rigid', 'Geometry'):
        for group in layout.get(group_name, {}).values():
            for obj in group:
                if obj.get('label') not in ('key', 'slot') and obj.get('category') != 'key_slot':
                    continue
                (p, q) = pose(obj['default_pos'], obj['default_ori'])
                obj.update(default_pos=p, default_ori=q, qpos=q, rotate_rand=False, rotate_deg=0)
                for (i, name) in enumerate(('xlim', 'ylim', 'zlim')):
                    obj[name] = [p[i], p[i]]
    (p, q) = pose(lock['position_m'], lock['quaternion_wxyz'])
    meta['padlock_body_pose'] = dict(lock, position_m=p, quaternion_wxyz=q)
    adaptation = dict(version=COMPACT_VERSION if allow_compact else VERSION, pair_translation_m=shift.tolist(), pair_yaw_deg=float(yaw), world_transform_4x4=matrix.tolist(), max_translation_m=MAX_SHIFT, max_yaw_deg=MAX_YAW, original_padlock_body_pose=copy.deepcopy(lock), relative_geometry_preserved=separation_scale == 1.0, source_layout_unchanged=True)
    if separation_scale != 1.0:
        adaptation.update(pair_separation_scale=float(separation_scale), object_sizes_unchanged=True)
    if allow_compact:
        adaptation.update(min_pair_separation_scale=0.4, adaptation_policy='explicit compact physical layout; human source and object shapes/orientations retained before shared yaw')
    return (layout, meta, adaptation)

def apply_record(source, metadata, record):
    if record.get('version') not in (VERSION, COMPACT_VERSION):
        raise ValueError('Unknown workspace adaptation version')
    (layout, meta, expected) = transform_layout(source, metadata, record['pair_translation_m'], record['pair_yaw_deg'], record.get('pair_separation_scale', 1.0), allow_compact=record['version'] == COMPACT_VERSION)
    for (key, value) in expected.items():
        if record.get(key) != value:
            raise ValueError(f'Workspace adaptation evidence mismatch: {key}')
    return (layout, meta)

def proposals():
    values = []
    for (dx, dy, yaw) in itertools.product(range(-6, 7), range(-6, 7), (0.0, -15.0, 15.0, -30.0, 30.0)):
        shift = np.array([dx, dy], float) * 0.04
        if np.linalg.norm(shift) <= MAX_SHIFT + 1e-09:
            values.append((float(np.linalg.norm(shift) + 0.002 * abs(yaw)), shift.tolist(), yaw))
    return sorted(values, key=lambda x: (round(x[0], 9), x[1][1], abs(x[1][0]), x[2]))

def workspace_candidates(source, metadata):
    """Trade small layout changes against the X5's central table workspace.

    Keep the original first. A geometric-cost-only budget used to spend all
    attempts near the same unreachable human pose, never testing the useful
    forward translations allowed by the bounds.
    """
    key = next((x for group in source['Rigid'].values() for x in group if x.get('label') == 'key'))
    points = np.array([key['default_pos'][:2], metadata['padlock_body_pose']['position_m'][:2]])
    pivot = points.mean(0)
    values = []
    for (cost, shift, yaw) in proposals():
        r = Rotation.from_euler('z', yaw, degrees=True).as_matrix()[:2, :2]
        for scale in (1.0, 0.9, 0.8):
            moved = (points - pivot) @ r.T * scale + pivot + shift
            penalty = float(np.maximum(moved[:, 1] + 0.08, 0).sum() + np.maximum(-0.3 - moved[:, 1], 0).sum())
            deviation = cost + 0.3 * (1 - scale)
            original = deviation == 0.0
            values.append((not original, deviation + 2 * penalty, deviation, shift, yaw, scale))
    return [(cost, shift, yaw, scale) for (_, _, cost, shift, yaw, scale) in sorted(values, key=lambda x: (x[0], round(x[1], 9), round(x[2], 9), x[3], x[4]))]

def endpoint_ik(kine, position, rotation, seed):
    """Cheap positive IK screen; a rejection is not a proof of impossibility."""

    def residual(q):
        fk = kine.fk(q)
        return np.r_[fk[:3, 3] - position, 0.15 * Rotation.from_matrix(rotation @ fk[:3, :3].T).as_rotvec()]
    bounds = np.array(kine.bounds).T
    for start in (seed, np.array([0.0, 1.0, 1.0, -1.0, 0.0, 0.0]), np.array([0.0, -1.0, -1.0, 1.0, 0.0, 0.0])):
        fit = least_squares(residual, np.clip(start, bounds[0] + 1e-06, bounds[1] - 1e-06), bounds=bounds, max_nfev=70)
        fk = kine.fk(fit.x)
        if np.linalg.norm(fk[:3, 3] - position) < 0.0005 and Rotation.from_matrix(rotation @ fk[:3, :3].T).magnitude() < 0.01:
            return fit.x
    raise RuntimeError('No endpoint IK in bounded workspace screen')

def screen_pair(runtime, metadata, kines, geometry, key_vertices):
    from .grasp_geometry import candidate_grasps
    key = next((x for group in runtime['Rigid'].values() for x in group if x.get('label') == 'key'))
    table = runtime['Table']
    table_z = table['default_pos'][2] + table['scale'][2] / 2
    poses = {'key': (key['default_pos'], key['default_ori']), 'slot': (metadata['padlock_body_pose']['position_m'], metadata['padlock_body_pose']['quaternion_wxyz'])}
    half = np.array(table['scale'][:2]) / 2 - 0.1
    for (p, _) in poses.values():
        if np.any(np.abs(np.array(p[:2]) - table['default_pos'][:2]) > half):
            raise RuntimeError('Adapted objects leave tabletop margin')
    options = {}
    for (label, (p, q)) in poses.items():
        p = np.array(p)
        r = Rotation.from_quat(np.roll(q, -1)).as_matrix()
        valid = []
        for (name, pinch, tool, width) in candidate_grasps(p, r, label):
            grasp = pinch - tool @ np.array([0.151, 0.0, -0.000244])
            approach = grasp - tool[:, 0] * 0.08
            if not all((geometry.audit(grasp - tool[:, 0] * distance, tool, p, r, label, table_z=table_z, key_tip_z=float(np.min(np.array(key_vertices)[:, 2])), grips=grips)['passed'] for (distance, grips) in ((0.08, (0.044,)), (0.04, (0.044,)), (0.0, (0.044, max(0.0, (width - 0.0008) / 2)))))):
                continue
            valid.append((name, grasp, approach, tool))
        options[label] = valid
    for key_arm in (0, 1):
        evidence = {}
        cost = 0.0
        for (label, index) in [('key', key_arm), ('slot', 1 - key_arm)]:
            for (name, grasp, approach, tool) in options[label]:
                try:
                    q = endpoint_ik(kines[index], approach, tool, np.zeros(6))
                    q = endpoint_ik(kines[index], grasp, tool, q)
                    q = endpoint_ik(kines[index], grasp + np.array([0.0, 0.0, (0.095 if r[2, 2] < -0.5 else 0.135) if label == 'slot' else 0.115]), tool, q)
                    evidence[label] = dict(arm=index, candidate=name)
                    cost += float(np.linalg.norm(q))
                    break
                except RuntimeError:
                    continue
            if label not in evidence:
                break
        if len(evidence) == 2:
            return dict(passed=True, objects=evidence, joint_cost=cost, scope='finger geometry and grasp/approach/lift endpoint IK; native full route still required')
    raise RuntimeError('No opposite-hand grasp and lift endpoint pair')

def ranked_candidates(source, metadata, rank):
    if rank >= 6:
        anchors = ((0.0, -0.2), (0.1, -0.2), (-0.1, -0.2))
        anchor = np.array(anchors[(rank - 6) % len(anchors)])
        key = next((x for group in source['Rigid'].values() for x in group if x.get('label') == 'key'))
        points = np.array([key['default_pos'][:2], metadata['padlock_body_pose']['position_m'][:2]])
        pivot = points.mean(0)
        values = []
        for (cost, shift, yaw) in proposals():
            r = Rotation.from_euler('z', yaw, degrees=True).as_matrix()[:2, :2]
            for scale in (0.4, 0.5, 0.6, 0.7):
                moved = (points - pivot) @ r.T * scale + pivot + shift
                if np.linalg.norm(moved[0] - moved[1]) < 0.14:
                    continue
                score = float(np.linalg.norm(moved - anchor, axis=1).max())
                values.append((score, cost + 0.3 * (1 - scale), shift, yaw, scale))
        values.sort(key=lambda x: (round(x[0], 9), round(x[1], 9), x[2], x[3]))
        return ([(cost, shift, yaw, scale) for (_, cost, shift, yaw, scale) in values], (rank - 6) // 3, dict(policy='compact_front_workspace', anchor_xy_m=anchor.tolist(), min_pair_separation_scale=0.4, min_object_center_separation_m=0.14))
    values = workspace_candidates(source, metadata)
    if rank < 3:
        return (values, rank, dict(policy='nearest_source'))
    anchors = ((0.0, -0.22), (0.1, -0.22), (-0.1, -0.22))
    anchor = np.array(anchors[(rank - 3) % len(anchors)])
    key = next((x for group in source['Rigid'].values() for x in group if x.get('label') == 'key'))
    pivot = (np.array(key['default_pos'][:2]) + metadata['padlock_body_pose']['position_m'][:2]) / 2
    values = sorted(values, key=lambda item: (item[3] != 1.0, round(float(np.linalg.norm(pivot + item[1] - anchor)), 9), round(item[0], 9), item[1], item[2]))
    return (values, (rank - 3) // len(anchors), dict(policy='bounded_front_workspace', anchor_xy_m=anchor.tolist()))

def _choose_layout_single(source, metadata, repo, key_vertices, output, rank=0, budget=200):
    import yaml
    from core.common.asset_paths import robot_asset_paths
    from core.common.x5_kinematics import X5Kinematics
    from .grasp_geometry import GripperGeometry
    from .key_stand import supported_key_layout
    cfg = yaml.safe_load((Path(repo) / 'env_cfg/robot/dual_x5.yml').read_text())['robots']
    urdf = robot_asset_paths(repo)['urdf']
    kines = [X5Kinematics(urdf, c['default_root_pos'], c['default_root_rot']) for c in cfg]
    geometry = GripperGeometry(repo)
    trials = []
    found = 0
    (candidates, selection_rank, search_policy) = ranked_candidates(source, metadata, rank)
    for (cost, shift, yaw, separation) in candidates[:budget]:
        (layout, meta, record) = transform_layout(source, metadata, shift, yaw, separation, allow_compact=rank >= 6)
        (runtime, stand) = supported_key_layout(layout, key_vertices)
        audit = dict(cost=cost, shift_m=shift, yaw_deg=yaw, separation_scale=separation, passed=False)
        try:
            from .recovery_geometry import visible_reset
            view = visible_reset(runtime, meta, key_vertices, stand)
            evidence = screen_pair(runtime, meta, kines, geometry, key_vertices)
            evidence['reset_view_screen'] = view
            audit.update(passed=True, evidence=evidence)
        except (RuntimeError, ValueError) as exc:
            audit['reason'] = str(exc)
        trials.append(audit)
        Path(output).write_text(json.dumps(dict(version=VERSION, rank=rank, trials=trials), indent=2) + '\n')
        print(f"[T13 workspace] candidate={len(trials)} shift={shift} yaw={yaw} passed={audit['passed']}", flush=True)
        if audit['passed']:
            if found == selection_rank:
                record.update(endpoint_screen=evidence, candidate_cost=cost, candidate_rank=rank, workspace_search_policy=search_policy)
                return (runtime, meta, stand, record)
            found += 1
    raise RuntimeError(f'No workspace candidate rank {rank} within {min(budget, len(proposals()))} bounded candidates')

def choose_layout(source, metadata, repo, key_vertices, output, rank=0, budget=200):
    """Compact spacing is optional: close source pairs can require rigid shifts.

    Each fallback retains source identity, the same geometric bounds, endpoint
    screen and strict visibility. Native complete-route validation still follows.
    """
    failures = []
    ranks = [rank] + ([3, 4, 5] if rank >= 6 else [])
    for actual_rank in ranks:
        try:
            (runtime, meta, stand, record) = _choose_layout_single(source, metadata, repo, key_vertices, output, rank=actual_rank, budget=budget)
            record.update(requested_candidate_rank=rank, workspace_fallbacks=failures)
            audit = _public_loads(Path(output).read_text())
            audit.update(requested_rank=rank, fallbacks=failures)
            Path(output).write_text(json.dumps(audit, indent=2) + '\n')
            return (runtime, meta, stand, record)
        except RuntimeError as exc:
            failures.append(dict(rank=actual_rank, error=str(exc)))
    raise RuntimeError('No bounded visible reachable workspace: ' + str(failures))
