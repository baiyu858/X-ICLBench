"""Whole-row IK hints and finite search scheduling; never execution trajectories."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time
import os
import numpy as np
from scipy.spatial.transform import Rotation
from .repair_policy import local_pose_estimate

def rank_pickup_pairs(episode, candidates, seconds=75.0, preferred_arm=None):
    """Prioritize grasps whose fixed wrist can reach both ends of the key row.

    CPU estimates only rank candidates. All poses and every motion still require
    native collision planning and physical acceptance. No candidate is removed.
    """
    pairs = [(candidate, arm) for candidate in candidates for arm in sorted(episode.arms, key=lambda a: np.linalg.norm(a.pose()[0] - candidate[4]))]
    if not episode.arms or not hasattr(episode.arms[0], 'kine') or (not hasattr(episode, 'initial_pose')):
        return sorted(pairs, key=lambda pair: pair[1].index != preferred_arm) if preferred_arm is not None else pairs
    if getattr(episode, 'diverse_pickup_search', False):
        distances = list(dict.fromkeys((c[0] for c in candidates)))
        tilts = list(dict.fromkeys((c[2] for c in candidates)))
        pairs.sort(key=lambda pair: (tilts.index(pair[0][2]), distances.index(pair[0][0]), pair[0][1] < 0, pair[1].index))
    deadline = time.monotonic() + seconds
    ranked = []
    for (order, (candidate, arm)) in enumerate(pairs):
        if time.monotonic() >= deadline or order >= 64:
            ranked.extend(((3, 4, float('inf'), i, pair) for (i, pair) in enumerate(pairs[order:], order)))
            break
        (distance, sign, tilt, rotation, tool) = candidate
        (p, mallet_rotation) = episode.initial_pose
        relative = rotation.T @ (p - tool)
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        pickup_q = local_pose_estimate(arm.kine, tool, rotation, current, max_nfev=48)
        approach_q = local_pose_estimate(arm.kine, tool - 0.04 * rotation[:, 0], rotation, current if pickup_q is None else pickup_q, max_nfev=48)
        pickup_missed = int(pickup_q is None) + int(approach_q is None)
        best = (3, float('inf'))
        options = list(episode.strike_candidates(episode.keys[0]['key'], mallet_rotation[:, 1], rotation))
        options.sort(key=lambda option: Rotation.from_matrix(option[2] @ rotation.T).magnitude())
        shortlist = options[:4] + [option for option in options if option[0] in (30, 45) and abs(option[1]) in (75, 110)]
        for (_, _, orientation) in shortlist[:12]:
            q = current.copy()
            missed = 0
            travel = 0.0
            for key in (episode.keys[0], episode.keys[-1]):
                target = episode.key_target(key)[1] - orientation @ relative
                estimate = local_pose_estimate(arm.kine, target, orientation, q, max_nfev=32)
                if estimate is None:
                    missed += 1
                    continue
                travel += float(np.max(np.abs(estimate - q)))
                q = estimate
            turn = float(Rotation.from_matrix(orientation @ rotation.T).magnitude())
            best = min(best, (missed, travel + 2.0 * turn))
        ranked.append((pickup_missed, *best, order, (candidate, arm)))
        episode.result.setdefault('pickup_endpoint_priority', []).append(dict(arm=arm.index, grasp_offset_m=distance * episode.scale, jaw_sign=sign, tilt_deg=tilt, estimated_unresolved_pickup_poses=pickup_missed, estimated_unresolved_endpoints=best[0], estimated_cost=best[1], scope='priority only; no IK trajectory executed or collision check bypassed'))
    ranked.sort(key=lambda row: row[:4])
    import os
    offset = int(os.environ.get('ICL057_SEARCH_PASS', '0')) * 8 % max(1, len(ranked))
    ranked = ranked[offset:] + ranked[:offset]
    if preferred_arm is not None:
        ranked.sort(key=lambda row: row[4][1].index != preferred_arm)
    return [row[4] for row in ranked]

def rank_release_candidates(arm, current, candidates, initial_p, result, seconds=20.0):
    """Use endpoint IK to prioritize reachable release poses, retaining all."""
    if not hasattr(arm.kine, 'bounds'):
        return candidates
    deadline = time.monotonic() + seconds
    ranked = []
    for (order, candidate) in enumerate(candidates):
        if order >= 64 or time.monotonic() >= deadline:
            ranked.extend(((2, float('inf'), i, item) for (i, item) in enumerate(candidates[order:], order)))
            break
        (head, tool, rotation) = candidate
        q = local_pose_estimate(arm.kine, tool + [0, 0, 0.02], rotation, current, max_nfev=32)
        distance = float(np.linalg.norm(head[:2] - initial_p[:2]))
        cost = float('inf') if q is None else float(np.max(np.abs(q - current)))
        ranked.append((q is None, cost + 0.5 * distance, order, candidate))
        result.setdefault('release_candidate_priority', []).append(dict(head_m=head.tolist(), estimated_reachable=q is not None, estimated_joint_travel_rad=None if q is None else cost, scope='priority only; every route still needs native collision planning'))
    ranked.sort(key=lambda row: row[:3])
    offset = int(os.environ.get('ICL057_RELEASE_PASS', '0')) * 4 % max(1, len(ranked))
    ranked = ranked[offset:] + ranked[:offset]
    return [row[3] for row in ranked]

def endpoint_hint(kine, target, orientation, seed):
    estimate = local_pose_estimate(kine, target, orientation, seed, max_nfev=32)
    if estimate is None:
        neutral = np.array([0.0, 1.0, 1.5, -1.5, 0.0, 0.0])
        estimate = local_pose_estimate(kine, target, orientation, neutral, max_nfev=48)
    return estimate

def rank_strike_candidates(arm, current, above, center, relative, options, previous=None, seconds=3.0, future_targets=()):
    """Order by both endpoint IK hints; retain every option for native solving."""
    if not hasattr(arm.kine, 'bounds'):
        return sorted(options, key=lambda row: row[:2] != previous) if previous is not None else options
    deadline = time.monotonic() + seconds
    ranked = []
    for (order, (tilt, yaw, orientation)) in enumerate(options):
        if time.monotonic() >= deadline:
            ranked.extend(((3, 3, float('inf'), 1, i, item) for (i, item) in enumerate(options[order:], order)))
            break
        q = np.asarray(current).copy()
        missed = 0
        travel = 0.0
        for target in (above, center):
            estimate = endpoint_hint(arm.kine, target - orientation @ relative, orientation, q)
            if estimate is None:
                missed += 1
                continue
            travel += float(np.max(np.abs(estimate - q)))
            q = estimate
        future_missed = 0
        future_travel = 0.0
        for target in future_targets:
            estimate = endpoint_hint(arm.kine, target - orientation @ relative, orientation, q)
            if estimate is None:
                future_missed += 1
            else:
                future_travel += float(np.max(np.abs(estimate - q)))
        ranked.append((missed, future_missed, travel + 0.25 * future_travel, (tilt, yaw) != previous, order, (tilt, yaw, orientation)))
    ranked.sort(key=lambda row: row[:5])
    return [row[5] for row in ranked]
