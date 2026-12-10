"""Fresh native joint routes to already solved native pose endpoints.

The cached endpoint is only a goal hint. Every candidate is solved again by
cuRobo against the current held-tool world and checked with full tool geometry.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib, json, time
import numpy as np
from scipy.spatial.transform import Rotation
from .repair_policy import validate_bounded_path, planned_motion_seconds

def prefer_checked_native_branch(backend, index, current, position, orientation, phase, original, check):
    env = backend.env
    kine = env.arms[index].kine
    dt = env.physics_dt
    speed = env.motion_speed
    baseline = planned_motion_seconds(original, kine, dt, speed, phase)
    if baseline < 1.0:
        return original
    goals = []
    for entry in reversed(getattr(backend, '_pose_cache', [])):
        if entry['arm'] != index or entry['carried'] != 'mallet':
            continue
        goal = np.asarray(entry['path'][-1])
        pose = kine.fk(goal)
        if np.linalg.norm(pose[:3, 3] - position) > 0.001:
            continue
        if Rotation.from_matrix(orientation @ pose[:3, :3].T).magnitude() > np.deg2rad(0.5):
            continue
        if any((np.max(np.abs(goal - old)) < 1e-05 for old in goals)):
            continue
        goals.append(goal.copy())
    goals.sort(key=lambda q: np.max(np.abs(q - current)))
    records = env.result.setdefault('native_branch_search', [])
    for goal in goals[:3]:
        probe = 'route_probe_' + phase + '_branch'
        backend.refresh(index, 'mallet', probe)
        scene = json.dumps(backend.active_scene, sort_keys=True, separators=(',', ':'))
        scene_hash = hashlib.sha256(scene.encode()).hexdigest()
        started = time.monotonic()
        try:
            result = backend.planner.plan_joint(np.asarray(current).copy(), goal.copy())
            diagnostic = dict(arm=index, phase=probe, plan_type='joint', carried_object='mallet', start_joints_rad=np.asarray(current).tolist(), goal_joints_rad=goal.tolist(), status=result.get('status'), elapsed_s=time.monotonic() - started, scene_sha256=scene_hash, trajectory_source='curobo_joint_solve')
            with (env.args.output_dir / 'curobo_planner_calls.jsonl').open('a') as stream:
                stream.write(json.dumps(diagnostic) + '\n')
            with (env.args.output_dir / 'curobo_scene_snapshots.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(scene_sha256=scene_hash, scene=backend.active_scene)) + '\n')
            if result.get('status') != 'Success':
                raise RuntimeError('native held-object joint route failed')
            path = validate_bounded_path(np.asarray(result['position']), phase)
            if np.max(np.abs(path[0] - current)) > 0.03:
                raise RuntimeError('native branch start differs from measured joints')
            pose = kine.fk(path[-1])
            residual = float(np.linalg.norm(pose[:3, 3] - position))
            if residual > 0.001 or Rotation.from_matrix(orientation @ pose[:3, :3].T).magnitude() > np.deg2rad(0.5):
                raise RuntimeError('native branch endpoint misses target')
            check(index, path, probe)
            check(index, path, phase)
            seconds = planned_motion_seconds(path, kine, dt, speed, phase)
            records.append(dict(phase=phase, baseline_seconds=baseline, candidate_seconds=seconds, position_residual_m=residual, passed=True, selected=seconds + 0.1 < baseline))
            if seconds + 0.1 >= baseline:
                continue
            selected = dict(diagnostic, phase=phase, trajectory_source='reused_verified_curobo_joint_solution', source_phase=probe)
            with (env.args.output_dir / 'curobo_planner_calls.jsonl').open('a') as stream:
                stream.write(json.dumps(selected) + '\n')
            with (env.args.output_dir / 'curobo_nominal_paths.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(arm=index, phase=phase, plan_type='joint', positions_rad=path.tolist(), carried_object='mallet', source_phase=probe)) + '\n')
            env.result.setdefault('native_joint_retargets', []).append(dict(phase=phase, arm=index, position_residual_m=residual, source='fresh cuRobo joint solve; cached native endpoint only', previous_seconds=baseline, selected_seconds=seconds, current_world_sha256=scene_hash))
            return path
        except RuntimeError as exc:
            if any((t in str(exc).lower() for t in ('out of memory', 'cuda error', 'illegal memory'))):
                raise
            records.append(dict(phase=phase, passed=False, error=str(exc)[:500]))
    return original
