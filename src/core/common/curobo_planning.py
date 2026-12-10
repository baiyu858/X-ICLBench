"""Shared X5 cuRobo planning, diagnostics and waypoint-preserving resampling.

Subclasses provide scene(index, carried, phase). No IK/interpolation planner fallback.
CUDA and RoboDojo imports are delayed until an actual planning call.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import json
import time
import numpy as np
from scipy.spatial.transform import Rotation

def quaternion(matrix):
    return np.roll(Rotation.from_matrix(matrix).as_quat(), 1).tolist()

def resample_path(path, minimum_steps):
    """Stretch a cuRobo trajectory while retaining every optimized waypoint."""
    path = np.asarray(path, float)
    if path.ndim != 2 or path.shape[1] != 6 or (not len(path)) or (not np.isfinite(path).all()):
        raise RuntimeError('Invalid cuRobo six-joint trajectory')
    if len(path) == 1:
        return np.repeat(path, max(1, minimum_steps), axis=0)
    intervals = max(len(path) - 1, minimum_steps)
    knots = np.floor(np.linspace(0, intervals, len(path))).astype(int)
    return np.column_stack([np.interp(np.arange(intervals + 1), knots, path[:, j]) for j in range(6)])

class CuroboPlanningBackend:
    """Plan from measured joints against the caller's current scene and mount."""

    def refresh(self, index, carried, phase=None):
        from curobo.scene import Scene
        self.active_scene = self.scene(index, carried, phase)
        self.planner.motion_planner.update_world(Scene.create(self.active_scene))

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        self.refresh(index, carried, phase)
        start = time.monotonic()
        cfg = self.env.configs[index]
        goal = np.asarray(position).tolist() + quaternion(orientation)
        scene = json.dumps(self.active_scene, sort_keys=True, separators=(',', ':'))
        mount = cfg['default_root_pos'] + cfg['default_root_rot']
        cache = getattr(self, '_pose_cache', [])
        matched = next((entry for entry in reversed(cache) if entry['arm'] == index and entry['carried'] == carried and (entry['scene'] == scene) and (entry['mount'] == mount) and np.allclose(entry['current'], current, atol=1e-07, rtol=0.0) and np.allclose(entry['position'], position, atol=1e-09, rtol=0.0) and np.allclose(entry['orientation'], orientation, atol=1e-09, rtol=0.0)), None)
        diagnostic_retry = False
        if matched is not None:
            result = {'status': 'Success', 'position': matched['path'].copy()}
        else:
            result = self.planner.plan_path(current, goal, mount)
            if result.get('status') != 'Success':
                retry = self.planner.plan_path(np.asarray(current).copy(), goal, mount)
                if retry.get('status') == 'Success':
                    result = retry
                    diagnostic_retry = True
        diagnostic = {'arm': index, 'phase': phase, 'start_joints_rad': np.asarray(current).tolist(), 'goal_pose_wxyz': goal, 'status': result.get('status'), 'elapsed_s': time.monotonic() - start, 'carried_object': carried, 'diagnostics': result.get('diagnostics'), 'retry_succeeded': diagnostic_retry, 'trajectory_source': 'reused_curobo_solution' if matched is not None else 'curobo_solve', 'scene_sha256': hashlib.sha256(scene.encode()).hexdigest()}
        if matched is None:
            with (self.env.args.output_dir / 'curobo_scene_snapshots.jsonl').open('a') as stream:
                stream.write(json.dumps({'scene_sha256': diagnostic['scene_sha256'], 'scene': self.active_scene}) + '\n')
        with (self.env.args.output_dir / 'curobo_planner_calls.jsonl').open('a') as stream:
            stream.write(json.dumps(diagnostic) + '\n')
        if result.get('status') != 'Success':
            raise RuntimeError(f'{phase}: cuRobo pose planning failed for arm {index}; {diagnostic}')
        path = np.asarray(result['position'], float)
        if path.ndim != 2 or path.shape[1] != 6 or (not len(path)) or (not np.isfinite(path).all()):
            raise RuntimeError(f'{phase}: invalid cuRobo pose trajectory')
        if np.max(np.abs(path[0] - current)) > 0.03:
            raise RuntimeError(f'{phase}: cuRobo path does not start at current joints')
        if matched is None:
            cache.append({'arm': index, 'carried': carried, 'scene': scene, 'mount': list(mount), 'current': np.asarray(current).copy(), 'position': np.asarray(position).copy(), 'orientation': np.asarray(orientation).copy(), 'path': path.copy()})
            self._pose_cache = cache
        with (self.env.args.output_dir / 'curobo_nominal_paths.jsonl').open('a') as stream:
            stream.write(json.dumps({'arm': index, 'phase': phase, 'positions_rad': path.tolist(), 'carried_object': carried}) + '\n')
        return path

    def plan_joints(self, index, current, goal, phase):
        """Plan an empty-hand return to a previously reached configuration."""
        self.refresh(index, None)
        start = time.monotonic()
        result = self.planner.plan_joint(current, goal)
        if result.get('status') != 'Success':
            retry = self.planner.plan_joint(np.asarray(current).copy(), np.asarray(goal).copy())
            if retry.get('status') == 'Success':
                result = retry
        scene = json.dumps(self.active_scene, sort_keys=True, separators=(',', ':'))
        diagnostic = {'arm': index, 'phase': phase, 'plan_type': 'joint', 'start_joints_rad': np.asarray(current).tolist(), 'goal_joints_rad': np.asarray(goal).tolist(), 'status': result.get('status'), 'elapsed_s': time.monotonic() - start, 'diagnostics': result.get('diagnostics'), 'scene_sha256': hashlib.sha256(scene.encode()).hexdigest()}
        with (self.env.args.output_dir / 'curobo_planner_calls.jsonl').open('a') as stream:
            stream.write(json.dumps(diagnostic) + '\n')
        with (self.env.args.output_dir / 'curobo_scene_snapshots.jsonl').open('a') as stream:
            stream.write(json.dumps({'scene_sha256': diagnostic['scene_sha256'], 'scene': self.active_scene}) + '\n')
        if result.get('status') != 'Success':
            raise RuntimeError(f'{phase}: cuRobo joint planning failed for arm {index}; {diagnostic}')
        path = np.asarray(result['position'], float)
        if path.ndim != 2 or path.shape[1] != 6 or (not len(path)) or (not np.isfinite(path).all()) or (np.max(np.abs(path[0] - current)) > 0.03) or (np.max(np.abs(path[-1] - goal)) > 0.03):
            raise RuntimeError(f'{phase}: invalid cuRobo joint trajectory or endpoints')
        with (self.env.args.output_dir / 'curobo_nominal_paths.jsonl').open('a') as stream:
            stream.write(json.dumps({'arm': index, 'phase': phase, 'plan_type': 'joint', 'positions_rad': path.tolist(), 'carried_object': None}) + '\n')
        return path
