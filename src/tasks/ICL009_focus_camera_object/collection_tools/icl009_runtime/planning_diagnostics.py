import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation


def numeric_summary(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    values = np.asarray(value)
    finite = np.isfinite(values)
    summary = {"shape": list(values.shape), "finite": bool(finite.all())}
    if values.size and finite.any():
        summary.update(minimum=float(values[finite].min()), maximum=float(values[finite].max()),
                       positive_count=int(np.count_nonzero(values[finite] > 0)))
        safe = np.where(finite, np.abs(values), -1)
        summary["peak_index"] = list(np.unravel_index(int(safe.argmax()), values.shape))
        summary["peak_index"] = [int(index) for index in summary["peak_index"]]
    if values.size <= 32 and finite.all():
        summary["values"] = values.tolist()
    return summary


def metrics_summary(metrics, rows=None):
    collection = metrics.costs_and_constraints
    result = {}
    for include_hybrid, label in ((False, "hard_feasible"), (True, "including_hybrid_feasible")):
        feasible = collection.get_feasible(include_all_hybrid=include_hybrid, sum_horizon=True)
        if rows is not None and hasattr(feasible, "shape") and feasible.ndim:
            feasible = feasible[:rows]
        result[label] = numeric_summary(feasible)
    for group in ("constraints", "hybrid_costs_constraints"):
        terms = getattr(collection, group)
        result[group] = {
            name: numeric_summary(value[:rows] if rows is not None else value)
            for name, value in zip(terms.names, terms.values)
        }
    state = getattr(metrics, "state", None)
    joints = getattr(state, "joint_state", None)
    result["trajectory_dt"] = numeric_summary(getattr(joints, "dt", None))
    return result


def sphere_box_clearances(spheres, scene, proxies):
    spheres = np.asarray(spheres, dtype=float).reshape(-1, 4)
    records = []
    for name, box in scene.get("cuboid", {}).items():
        pose = np.asarray(box["pose"], dtype=float)
        rotation = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        local = (spheres[:, :3] - pose[:3]) @ rotation
        offset = np.abs(local) - np.asarray(box["dims"], dtype=float) / 2
        distances = (np.linalg.norm(np.maximum(offset, 0), axis=1)
                     + np.minimum(offset.max(axis=1), 0) - spheres[:, 3])
        for index in np.flatnonzero(spheres[:, 3] >= 0):
            records.append({"sphere_index": int(index), "obstacle": name,
                            "object": proxies.get(name, {}).get("object", name),
                            "clearance_m": float(distances[index])})
    records.sort(key=lambda record: record["clearance_m"])
    return {"nearest_pairs": records[:12],
            "overlap_pair_count": sum(record["clearance_m"] < 0 for record in records),
            "scope": "Actual planner spheres versus active cuboids; not full-mesh or continuous-path proof. Solver constraint metrics determine feasibility."}


class PlannerDiagnostics:
    def __init__(self, backend, index, current, goal, phase, kind):
        self.backend = backend
        self.enabled = backend.planning_diagnostics_enabled
        self.index = index
        self.current = current
        self.goal = goal
        self.hooks = []
        self.record = {"arm": index, "phase": phase, "kind": kind, "events": [],
                       "start_joints_rad": np.asarray(current).tolist(),
                       "goal_joints_rad": None if goal is None else np.asarray(goal).tolist()}

    def event(self, label, operation):
        if len(self.record["events"]) >= 80:
            self.record["events_truncated"] = True
            return
        try:
            value = operation()
        except Exception as error:
            value = {"diagnostic_error": f"{type(error).__name__}: {error}"}
        self.record["events"].append({"type": label, "data": value})

    def patch(self, instance, name, factory):
        original = getattr(instance, name)
        previous = vars(instance).get(name)
        self.hooks.append((instance, name, name in vars(instance), previous))
        setattr(instance, name, factory(original))

    def metric_hook(self, label):
        def factory(original):
            def wrapped(*args, **kwargs):
                result = original(*args, **kwargs)
                self.event(label, lambda: metrics_summary(result))
                return result
            return wrapped
        return factory

    def result_hook(self, label):
        def factory(original):
            def wrapped(*args, **kwargs):
                result = original(*args, **kwargs)
                self.event(label, lambda: {name: numeric_summary(getattr(result, name, None))
                           for name in ("success", "position_error", "rotation_error",
                                        "maximum_trajectory_dt", "minimum_trajectory_dt", "solve_time")})
                return result
            return wrapped
        return factory

    def graph_endpoints(self, starts, goals):
        import torch

        graph = self.backend.planner.motion_planner.graph_planner
        samples = torch.cat((starts, goals), dim=0).clone()
        if samples.shape[0] > graph.config.feasibility_buffer_size:
            raise ValueError("Endpoint diagnostic exceeds graph feasibility buffer")
        rollout = graph.feasibility_rollout
        name = "compute_metrics_from_action"
        original = getattr(rollout, name)
        had_instance_value = name in vars(rollout)
        previous = vars(rollout).get(name)
        details = {}

        def capture(*args, **kwargs):
            metrics = original(*args, **kwargs)
            details["constraints"] = metrics_summary(metrics, rows=samples.shape[0])
            return metrics

        setattr(rollout, name, capture)
        try:
            feasible = graph.check_samples_feasibility(samples).reshape(-1)
            details["start_feasible"] = numeric_summary(feasible[:starts.shape[0]])
            details["goal_feasible"] = numeric_summary(feasible[starts.shape[0]:])
        finally:
            if had_instance_value:
                setattr(rollout, name, previous)
            else:
                delattr(rollout, name)
        return details

    def graph_hook(self, original):
        def wrapped(starts, goals, *args, **kwargs):
            self.event("graph_endpoints", lambda: self.graph_endpoints(starts, goals))
            result = original(starts, goals, *args, **kwargs)
            self.event("graph_search", lambda: {
                name: numeric_summary(getattr(result, name, None))
                for name in ("success", "valid_query", "path_length", "solve_time")})
            return result
        return wrapped

    def __enter__(self):
        if not self.enabled:
            return self
        self.started = time.monotonic()
        motion = self.backend.planner.motion_planner
        self.record["graph_enabled"] = motion.graph_planner is not None
        solver = motion.trajopt_solver
        try:
            self.patch(solver.metrics_rollout, "compute_metrics_from_action", self.metric_hook("optimized_constraints"))
            self.patch(solver.additional_metrics_rollouts["interpolated_rollout"],
                       "compute_metrics_from_state", self.metric_hook("interpolated_constraints"))
            self.patch(motion, "plan_pose", self.result_hook("pose_result"))
            self.patch(motion, "plan_cspace", self.result_hook("joint_result"))
            if motion.graph_planner is not None:
                self.patch(motion.graph_planner, "find_path", self.graph_hook)
        except Exception:
            self.restore()
            raise
        return self

    def restore(self):
        for instance, name, existed, previous in reversed(self.hooks):
            if existed:
                setattr(instance, name, previous)
            else:
                delattr(instance, name)
        self.hooks.clear()

    def endpoint_clearances(self, joints):
        planner = self.backend.planner
        state = planner._build_joint_state(joints)
        spheres = planner.motion_planner.compute_kinematics(state).robot_spheres.detach().cpu().numpy()
        proxies = self.backend.env.result.get("native_collision_proxies", {}).get(str(self.index), {})
        return sphere_box_clearances(spheres, self.backend.active_scene, proxies)

    def __exit__(self, error_type, error, traceback):
        if not self.enabled:
            return False
        self.restore()
        self.record.update(elapsed_s=time.monotonic() - self.started,
                           passed=error is None, error=None if error is None else str(error))
        scene = getattr(self.backend, "active_scene", {})
        self.record["scene_sha256"] = hashlib.sha256(
            json.dumps(scene, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.event("start_sphere_clearances", lambda: self.endpoint_clearances(self.current))
        if self.goal is not None:
            self.event("goal_sphere_clearances", lambda: self.endpoint_clearances(self.goal))
        path = Path(self.backend.env.output_dir) / "planning_diagnostics.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(self.record, allow_nan=False) + "\n")
        self.backend.env.result["planning_diagnostics_file"] = path.name
        return False
