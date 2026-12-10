"""Combine verified exchange, compatible release and identical checked descent execution."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from .runtime_v53 import Episode as BaseEpisode
from .runtime_v23 import fatal_planning_error

class Episode(BaseEpisode):

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        original = self.curobo_backend.plan_pose

        def checked(index, q, position, rotation, phase, carried=None):
            if index != arm.index or carried != label or phase != 'lower_into_bin':
                return original(index, q, position, rotation, phase, carried)
            try:
                route = original(index, q, position, rotation, phase, carried)
                self.verify_carried_path(arm, label, route, offset, relative, phase)
                return route
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                reason = str(exc)
            origin = arm.kine.fk(q)
            delta = Rotation.from_matrix(rotation @ origin[:3, :3].T).as_rotvec()
            count = max(2, int(np.ceil(np.linalg.norm(np.asarray(position) - origin[:3, 3]) / 0.012)))
            paths = []
            last = q
            for f in np.linspace(0.0, 1.0, count + 1)[1:]:
                self.check_time_budget()
                target = origin[:3, 3] + f * (np.asarray(position) - origin[:3, 3])
                target_r = Rotation.from_rotvec(delta * f).as_matrix() @ origin[:3, :3]
                path = original(index, last, target, target_r, phase, carried)
                self.verify_carried_path(arm, label, path, offset, relative, phase)
                self.verify_self_collision_path(arm, path, phase)
                paths.append(path if not paths else path[1:])
                last = path[-1]
            self.result.setdefault('segmented_native_lowering', []).append(dict(label=label, segments=count, original_failure=reason, full_payload_checks=True))
            return np.concatenate(paths)
        self.curobo_backend.plan_pose = checked
        try:
            return super().plan_placement(arm, label, current, object_r, offset, relative, start, tool_rotation)
        finally:
            self.curobo_backend.plan_pose = original

    def move(self, arm, goal_p, goal_r, phase, carried=None, path=None):
        if phase == 'lower_into_bin' and carried is not None and (path is None):
            (center, object_r) = self.pose(carried)
            (tool_p, tool_r) = arm.pose()
            offset = self.payload_offsets.get(carried, tool_r.T @ (center - tool_p))
            relative = self.payload_rotations.get(carried, tool_r.T @ object_r)
            q = arm.robot.get_joint_positions()[arm.arm]
            origin = arm.kine.fk(q)
            delta = Rotation.from_matrix(goal_r @ origin[:3, :3].T).as_rotvec()
            count = max(2, int(np.ceil(np.linalg.norm(np.asarray(goal_p) - origin[:3, 3]) / 0.008)))
            parts = []
            last = q
            for f in np.linspace(0.0, 1.0, count + 1)[1:]:
                self.check_time_budget()
                target = origin[:3, 3] + f * (np.asarray(goal_p) - origin[:3, 3])
                rotation = Rotation.from_rotvec(delta * f).as_matrix() @ origin[:3, :3]
                route = self.curobo_backend.plan_pose(arm.index, last, target, rotation, phase, carried)
                self.verify_carried_path(arm, carried, route, offset, relative, phase)
                self.verify_self_collision_path(arm, route, phase)
                parts.append(route if not parts else route[1:])
                last = route[-1]
            path = np.concatenate(parts)
            self.result.setdefault('executed_segmented_lowering', []).append(dict(label=carried, segments=count, measured_payload_checked=True))
        return super().move(arm, goal_p, goal_r, phase, carried, path)
