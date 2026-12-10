"""Use native multi-yaw placement/conditional exchange with strict payload routes."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from .runtime_v28 import Episode as BaseEpisode
from .runtime import CARRY_PHASES

class Episode(BaseEpisode):

    def search_pick(self, label):
        if label != 'bottle1':
            return super().search_pick(label)
        previous = getattr(self, '_allow_handover_search', False)
        self._allow_handover_search = True
        self.args.rank_fallback_grasps = True
        self.result.setdefault('repair_search_strategies', []).append(dict(label=label, strategy='native_multi_yaw_placement_with_conditional_exchange', prior_direct_only_attempts_exhausted=True, complete_payload_route_checks=True))
        try:
            return super().search_pick(label)
        finally:
            self._allow_handover_search = previous

    def place(self, arm, label, allow_handover=True):
        if label != 'bottle1' or getattr(self, '_repair_placement_active', False):
            return super().place(arm, label, allow_handover)
        self._repair_placement_active = True
        try:
            return super().place(arm, label, allow_handover=True)
        finally:
            self._repair_placement_active = False

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        original = self.curobo_backend.plan_pose

        def checked(index, q, position, rotation, phase, carried=None):
            path = original(index, q, position, rotation, phase, carried)
            if index == arm.index and carried == label and (phase in CARRY_PHASES):
                self.verify_carried_path(arm, label, path, offset, relative, phase)
            return path
        self.curobo_backend.plan_pose = checked
        try:
            return super().plan_placement(arm, label, current, object_r, offset, relative, start, tool_rotation)
        finally:
            self.curobo_backend.plan_pose = original

    def plan_handover_stage(self, giver, label, offset, relative, start):
        (center, rotation, path) = super().plan_handover_stage(giver, label, offset, relative, start)
        self.verify_carried_path(giver, label, path, offset, relative, 'handover_stage')
        return (center, rotation, path)

    def move(self, arm, goal_p, goal_r, phase, carried=None, path=None):
        if carried is not None and phase in (*CARRY_PHASES, 'trial_lift'):
            (center, object_r) = self.pose(carried)
            (tool_p, tool_r) = arm.pose()
            offset = self.payload_offsets.get(carried, tool_r.T @ (center - tool_p))
            relative = self.payload_rotations.get(carried, tool_r.T @ object_r)
            if path is None:
                path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], goal_p, goal_r, phase, carried)
            self.verify_carried_path(arm, carried, path, offset, relative, phase)
        return super().move(arm, goal_p, goal_r, phase, carried, path)
