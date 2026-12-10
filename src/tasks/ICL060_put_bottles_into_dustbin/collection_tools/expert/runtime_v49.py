"""Require additional exchange tolerance and search checked low release heights."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v47 import Episode as BaseEpisode
from .runtime_v46 import Episode as HeightEpisode
from .runtime_v23 import fatal_planning_error
from .open_hand_clearance import cylinder_envelope

class Episode(BaseEpisode):

    def checked_recipient_pull(self, giver, receiver, label, start, center, object_r, tool_p, tool_r, distance):
        (giver_p, giver_r) = giver.pose()
        giver_q = giver.robot.get_joint_positions()[giver.arm]
        giver_actual = np.eye(4)
        giver_actual[:3, 3] = giver_p
        giver_actual[:3, :3] = giver_r
        giver_correction = giver_actual @ np.linalg.inv(giver.kine.fk(giver_q))
        measured_q = receiver.robot.get_joint_positions()[receiver.arm]
        (measured_p, measured_r) = receiver.pose()
        measured = np.eye(4)
        measured[:3, 3] = measured_p
        measured[:3, :3] = measured_r
        correction = measured @ np.linalg.inv(receiver.kine.fk(measured_q))
        offset = tool_r.T @ (center - tool_p)
        relative = tool_r.T @ object_r
        paths = []
        current = np.asarray(start)
        for progress in np.linspace(0.0, 1.0, int(np.ceil(distance / 0.008)) + 1)[1:]:
            self.check_time_budget()
            destination = tool_p + progress * distance * giver_r[:, 0]
            segment = self.curobo_backend.plan_pose(receiver.index, current, destination, tool_r, 'handover_stage', label)
            paths.append(segment if not paths else segment[1:])
            current = segment[-1]
        route = np.concatenate(paths)
        self.verify_carried_path(receiver, label, route, offset, relative, 'handover_stage')
        self.verify_self_collision_path(receiver, route, 'handover_stage')
        envelope = self.target_collision_envelopes[label]
        previous = np.asarray(route[0])
        samples = 0
        for current in route:
            ticks = max(1, int(np.ceil(np.max(np.abs(current - previous)) / 0.015)))
            for f in np.arange(1, ticks + 1) / ticks:
                self.check_time_budget()
                tool = correction @ receiver.kine.fk(previous + f * (current - previous))
                position = tool[:3, 3] + tool[:3, :3] @ offset
                rotation = tool[:3, :3] @ relative
                parts = [cylinder_envelope(position, rotation, item['radius_m'] + 0.004, item['z_low_m'] - 0.004, item['z_high_m'] + 0.004) for item in envelope.get('axial_slices', [envelope])]
                self.open_hand_clearance.check_path_many(np.asarray([giver_q]), giver.kine, parts, self.check_time_budget, giver_correction)
                samples += 1
            previous = current
        return (route, samples)
    release_center = HeightEpisode.release_center

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        if not self.deposit_slots:
            return super().plan_placement(arm, label, current, object_r, offset, relative, start, tool_rotation)
        attempts = []
        self.result.setdefault('low_release_height_search', []).append(dict(label=label, attempts=attempts))
        last = None
        for gap in (0.045, 0.06, 0.03, 0.012):
            self._checked_release_gap = gap
            try:
                plan = super().plan_placement(arm, label, current, object_r, offset, relative, start, tool_rotation)
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                last = exc
                attempts.append(dict(planned_floor_gap_m=gap, passed=False, error=str(exc)))
                continue
            attempts.append(dict(planned_floor_gap_m=gap, passed=True))
            return plan
        raise last
