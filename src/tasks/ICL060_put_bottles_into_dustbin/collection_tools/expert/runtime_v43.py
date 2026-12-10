"""Search distinct wrist yaws, avoiding duplicate fixed deep-release goals."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .runtime import CARRY_PHASES
from .runtime_v41 import Episode as BaseEpisode

class Episode(BaseEpisode):

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        original = self.curobo_backend.plan_pose
        budget = self.args.placement_seconds

        def checked(index, q, position, rotation, phase, carried=None):
            path = original(index, q, position, rotation, phase, carried)
            if index == arm.index and carried == label and (phase in CARRY_PHASES):
                self.verify_carried_path(arm, label, path, offset, relative, phase)
            return path
        self.curobo_backend.plan_pose = checked
        self.args.placement_seconds = max(60.0, float(budget))
        try:
            return self._plan_distinct_placement(arm, label, current, object_r, offset, relative, start, tool_rotation)
        finally:
            self.curobo_backend.plan_pose = original
            self.args.placement_seconds = budget

    def _plan_distinct_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        already_upright = object_r[2, 2] > 0.8
        lever = relative.T @ offset
        toward_base = arm.kine.base[:2, 3] - self.bin_center[:2]
        inward_yaw = float(np.degrees(np.arctan2(-toward_base[1], -toward_base[0]) - np.arctan2(lever[1], lever[0])))
        yaws = [inward_yaw + delta for delta in (-30, 30, 0, -60, 60)] + [180, 90, 270, 0]
        seen_yaws = {round(float(yaw) % 360.0, 5) for yaw in yaws}
        for delta in getattr(getattr(self, 'args', None), 'extra_placement_yaws_deg', ()):
            yaw = inward_yaw + float(delta)
            key = round(yaw % 360.0, 5)
            if key not in seen_yaws:
                yaws.append(yaw)
                seen_yaws.add(key)
        orientations = ([(None, object_r)] if already_upright else []) + [(yaw, Rotation.from_euler('z', yaw, degrees=True).as_matrix()) for yaw in yaws]
        orientation_checks = []
        profile = getattr(getattr(self, 'args', None), 'grasp_profile', 0)
        margins = (0.045,) if self.deposit_slots else (0.06, 0.075, 0.045)
        placement_started = time.monotonic()
        placement_budget = getattr(getattr(self, 'args', None), 'placement_seconds', 15.0)
        search_deadline = getattr(self, 'search_deadline', None)
        if search_deadline is not None:
            placement_budget = min(placement_budget, max(0.0, (search_deadline - placement_started) / 2))
        failed_poses = {}

        def plan_pose(start_joints, position, rotation, phase):
            self.check_time_budget()
            if time.monotonic() - placement_started >= placement_budget:
                raise RuntimeError('placement candidate budget exhausted')
            key = (phase, np.asarray(start_joints).tobytes(), np.asarray(position).tobytes(), np.asarray(rotation).tobytes())
            if key in failed_poses:
                raise RuntimeError(failed_poses[key])
            try:
                return self.curobo_backend.plan_pose(arm.index, start_joints, position, rotation, phase, label)
            except RuntimeError as exc:
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                failed_poses[key] = str(exc)
                raise
        for (yaw, placement_r, rim_clearance, deposit_axis) in [(yaw, rotation, margin, axis) for (yaw, rotation) in orientations for margin in margins for axis in (self.bin_rotation[:, 0],)]:
            self.check_time_budget()
            if time.monotonic() - placement_started >= placement_budget:
                self.result.setdefault('placement_orientation_search', []).append(dict(label=label, attempts=orientation_checks, budget_exhausted=True))
                raise RuntimeError(label + ': no verified carry orientation within placement budget')
            self.deposit_axis = deposit_axis
            half_height = float((np.abs(placement_r) @ np.array([0.035, 0.035, 0.11]))[2])
            clearance_z = self.bin_high[2] + half_height + 0.02
            for previous in self.deposit_slots:
                (previous_p, previous_r) = self.pose(previous)
                previous_top = previous_p[2] + (np.abs(previous_r) @ np.array([0.035, 0.035, 0.11]))[2]
                clearance_z = max(clearance_z, previous_top + half_height + 0.025)
            slot = self.pick_deposit_slot(arm.index)
            desired_r = tool_rotation if already_upright and yaw is None else placement_r @ relative.T
            clearance_z = max(clearance_z, self.bin_high[2] + rim_clearance + float((desired_r @ offset)[2]))
            high = max(current[2], 0.95, self.bin_high[2] + rim_clearance + float((desired_r @ offset)[2]))
            target = np.array([current[0], current[1], high])
            try:
                reorient_path = plan_pose(start, target - desired_r @ offset, desired_r, 'reorient')
                raised = target.copy()
                raised[2] = clearance_z
                raised_path = plan_pose(reorient_path[-1], raised - desired_r @ offset, desired_r, 'transfer_above_bin')
                over = np.array([*self.deposit_position(slot)[:2], raised[2]])
                over_path = plan_pose(raised_path[-1], over - desired_r @ offset, desired_r, 'transfer_above_bin')
                lower = self.release_center(slot, desired_r, offset, half_height, clearance_z, rim_clearance)
                lower_path = plan_pose(over_path[-1], lower - desired_r @ offset, desired_r, 'lower_into_bin')
                if hasattr(self, 'parking'):
                    self.curobo_backend._preflight_released = label
                    try:
                        try:
                            self.curobo_backend.plan_joints(arm.index, lower_path[-1], self.parking[arm.index], 'release_retreat')
                        except RuntimeError as escape_error:
                            if any((token in str(escape_error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                                raise
                            endpoint = arm.kine.fk(lower_path[-1])
                            away = -endpoint[:3, 0].copy()
                            away[2] = 0.0
                            if np.linalg.norm(away) < 0.1:
                                away = arm.kine.base[:3, 3] - endpoint[:3, 3]
                                away[2] = 0.0
                            away /= np.linalg.norm(away)
                            escape_path = self.curobo_backend.plan_pose(arm.index, lower_path[-1], endpoint[:3, 3] + 0.1 * away, endpoint[:3, :3], 'release_retreat', label)
                            self.curobo_backend.plan_joints(arm.index, escape_path[-1], self.parking[arm.index], 'release_retreat')
                    finally:
                        self.curobo_backend._preflight_released = None
            except RuntimeError as exc:
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                orientation_checks.append(dict(yaw_deg=yaw, reachable=False, error=str(exc)))
                continue
            orientation_checks.append(dict(yaw_deg=yaw, reachable=True, reorient_center_z_m=high, wrist_clearance_m=rim_clearance, deposit_axis_world=deposit_axis.tolist()))
            self.release_clearance = rim_clearance
            break
        else:
            self.result.setdefault('placement_orientation_search', []).append(dict(label=label, attempts=orientation_checks))
            raise RuntimeError(f'{label}: no verified carry orientation')
        self.result.setdefault('placement_orientation_search', []).append(dict(label=label, attempts=orientation_checks))
        return (target, desired_r, reorient_path, placement_r, already_upright, clearance_z, slot, half_height)
