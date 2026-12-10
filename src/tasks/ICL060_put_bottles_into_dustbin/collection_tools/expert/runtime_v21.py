"""Preflight a full empty-hand return before committing a retreat waypoint."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from .runtime_v20 import Episode as BaseEpisode
from .runtime import OPEN

class Episode(BaseEpisode):

    def finish_deposit(self, arm, label, slot_x, *, verify_opening=False):
        self.settle_release(label)
        if verify_opening:
            self.verify_release_opening(label)
        self.grip(arm, OPEN, 0.1)
        self.wait(0.25)
        self.deposited.add(label)
        self.deposit_slots[label] = slot_x
        (tool_p, tool_r) = arm.pose()
        away = -tool_r[:, 0].copy()
        away[2] = 0.0
        if np.linalg.norm(away) < 0.1:
            away = arm.kine.base[:3, 3] - tool_p
            away[2] = 0.0
        away /= np.linalg.norm(away)
        retreat_candidates = [(0.04, 0.1), (0.07, 0.12), (0.1, 0.15)]
        if tool_p[2] >= self.bin_high[2] + 0.075:
            retreat_candidates.insert(0, (0.0, 0.075))
        for (rise, rim_clearance) in retreat_candidates:
            clear = tool_p.copy()
            clear[2] = max(tool_p[2] + rise, self.bin_high[2] + rim_clearance)
            current = arm.robot.get_joint_positions()[arm.arm]
            try:
                up_path = self.curobo_backend.plan_pose(arm.index, current, clear, tool_r, 'release_retreat') if rise else None
                away_path = self.curobo_backend.plan_pose(arm.index, up_path[-1] if up_path is not None else current, clear + 0.1 * away, tool_r, 'release_retreat')
                self.curobo_backend.plan_joints(arm.index, away_path[-1], self.parking[arm.index], 'return_to_origin')
                self.result.setdefault('empty_retreat_home_preflight', []).append(dict(label=label, arm=arm.index, mode='cartesian_retreat', passed=True))
            except RuntimeError as exc:
                if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                self.result.setdefault('release_retreat_search', []).append(dict(arm=arm.index, rise_m=rise, reachable=False, reason=str(exc)))
                if rise == 0.1:
                    rotations = [Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ tool_r for yaw in (-15.0, 15.0, -30.0, 30.0)]
                    rotations.append(arm.kine.fk(self.parking[arm.index])[:3, :3])
                    fallback = None
                    for rotation in rotations:
                        target = tool_p + 0.1 * away
                        try:
                            path = self.curobo_backend.plan_pose(arm.index, arm.robot.get_joint_positions()[arm.arm], target, rotation, 'release_retreat')
                            self.curobo_backend.plan_joints(arm.index, path[-1], self.parking[arm.index], 'return_to_origin')
                        except RuntimeError as alternative_error:
                            if any((token in str(alternative_error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                                raise
                            continue
                        fallback = (target, rotation, path)
                        break
                    if fallback is None:
                        targets = [self.parking[arm.index]]
                        endpoints = getattr(self, 'route_endpoints', {}).get(arm.index, [])
                        targets += [q for (phase, q) in reversed(endpoints) if phase in ('transfer_above_bin', 'reorient', 'lift_clear')][:6]
                        for (number, goal) in enumerate(targets):
                            try:
                                path = self.curobo_backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], goal, 'release_retreat')
                                self.curobo_backend.plan_joints(arm.index, path[-1], self.parking[arm.index], 'return_to_origin')
                            except RuntimeError as joint_error:
                                if any((token in str(joint_error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                                    raise
                                if number == len(targets) - 1:
                                    raise
                            else:
                                break
                        self.result.setdefault('release_retreat_search', []).append(dict(arm=arm.index, reachable=True, native_joint_return=True, previous_verified_waypoint=number > 0))
                        self.follow(arm, path, 'release_retreat')
                        break
                    (target, rotation, path) = fallback
                    self.result.setdefault('release_retreat_search', []).append(dict(arm=arm.index, reachable=True, free_empty_wrist_orientation=True))
                    self.move(arm, target, rotation, 'release_retreat', path=path)
                    break
                continue
            self.result.setdefault('release_retreat_search', []).append(dict(arm=arm.index, rise_m=rise, reachable=True))
            if up_path is not None:
                self.move(arm, clear, tool_r, 'release_retreat', path=up_path)
            self.move(arm, clear + 0.1 * away, tool_r, 'release_retreat', path=away_path)
            break
        arm.target = None
        self.result.setdefault('deposits', []).append(dict(label=label, arm=arm.index, bin_center_m=self.bin_center.tolist()))
        path = self.curobo_backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], self.parking[arm.index], 'return_to_origin')
        self.follow(arm, path, 'return_to_origin')
        return arm
