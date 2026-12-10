"""Measured pre-release centering with unchanged opening and collision checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v21 import Episode as BaseEpisode

class Episode(BaseEpisode):

    def verify_release_opening(self, label):
        for attempt in range(2):
            (position, rotation) = self.pose(label)
            local = self.bin_rotation.T @ (position - self.bin_center)
            half = np.abs(self.bin_rotation.T @ rotation) @ np.array([0.035, 0.035, 0.11])
            inner = 0.105 * np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))[:2]
            margin = inner - (np.abs(local[:2]) + half[:2])
            if np.all(margin >= -1e-06):
                return super().verify_release_opening(label)
            available = inner - half[:2] - 0.006
            if np.any(available < 0.0):
                break
            corrected = local.copy()
            corrected[:2] = np.clip(local[:2], -available, available)
            target = self.bin_center + self.bin_rotation @ corrected
            displacement = float(np.linalg.norm(target - position))
            if not 0.001 < displacement <= 0.03:
                break
            arm = next((a for a in self.arms if a.target == label), None)
            if arm is None:
                break
            tool_r = arm.pose()[1]
            offset = self.payload_offsets[label]
            relative = self.payload_rotations[label]
            path = self.plan_carry_continuation(arm, label, arm.robot.get_joint_positions()[arm.arm], target - tool_r @ offset, tool_r, 'lower_into_bin')
            self.verify_carried_path(arm, label, path, offset, relative, 'lower_into_bin')
            self.result.setdefault('release_alignment_corrections', []).append(dict(label=label, attempt=attempt, before_center_m=position.tolist(), target_center_m=target.tolist(), displacement_m=displacement, margin_before_m=margin.tolist(), native_path_checked=True))
            self.move_object(arm, label, target, tool_r, 'lower_into_bin', path=path)
            self.settle_release(label)
        return super().verify_release_opening(label)
