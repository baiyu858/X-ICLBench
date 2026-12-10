"""Separate physical landing slots and deeply place the second upright bottle."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v36 import Episode as BaseEpisode

class Episode(BaseEpisode):

    def pick_deposit_slot(self, index):
        preferred = 0.0365 if index else -0.0365
        if not self.deposit_slots:
            return preferred
        occupied = [self.pose(label)[0] for label in self.deposit_slots]
        return max((preferred, -preferred), key=lambda slot: min((float(np.linalg.norm(self.deposit_position(slot)[:2] - p[:2])) for p in occupied)))

    def deposit_position(self, slot):
        return self.bin_center + self.bin_rotation @ np.array([slot, -slot, 0.0])

    def release_center(self, slot, rotation, offset, half_height, ceiling, rim_clearance=None):
        if not self.deposit_slots:
            return super().release_center(slot, rotation, offset, half_height, ceiling, rim_clearance)
        center = self.deposit_position(slot)
        scale = np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))
        floor_z = float((self.bin_center + self.bin_rotation @ np.array([0.0, 0.0, -0.038 * scale[2]]))[2])
        center[2] = min(float(ceiling), floor_z + float(half_height) + 0.012)
        self.result.setdefault('second_bottle_controlled_release', []).append(dict(planned_center_m=center.tolist(), floor_proxy_top_z_m=floor_z, minimum_floor_gap_m=0.012, requires_full_native_and_payload_preflight=True))
        return center

    def finish_deposit(self, arm, label, slot_x, *, verify_opening=False):
        return super().finish_deposit(arm, label, slot_x, verify_opening=True)
