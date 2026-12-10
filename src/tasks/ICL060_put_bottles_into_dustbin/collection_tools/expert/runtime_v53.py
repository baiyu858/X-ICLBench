"""Use compatible placement inheritance after the verified physical exchange."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v51 import Episode as BaseEpisode
from .runtime_v44 import Episode as PlacementEpisode

class Episode(BaseEpisode):

    def release_center(self, slot, rotation, offset, half_height, ceiling, rim_clearance=None):
        if not self.deposit_slots:
            return PlacementEpisode.release_center(self, slot, rotation, offset, half_height, ceiling, rim_clearance)
        center = self.deposit_position(slot)
        scale = np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))
        floor_z = float((self.bin_center + self.bin_rotation @ np.array([0.0, 0.0, -0.038 * scale[2]]))[2])
        gap = float(getattr(self, '_checked_release_gap', 0.045))
        center[2] = min(float(ceiling), floor_z + float(half_height) + gap)
        self.result.setdefault('native_clear_low_release', []).append(dict(planned_center_m=center.tolist(), floor_proxy_top_z_m=floor_z, minimum_floor_gap_m=0.012, planned_floor_gap_m=gap, requires_full_native_and_payload_preflight=True))
        return center
