"""Search low native-feasible release gaps while retaining the floor and payload guards."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v43 import Episode as BaseEpisode
from .runtime_v23 import fatal_planning_error

class Episode(BaseEpisode):

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        if not self.deposit_slots:
            return super().plan_placement(arm, label, current, object_r, offset, relative, start, tool_rotation)
        attempts = []
        self.result.setdefault('low_release_height_search', []).append(dict(label=label, attempts=attempts))
        last = None
        for gap in (0.045, 0.03, 0.06, 0.012):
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

    def release_center(self, slot, rotation, offset, half_height, ceiling, rim_clearance=None):
        if not self.deposit_slots:
            return super().release_center(slot, rotation, offset, half_height, ceiling, rim_clearance)
        center = self.deposit_position(slot)
        scale = np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))
        floor_z = float((self.bin_center + self.bin_rotation @ np.array([0.0, 0.0, -0.038 * scale[2]]))[2])
        gap = float(getattr(self, '_checked_release_gap', 0.045))
        center[2] = min(float(ceiling), floor_z + float(half_height) + gap)
        self.result.setdefault('native_clear_low_release', []).append(dict(planned_center_m=center.tolist(), floor_proxy_top_z_m=floor_z, minimum_floor_gap_m=0.012, planned_floor_gap_m=gap, requires_full_native_and_payload_preflight=True))
        return center
