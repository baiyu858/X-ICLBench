"""Allow one checked exchange per bottle and separated, controlled second release."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v42 import Episode as BaseEpisode
from .runtime_v43 import Episode as DistinctEpisode
from .runtime_v23 import fatal_planning_error

class Episode(BaseEpisode):
    _plan_distinct_placement = DistinctEpisode._plan_distinct_placement

    def search_pick(self, label):
        previous = getattr(self, '_allow_handover_search', False)
        self._allow_handover_search = True
        self.args.rank_fallback_grasps = True
        try:
            return super().search_pick(label)
        finally:
            self._allow_handover_search = previous

    def place(self, arm, label, allow_handover=True):
        if getattr(self, '_repair_each_bottle_placement_active', False):
            return super().place(arm, label, allow_handover=False)
        self._repair_each_bottle_placement_active = True
        try:
            return super().place(arm, label, allow_handover=True)
        finally:
            self._repair_each_bottle_placement_active = False

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        audits = []
        self.result.setdefault('reorientation_center_search', []).append(dict(label=label, attempts=audits))
        last = None
        for fraction in (0.0, 0.5, 1.0) if object_r[2, 2] <= 0.8 else (0.0,):
            proposed = np.asarray(current, float).copy()
            proposed[:2] += fraction * (self.bin_center[:2] - proposed[:2])
            try:
                plan = DistinctEpisode.plan_placement(self, arm, label, proposed, object_r, offset, relative, start, tool_rotation)
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                last = exc
                audits.append(dict(fraction_to_bin=fraction, measured_center_m=np.asarray(current).tolist(), proposed_center_m=proposed.tolist(), passed=False, error=str(exc)))
                continue
            audits.append(dict(fraction_to_bin=fraction, measured_center_m=np.asarray(current).tolist(), proposed_center_m=proposed.tolist(), passed=True))
            return plan
        raise last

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
