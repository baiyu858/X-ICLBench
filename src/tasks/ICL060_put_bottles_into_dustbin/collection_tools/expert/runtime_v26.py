"""Short checked entries and geometric ranking for reach-limited lying bottles."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time
from .runtime_v25 import Episode as BaseEpisode

class Episode(BaseEpisode):

    def _search_pick(self, label):
        self.args.lying_pregrasp_distances = (0.02, 0.04, 0.065)
        previous = self.args.preferred_grasps
        if abs(self.pose(label)[1][2, 2]) <= 0.8:
            self.args.preferred_grasps = {}
        try:
            return super()._search_pick(label)
        finally:
            self.args.preferred_grasps = previous

    def check_time_budget(self):
        super().check_time_budget()
        deadline = getattr(self, '_candidate_transfer_deadline', None)
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError('candidate transfer budget exhausted; try another physical grasp')

    def plan_direct_transfer(self, arm, label, center, object_r, offset, start, rotation, *, already_lifted=False, reference=None):
        if already_lifted or reference is not None:
            return super().plan_direct_transfer(arm, label, center, object_r, offset, start, rotation, already_lifted=already_lifted, reference=reference)
        previous = getattr(self, '_candidate_transfer_deadline', None)
        self._candidate_transfer_deadline = previous if previous is not None else time.monotonic() + 35.0
        try:
            return super().plan_direct_transfer(arm, label, center, object_r, offset, start, rotation)
        finally:
            self._candidate_transfer_deadline = previous
