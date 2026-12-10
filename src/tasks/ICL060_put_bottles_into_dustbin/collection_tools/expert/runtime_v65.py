"""Search additional, collision-checked clear centers before bottle reorientation."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v54 import Episode as BaseEpisode
from .runtime_v23 import fatal_planning_error

class Episode(BaseEpisode):

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        current = np.asarray(current, float)
        away = current[:2] - self.bin_center[:2]
        length = float(np.linalg.norm(away))
        if length > 1e-06:
            away /= length
        else:
            away = np.array([1.0, 0.0])
        candidates = [np.zeros(2), away * 0.1, away * 0.16, np.array([0.12, 0.0]), np.array([0.1, -0.08])]
        audit = []
        self.result.setdefault('clear_reorientation_centers', []).append(dict(label=label, attempts=audit))
        last = None
        for delta in candidates:
            proposed = current.copy()
            proposed[:2] += delta
            try:
                plan = super().plan_placement(arm, label, proposed, object_r, offset, relative, start, tool_rotation)
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                last = exc
                audit.append(dict(offset_xy_m=delta.tolist(), passed=False, error=str(exc)))
                continue
            audit.append(dict(offset_xy_m=delta.tolist(), passed=True))
            return plan
        raise last
