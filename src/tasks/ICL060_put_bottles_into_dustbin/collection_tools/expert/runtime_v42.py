"""Check alternative object reorientation centers instead of folding at the exchange point."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v38 import Episode as BaseEpisode
from .runtime_v23 import fatal_planning_error

class Episode(BaseEpisode):

    def plan_placement(self, arm, label, current, object_r, offset, relative, start, tool_rotation):
        audits = []
        self.result.setdefault('reorientation_center_search', []).append(dict(label=label, attempts=audits))
        last = None
        fractions = (0.0, 0.5, 1.0) if object_r[2, 2] <= 0.8 else (0.0,)
        for fraction in fractions:
            proposed = np.asarray(current, float).copy()
            proposed[:2] += fraction * (self.bin_center[:2] - proposed[:2])
            try:
                plan = super().plan_placement(arm, label, proposed, object_r, offset, relative, start, tool_rotation)
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                last = exc
                audits.append(dict(fraction_to_bin=fraction, measured_center_m=np.asarray(current).tolist(), proposed_center_m=proposed.tolist(), passed=False, error=str(exc)))
                continue
            audits.append(dict(fraction_to_bin=fraction, measured_center_m=np.asarray(current).tolist(), proposed_center_m=proposed.tolist(), passed=True))
            return plan
        raise last
