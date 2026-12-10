"""Keep a horizontal carry staging point toward the arm base, inside reach."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime_v40 import Episode as BaseEpisode

class Episode(BaseEpisode):

    def carry_staging_center(self, center, object_r):
        original = super().carry_staging_center(center, object_r)
        center = np.asarray(center, float)
        if np.allclose(original, center):
            return original
        arm = min(self.arms, key=lambda a: np.linalg.norm(center[:2] - a.kine.base[:2, 3]))
        delta = arm.kine.base[:2, 3] - center[:2]
        if np.linalg.norm(delta) < 0.05:
            return original
        target = center.copy()
        target[:2] += 0.1 * delta / np.linalg.norm(delta)
        self.result.setdefault('reachable_carry_staging_targets', []).append(dict(measured_center_m=center.tolist(), original_away_target_m=original.tolist(), proposed_baseward_target_m=target.tolist(), requires_native_and_payload_checks=True))
        return target
