"""Continue strict bin preflight across all separated physical drop locations."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from .runtime_v23 import Episode as BaseEpisode, fatal_planning_error

class Episode(BaseEpisode):

    def plan_direct_transfer(self, arm, label, center, object_r, offset, start, rotation, *, already_lifted=False, reference=None):
        if reference is not None:
            return super().plan_direct_transfer(arm, label, center, object_r, offset, start, rotation, already_lifted=already_lifted, reference=reference)
        original = self.direct_drop_positions
        targets = []
        failures = []
        try:
            for first in range(0, 25, 4):
                if targets and first >= len(targets):
                    break

                def select_targets(index, half, target_label, start=first):
                    if not targets:
                        targets.extend(original(index, half, target_label))
                    return targets[start:start + 4]
                self.direct_drop_positions = select_targets
                try:
                    plan = super().plan_direct_transfer(arm, label, center, object_r, offset, start, rotation, already_lifted=already_lifted)
                except RuntimeError as exc:
                    if fatal_planning_error(exc):
                        raise
                    if 'no reachable separated drop target' not in str(exc):
                        raise
                    failures.append(dict(first_candidate=first, error=str(exc)))
                    continue
                if first:
                    self.result.setdefault('extended_drop_target_search', []).append(dict(label=label, skipped_candidates=first, prior_failures=failures, selected_slot_m=plan['slot'], passed=True, every_target_kept_native_and_payload_checks=True))
                return plan
        finally:
            self.direct_drop_positions = original
        raise RuntimeError('all separated physical drop targets exhausted: ' + str(failures[-1:]))
