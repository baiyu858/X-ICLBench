"""Checked low staging before turning a bottle at the edge of reach."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime import checked_route
from .runtime_v22 import Episode as BaseEpisode

def fatal_planning_error(error):
    return any((token in str(error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side')))

class Episode(BaseEpisode):

    def plan_direct_transfer(self, arm, label, center, object_r, offset, start, rotation, *, already_lifted=False, reference=None):
        try:
            return super().plan_direct_transfer(arm, label, center, object_r, offset, start, rotation, already_lifted=already_lifted, reference=reference)
        except RuntimeError as exc:
            if fatal_planning_error(exc) or already_lifted or reference is not None or (abs(object_r[2, 2]) > 0.8) or ('lift_clear' not in str(exc)):
                raise
            direct_error = str(exc)
        center = np.asarray(center, float)
        relative = rotation.T @ object_r
        direction = arm.kine.base[:2, 3] - center[:2]
        distance = float(np.linalg.norm(direction))
        if distance < 0.05:
            raise RuntimeError(direct_error)
        direction /= distance
        clear = center + np.array([0.0, 0.0, 0.052])
        initial = self.plan_carry_continuation(arm, label, start, clear - rotation @ offset, rotation, 'lift_clear')
        self.verify_carried_path(arm, label, initial, offset, relative, 'lift_clear')
        last_error = direct_error
        for inward in (0.04, 0.08, 0.12):
            self.check_time_budget()
            target = clear.copy()
            target[:2] += direction * min(inward, distance - 0.04)
            audit = dict(label=label, arm=arm.index, inward_m=inward, original_failure=direct_error, clear_center_m=clear.tolist(), staged_center_m=target.tolist())
            try:
                staged = self.plan_carry_continuation(arm, label, initial[-1], target - rotation @ offset, rotation, 'lift_clear')
                self.verify_carried_path(arm, label, staged, offset, relative, 'lift_clear')
                combined = checked_route(np.concatenate([initial, staged[1:]]), arm.kine, self.curobo_backend.route_bounds, 'lift_clear')
                self.verify_carried_path(arm, label, combined, offset, relative, 'lift_clear')
                plan = super().plan_direct_transfer(arm, label, target, object_r, offset, combined[-1], rotation, already_lifted=True)
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                last_error = str(exc)
                audit.update(passed=False, reason=last_error)
                self.result.setdefault('low_carry_staging_search', []).append(audit)
                continue
            audit.update(passed=True, whole_lift_route_checked=True, full_transfer_preflight_passed=True)
            self.result.setdefault('low_carry_staging_search', []).append(audit)
            plan.update(lift_center=target, lift_rotation=rotation.copy(), lift_path=combined, lift_tool_waypoints=[(clear - rotation @ offset, rotation.copy()), (target - rotation @ offset, rotation.copy())])
            return plan
        raise RuntimeError('checked low carry staging failed: ' + last_error)

    def replan_direct_reference(self, arm, label, reference, object_r, offset, start, rotation, *, already_lifted=False):
        plan = super().replan_direct_reference(arm, label, reference, object_r, offset, start, rotation, already_lifted=already_lifted)
        if plan.get('lift_path') is not None:
            plan['lift_path'] = checked_route(plan['lift_path'], arm.kine, self.curobo_backend.route_bounds, 'lift_clear')
        return plan
