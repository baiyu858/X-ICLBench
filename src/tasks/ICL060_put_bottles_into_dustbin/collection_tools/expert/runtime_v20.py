"""Versioned deeper physical release; base collision and success checks remain active."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from .runtime import Episode as BaseEpisode

def bounded_release_descents(above_z, floor_z, vertical_half):
    deepest = max(0.0, min(0.22, float(above_z) - float(floor_z) - float(vertical_half) - 0.012))
    values = [deepest] + [min(deepest, d) for d in (0.18, 0.15, 0.12, 0.1, 0.08, 0.06, 0.05, 0.03)]
    result = []
    for value in values:
        if value > 0.005 and (not any((abs(value - old) < 0.004 for old in result))):
            result.append(value)
    return result

def release_descent_candidates(episode, label, plan):
    (position, rotation) = episode.pose(label)
    half = float((np.abs(rotation) @ np.array([0.035, 0.035, 0.11]))[2])
    if label in getattr(episode, 'target_collision_envelopes', {}):
        shape = episode.target_collision_envelopes[label]
        cosine = abs(float(rotation[2, 2]))
        half = shape['radius_m'] * np.sqrt(max(0.0, 1.0 - cosine ** 2)) + max(abs(shape['z_low_m']), abs(shape['z_high_m'])) * cosine
    scale = np.asarray(getattr(episode, 'bin_scale', [1.0, 1.0, 1.0]))
    floor_z = float((episode.bin_center + episode.bin_rotation @ np.array([0.0, 0.0, -0.038 * scale[2]]))[2])
    depths = bounded_release_descents(plan['above'][2], floor_z, half)
    episode.result.setdefault('deep_release_preflight', []).append(dict(label=label, floor_proxy_top_z_m=floor_z, vertical_payload_half_m=half, descents_m=depths, minimum_floor_gap_m=0.012, all_candidates_require_native_and_payload_checks=True))
    return depths

class Episode(BaseEpisode):

    def place_direct(self, arm, label, allow_handover=True):
        (center, object_r) = self.pose(label)
        try:
            plan = self.plan_direct_transfer(arm, label, center, object_r, self.payload_offsets[label], arm.robot.get_joint_positions()[arm.arm], arm.pose()[1], already_lifted=True, reference=getattr(self, 'direct_route_references', {}).get(label))
        except RuntimeError as exc:
            if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                raise
            self.result.setdefault('direct_route_fallbacks', []).append(dict(label=label, reason=str(exc)))
            self.direct_pickups[label] = False
            try:
                return self.place(arm, label, allow_handover=False)
            except RuntimeError as same_arm_error:
                if not allow_handover or any((token in str(same_arm_error).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                    raise
                self.result.setdefault('same_arm_placement_failures', []).append(dict(label=label, arm=arm.index, reason=str(same_arm_error)))
            receiver = self.handover(arm, label)
            self.direct_pickups[label] = False
            return self.place(receiver, label, allow_handover=False)
        self.move_object(arm, label, plan['above'], plan['rotation'], 'transfer_above_bin', path=plan['transfer_path'])
        release_center = plan['above'].copy()
        if hasattr(self, 'target_local_bounds'):
            for descent in release_descent_candidates(self, label, plan):
                lower = plan['above'] - np.array([0.0, 0.0, descent])
                offset = self.payload_offsets[label]
                relative = self.payload_rotations[label]
                try:
                    path = self.plan_carry_continuation(arm, label, arm.robot.get_joint_positions()[arm.arm], lower - plan['rotation'] @ offset, plan['rotation'], 'lower_into_bin')
                    self.verify_carried_path(arm, label, path, offset, relative, 'lower_into_bin')
                except RuntimeError as exc:
                    if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                        raise
                    self.result.setdefault('controlled_release_search', []).append(dict(label=label, descent_m=descent, passed=False, reason=str(exc)))
                    continue
                self.move_object(arm, label, lower, plan['rotation'], 'lower_into_bin', path=path)
                release_center = lower
                self.result.setdefault('controlled_release_search', []).append(dict(label=label, descent_m=descent, passed=True))
                break
        self.result.setdefault('aligned_releases', []).append(dict(label=label, planned_center_m=release_center.tolist(), mode='checked_short_descent_then_gravity'))
        return self.finish_deposit(arm, label, plan['slot'], verify_opening=True)
