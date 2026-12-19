"""Hard scene adapter using the collision-checked local expert motion runtime."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from .runtime_v66 import Episode as BaseEpisode
from .runtime import Episode as CleanEpisode
from .runtime import OPEN
from .failed_retry_policy import policy_for, rank_retry_choices, search_allowance
from .release_geometry import opening_geometry, interior_targets, select_deposit_orientation, cylinder_half_extents, RELEASE_INSET_M, planning_footprint, reserved_next_bottle_half, reserves_next_bottle
from .bin_geometry import bin_contains_centers
from .open_hand_clearance import cylinder_envelope, envelope_overlap
import numpy as np
import time

class Episode(BaseEpisode):
    place = CleanEpisode.place
    separated_release_targets = True

    def hard_lift_acceleration(self, arm):
        if policy_for(self.args).get('clean_reference_workspace') or policy_for(self.args).get('verified_reference_workspace'):
            return 1.5
        if policy_for(self.args).get('unstable_grasps'):
            return 1.0
        sensitive = (5, 11, 12, 30, 46, 47)
        return 1.5 if getattr(self.args, 'layout_index', None) in sensitive else 2.25

    def move(self, arm, goal_p, goal_r, phase, carried=None, path=None):
        if path is None and phase == 'descend' and getattr(self.args, 'hard', False):
            cached = self.__dict__.get('_verified_grasp_descents', {}).pop(carried, None)
            if cached is not None and cached['arm'] == arm.index:
                current = np.asarray(arm.robot.get_joint_positions()[arm.arm])
                same_goal = np.allclose(goal_p, cached['goal_p'], atol=1e-07, rtol=0.0) and np.allclose(goal_r, cached['goal_r'], atol=1e-07, rtol=0.0)
                if same_goal and np.max(np.abs(current - cached['path'][0])) <= 0.01:
                    path = np.concatenate([current[None, :], cached['path']], axis=0)
                    self.result.setdefault('verified_descent_reuse', []).append(dict(label=carried, arm=arm.index, source='same_selected_full_route_preflight', actual_start_checked=True, native_collision_rechecks_required=True))
        return super().move(arm, goal_p, goal_r, phase, carried, path)

    def prioritize_grasp_choices(self, label, choices, center, object_r):
        ranked = super().prioritize_grasp_choices(label, choices, center, object_r)
        profile = getattr(self.args, 'grasp_profile', 0) % 3
        names = (('diagonal_top_transverse_+0_jaw_-1_upper_body', 'diagonal_top_transverse_+0_jaw_+1_upper_body'), ('diagonal_top_transverse_+0_jaw_+1_upper_body', 'diagonal_top_transverse_+0_jaw_+1'))
        if profile < 2:
            preferred = names[profile]
            ranked.sort(key=lambda choice: preferred.index(choice[0]) if choice[0] in preferred else len(preferred))
        hints = getattr(self.args, 'preferred_grasps', {}).get(label, [])
        if hints:
            priority = {name: i for (i, name) in enumerate(hints)}
            ranked.sort(key=lambda choice: priority.get(choice[0], len(priority)))
        ranked = rank_retry_choices(self.args, label, ranked)
        self.result.setdefault('clean_grasp_reference_priority', []).append(dict(label=label, source='failed_batch_route_evidence_and_distinct_geometry_ranked_retries', profile=profile, preferred_candidates=[choice[0] for choice in ranked[:8]], candidate_count=len(ranked), other_candidates_preserved=True))
        return ranked

    def search_pick(self, label):
        spent = self.__dict__.setdefault('_bottle_search_spent', {})
        configured = self.args.search_seconds
        remaining = configured - spent.get(label, 0.0)
        if policy_for(self.args):
            remaining = search_allowance(configured, spent.get(label, 0.0), getattr(self, '_allow_handover_search', False))
            if remaining <= 0.0 and (not getattr(self, '_allow_handover_search', False)):
                from .runtime import NoDirectPickup
                raise NoDirectPickup(label + ': direct search exhausted; exchange budget reserved')
        if remaining <= 0.0:
            raise RuntimeError(label + ': shared per-bottle search budget exhausted')
        started = time.monotonic()
        self.args.search_seconds = remaining
        if getattr(self.args, 'hard', False):
            from .hard_clutter_clearance import clutter_records
            self._grasp_clutter_snapshot = clutter_records(self)
        self._hard_deferred_transfer_choices = set()
        try:
            return CleanEpisode.search_pick(self, label)
        except TimeoutError as error:
            if str(error) == 'grasp search time budget exhausted' and (not getattr(self, '_allow_handover_search', False)) and (getattr(self.args, 'transfer_mode', 'direct') == 'direct') and (not getattr(self.args, 'planning_check', False)) and (time.monotonic() < getattr(self, 'episode_deadline', float('inf'))):
                from .runtime import NoDirectPickup
                self.result.setdefault('direct_pickup_deferrals', []).append(dict(label=label, reason=str(error), before_contact=True, reserved_exchange_budget_preserved=True))
                raise NoDirectPickup(label + ': direct search timed out before contact; try other bottle or exchange') from error
            raise
        finally:
            self.args.search_seconds = configured
            self.__dict__.pop('_grasp_clutter_snapshot', None)
            spent[label] = spent.get(label, 0.0) + time.monotonic() - started
            self.result['per_bottle_search_budget'] = dict(spent)

    def plan_direct_transfer(self, arm, label, center, object_r, offset, start, rotation, *, already_lifted=False, reference=None):
        if already_lifted or reference is not None:
            return super().plan_direct_transfer(arm, label, center, object_r, offset, start, rotation, already_lifted=already_lifted, reference=reference)
        previous = getattr(self, '_candidate_transfer_deadline', None)
        started = time.monotonic()
        deadline = min(started + 60.0, previous or float('inf'))
        self._candidate_transfer_deadline = deadline
        audit = dict(label=label, arm=arm.index, budget_s=max(0.0, deadline - started))
        try:
            plan = super().plan_direct_transfer(arm, label, center, object_r, offset, start, rotation)
            low = self.find_low_wrist_margin_release(arm, label, plan['above'], plan['rotation'], offset, rotation.T @ object_r, plan['transfer_path'][-1])
            self.result.setdefault('full_pick_to_low_release_preflight', []).append(dict(label=label, arm=arm.index, passed=True, roll_degrees=low['roll_degrees'], planned_floor_gap_m=low['target_floor_gap_m'], native_transfer_and_low_release_checked_before_contact=True))
            audit['passed'] = True
            return plan
        except (RuntimeError, TimeoutError) as error:
            audit.update(passed=False, reason=str(error))
            key = getattr(self, '_active_direct_grasp_candidate', None)
            if key is not None and any((token in str(error) for token in ('candidate transfer budget exhausted', 'no native checked low release'))):
                self.__dict__.setdefault('_hard_deferred_transfer_choices', set()).add(key)
                audit['deferred_across_pregrasp_heights'] = list(key)
            raise
        finally:
            audit['elapsed_s'] = time.monotonic() - started
            self.result.setdefault('hard_candidate_transfer_search', []).append(audit)
            self._candidate_transfer_deadline = previous

    def placement_inner_half(self):
        return np.array([0.091, 0.0855]) * np.asarray(self.bin_scale)[:2]

    def direct_deposit_orientation(self, object_r, tool_r):
        label = getattr(self, '_release_geometry_label', None) or getattr(self, 'clearance_target', None)
        if label not in self.target_collision_envelopes:
            raise RuntimeError('Measured release geometry requires the active bottle label')
        (desired, tool, audit) = select_deposit_orientation(object_r, tool_r, self.bin_rotation, self.bin_scale, self.bottle_half(label), self.occupied_release_envelopes(), inner_half_xy=self.placement_inner_half())
        self.result.setdefault('release_orientation_geometry', {})[label] = audit
        return (desired, tool)

    def occupied_release_envelopes(self):
        occupied = []
        for previous in self.deposit_slots:
            (p, r) = self.pose(previous)
            local = self.bin_rotation.T @ (p - self.bin_center)
            axis = self.bin_rotation.T @ r[:, 2]
            shape = self.bottle_half(previous)
            (h, circular) = planning_footprint(r, self.bin_rotation, shape)
            occupied.append((local, h, circular))
        return occupied

    def bottle_half(self, label):
        shape = self.target_collision_envelopes[label]
        return np.array([shape['radius_m'], shape['radius_m'], max(abs(shape['z_low_m']), abs(shape['z_high_m']))])

    def direct_drop_positions(self, index, half, label):
        object_r = getattr(self, '_repair_release_object_rotation', self.pose(label)[1])
        axis = self.bin_rotation.T @ object_r[:, 2]
        shape = self.bottle_half(label)
        (half, circular) = planning_footprint(object_r, self.bin_rotation, shape)
        occupied = self.occupied_release_envelopes()
        future = next((reserved_next_bottle_half(self.bottle_half(other)) for other in self.native_objects if other != label and other not in self.deposit_slots), None)
        targets = interior_targets(half, self.bin_scale, occupied, inset=RELEASE_INSET_M, circular=circular, reserve_half=future if not occupied and circular else None, inner_half_xy=self.placement_inner_half())
        self.result.setdefault('release_geometry_repair', []).append(dict(label=label, inset_m=RELEASE_INSET_M, occupied_bottles=list(self.deposit_slots), ranking='maximum_minimum_center_distance_then_payload_clearance', candidate_local_xy_m=[p.tolist() for p in targets[:8]]))
        return [self.bin_center + self.bin_rotation @ np.r_[xy, 0.0] for xy in targets]

    def direct_orientation_for_arm(self, object_r, tool_r, offset, arm):
        previous = getattr(self, '_release_geometry_label', None)
        self._release_geometry_label = getattr(arm, 'target', None) or getattr(self, 'clearance_target', None)
        try:
            answer = super().direct_orientation_for_arm(object_r, tool_r, offset, arm)
        finally:
            self._release_geometry_label = previous
        self._repair_release_object_rotation = answer[0]
        return answer

    def verify_release_opening(self, label):
        arm = next((a for a in self.arms if a.target == label), None)
        for attempt in range(4):
            (position, rotation) = self.pose(label)
            (local, _, _) = opening_geometry(position, rotation, self.bin_center, self.bin_rotation, self.bin_scale, self.bottle_half(label), cylindrical=True)
            axis = self.bin_rotation.T @ rotation[:, 2]
            shape = self.bottle_half(label)
            half = shape[0] * np.sqrt(np.maximum(0.0, 1.0 - axis ** 2)) + shape[2] * np.abs(axis)
            margin = 0.105 * np.asarray(self.bin_scale)[:2] - (np.abs(local[:2]) + half[:2])
            self.result.setdefault('release_alignment_checks', []).append(dict(label=label, attempt=attempt, measured_center_m=position.tolist(), footprint_margin_xy_m=margin.tolist(), passed=bool(np.all(margin >= 0.0))))
            if np.all(margin >= 0.004):
                return
            available = 0.105 * np.asarray(self.bin_scale)[:2] - half[:2] - 0.008
            if np.any(available < 0.0) or arm is None:
                break
            corrected = local.copy()
            corrected[:2] = np.clip(local[:2], -available, available)
            target = self.bin_center + self.bin_rotation @ corrected
            delta = target - position
            distance = float(np.linalg.norm(delta))
            if distance < 0.0005:
                break
            target = position + delta * min(1.0, 0.03 / distance)
            tool_r = arm.pose()[1]
            offset = self.payload_offsets[label]
            relative = self.payload_rotations[label]
            path = self.plan_carry_continuation(arm, label, arm.robot.get_joint_positions()[arm.arm], target - tool_r @ offset, tool_r, 'lower_into_bin')
            self.verify_carried_path(arm, label, path, offset, relative, 'lower_into_bin')
            self.verify_self_collision_path(arm, path, 'lower_into_bin')
            self.result.setdefault('release_alignment_corrections', []).append(dict(label=label, attempt=attempt, before_center_m=position.tolist(), target_center_m=target.tolist(), displacement_m=float(np.linalg.norm(target - position)), margin_before_m=margin.tolist(), native_path_checked=True))
            self.move_object(arm, label, target, tool_r, 'lower_into_bin', path=path)
            self.settle_release(label)
        (position, rotation) = self.pose(label)
        local = self.bin_rotation.T @ (position - self.bin_center)
        axis = self.bin_rotation.T @ rotation[:, 2]
        shape = self.bottle_half(label)
        half = shape[0] * np.sqrt(np.maximum(0.0, 1.0 - axis ** 2)) + shape[2] * np.abs(axis)
        margin = 0.105 * np.asarray(self.bin_scale)[:2] - (np.abs(local[:2]) + half[:2])
        self.result.setdefault('release_alignment_checks', []).append(dict(label=label, measured_center_m=position.tolist(), footprint_margin_xy_m=margin.tolist(), passed=bool(np.all(margin >= 0.0))))
        if np.any(margin < 0.0):
            raise RuntimeError(f'{label}: release footprint is not aligned inside bin opening')

    def find_low_wrist_margin_release(self, arm, label, position, tool_r, offset, relative, q):
        from scipy.spatial.transform import Rotation
        from .runtime import checked_route
        position = np.asarray(position)
        shape = self.bottle_half(label)
        floor_z = float((self.bin_center + self.bin_rotation @ np.array([0.0, 0.0, -0.038 * self.bin_scale[2]]))[2])
        q = np.asarray(q)
        limit = np.asarray(self.curobo_backend.route_bounds)[5]
        near_limit = min(q[5] - limit[0], limit[1] - q[5]) < np.radians(8.0)
        sign = -np.sign(q[5]) if abs(q[5]) > 0.1 else 1.0 if arm.index == 0 else -1.0
        rolls = (3.0 * sign, 2.0 * sign, 5.0 * sign) if near_limit else (0.0, 3.0 * sign, 2.0 * sign)
        if policy_for(self.args):
            rolls = tuple(dict.fromkeys((*rolls, 1.0 * sign, 0.0, -1.0 * sign, 8.0 * sign, 12.0 * sign, -3.0 * sign, -5.0 * sign)))
        deadline = min(self.episode_deadline, time.monotonic() + 90.0)
        errors = []
        for roll in rolls:
            turn = Rotation.from_rotvec(tool_r[:, 0] * np.radians(roll)).as_matrix()
            desired_tool = turn @ tool_r
            desired_object = desired_tool @ relative
            axis = self.bin_rotation.T @ desired_object[:, 2]
            (half, circular) = planning_footprint(desired_object, self.bin_rotation, shape)
            future = next((reserved_next_bottle_half(self.bottle_half(other)) for other in self.native_objects if other != label and other not in self.deposit_slots), None)
            try:
                targets = interior_targets(half, self.bin_scale, self.occupied_release_envelopes(), inset=RELEASE_INSET_M, circular=circular, reserve_half=future, inner_half_xy=self.placement_inner_half())
            except RuntimeError as exc:
                errors.append(str(exc))
                continue
            if not self.deposit_slots:
                local = self.bin_rotation.T @ (position - self.bin_center)
                rim_safe = np.all(np.abs(local[:2]) + half[:2] <= self.placement_inner_half() - RELEASE_INSET_M)
                capacity_safe = True
                if future is not None:
                    capacity_safe = reserves_next_bottle(local, half, circular, future, self.bin_scale, inner_half_xy=self.placement_inner_half())
                if rim_safe and capacity_safe:
                    targets = [local[:2].copy()] + [x for x in targets if np.linalg.norm(x - local[:2]) > 1e-06]
            for xy in targets[:4 if policy_for(self.args) else 2]:
                if time.monotonic() > deadline:
                    raise RuntimeError(label + ': low release preflight budget exhausted: ' + str(errors[-2:]))
                above = self.bin_center + self.bin_rotation @ np.r_[xy, 0.0]
                above[2] = position[2]
                try:
                    orient = self.plan_carry_continuation(arm, label, q, above - desired_tool @ offset, desired_tool, 'lower_into_bin')
                except RuntimeError as exc:
                    if any((t in str(exc).lower() for t in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                        raise
                    errors.append(str(exc))
                    continue
                for clearance in (0.015, 0.03, 0.045, 0.055):
                    if time.monotonic() > deadline:
                        raise RuntimeError(label + ': low release preflight budget exhausted: ' + str(errors[-2:]))
                    lower = above.copy()
                    lower[2] = floor_z + float(half[2]) + clearance
                    try:
                        if self.result.get('native_scene_admission', {}).get('passed'):
                            from .native_bin_clearance import verify_tool_pose
                            goal = np.eye(4)
                            goal[:3, :3] = desired_tool
                            goal[:3, 3] = lower - desired_tool @ offset
                            verify_tool_pose(self, goal, 'lower_into_bin')
                        descend = self.plan_carry_continuation(arm, label, orient[-1], lower - desired_tool @ offset, desired_tool, 'lower_into_bin')
                        combined = checked_route(np.concatenate([orient, descend[1:]]), arm.kine, self.curobo_backend.route_bounds, 'lower_into_bin')
                        self.verify_carried_path(arm, label, combined, offset, relative, 'lower_into_bin')
                        self.verify_self_collision_path(arm, combined, 'lower_into_bin')
                    except RuntimeError as exc:
                        if any((t in str(exc).lower() for t in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                            raise
                        errors.append(str(exc))
                        continue
                    return dict(path=combined, target_center=lower, tool_rotation=desired_tool, roll_degrees=roll, initial_wrist_rad=float(q[5]), target_floor_gap_m=clearance, planning_errors=errors)
        raise RuntimeError(label + ': no native checked low release with wrist margin: ' + str(errors[-3:]))

    def move_object(self, arm, label, center, rotation, phase, path=None):
        if phase == 'lower_into_bin' and (not getattr(self, '_executing_low_release', False)):
            self.result.setdefault('hard_lowering_replacements', []).append(dict(label=label, legacy_center_m=np.asarray(center).tolist(), legacy_path_supplied=path is not None, policy='execute_checked_wrist_and_low_release_before_any_descent'))
            return self.plan_low_wrist_margin_release(arm, label)
        return super().move_object(arm, label, center, rotation, phase, path=path)

    def plan_low_wrist_margin_release(self, arm, label):
        (position, _) = self.pose(label)
        proposal = self.find_low_wrist_margin_release(arm, label, position, arm.pose()[1], self.payload_offsets[label], self.payload_rotations[label], arm.robot.get_joint_positions()[arm.arm])
        previous = getattr(self, '_executing_low_release', False)
        self._executing_low_release = True
        try:
            super().move_object(arm, label, proposal['target_center'], proposal['tool_rotation'], 'lower_into_bin', path=proposal['path'])
            self.verify_release_opening(label)
        finally:
            self._executing_low_release = previous
        (actual, actual_r) = self.pose(label)
        shape = self.bottle_half(label)
        floor_z = float((self.bin_center + self.bin_rotation @ np.array([0.0, 0.0, -0.038 * self.bin_scale[2]]))[2])
        actual_half = cylinder_half_extents(actual_r, self.bin_rotation, shape)
        gap = float(actual[2] - actual_half[2] - floor_z)
        if gap > 0.0605 or gap < 0.008:
            raise RuntimeError(label + ': measured low release floor gap invalid: ' + str(gap))
        self.__dict__.setdefault('_verified_low_release_pose', {})[label] = (actual.copy(), actual_r.copy())
        self.result.setdefault('wrist_margin_low_release', []).append(dict(label=label, passed=True, roll_degrees=proposal['roll_degrees'], initial_wrist_rad=proposal['initial_wrist_rad'], target_floor_gap_m=proposal['target_floor_gap_m'], actual_floor_gap_m=gap, native_full_route_and_payload_checked=True, high_drop_disabled=True, target_center_m=proposal['target_center'].tolist(), planning_errors=proposal['planning_errors']))

    def finish_deposit(self, arm, label, slot_x, *, verify_opening=False):
        self.verify_release_opening(label)
        verified = getattr(self, '_verified_low_release_pose', {}).get(label)
        if verified is None:
            self.plan_low_wrist_margin_release(arm, label)
        else:
            from scipy.spatial.transform import Rotation
            (current, current_r) = self.pose(label)
            if np.linalg.norm(current - verified[0]) > 0.003 or Rotation.from_matrix(current_r @ verified[1].T).magnitude() > np.radians(3.0):
                raise RuntimeError(label + ': verified low release pose changed before opening')
        (position, rotation) = self.pose(label)
        shape = self.bottle_half(label)
        half_z = float(cylinder_half_extents(rotation, self.bin_rotation, shape)[2])
        floor_z = float((self.bin_center + self.bin_rotation @ np.array([0.0, 0.0, -0.038 * self.bin_scale[2]]))[2])
        self.verify_gravity_release(label, position, rotation, floor_z + half_z + 0.001)
        self._release_watch = (arm, label)
        try:
            return super().finish_deposit(arm, label, slot_x, verify_opening=True)
        finally:
            self._release_watch = None

    def run(self):
        answer = super().run()
        if self.result.get('expert_collection_skipped'):
            diagnostic_only = any((getattr(self.args, k, False) for k in ('scene_check', 'planning_check', 'pregrasp_check', 'pickup_check')))
            if not getattr(self.args, 'control_check', False) or diagnostic_only:
                return answer
        rows = {}
        for label in self.native_objects:
            (position, rotation) = self.pose(label)
            (_, _, margin) = opening_geometry(position, rotation, self.bin_center, self.bin_rotation, self.bin_scale, self.bottle_half(label), cylindrical=True)
            inside = bin_contains_centers(np.asarray([position]), self.bin_center, self.bin_rotation, self.bin_low, self.bin_high, xy_limit=0.085 * np.asarray(self.bin_scale)[:2])
            state = self.state(label)
            stable = bool(np.linalg.norm(state['linear_velocity_m_s']) < 0.035 and np.linalg.norm(state['angular_velocity_rad_s']) < 0.35)
            rows[label] = dict(passed=bool(inside and np.all(margin >= 0.0) and stable), footprint_margin_xy_m=margin.tolist(), center_inside=bool(inside), stable=stable)
        passed = bool(rows) and all((row['passed'] for row in rows.values()))
        self.result['final_release_containment_audit'] = dict(passed=passed, objects=rows, source='actual_final_native_poses_and_velocities', whole_footprint_required=True)
        if not passed:
            raise RuntimeError('Final whole-bottle containment failed: ' + str(rows))
        return answer

    def verify_gravity_release(self, label, position, rotation, landing_z):
        from .hard_clutter_clearance import clutter_records, obstacle_parts
        shape = self.target_collision_envelopes[label]
        obstacles = [(p, r, h + 0.005) for (p, r, h) in obstacle_parts(clutter_records(self))]
        for other in self.deposit_slots:
            (p, r) = self.pose(other)
            s = self.target_collision_envelopes[other]
            obstacles.append(cylinder_envelope(p, r, s['radius_m'], s['z_low_m'], s['z_high_m']))
        if abs(float(rotation[2, 2])) < 0.995:
            raise RuntimeError(label + ': gravity release requires upright payload')
        for z in np.linspace(float(position[2]), float(landing_z), max(2, int(abs(position[2] - landing_z) / 0.001) + 1)):
            p = np.asarray(position).copy()
            p[2] = z
            local = self.bin_rotation.T @ (p - self.bin_center)
            axis = self.bin_rotation.T @ rotation[:, 2]
            half = self.bottle_half(label)
            projected = half[0] * np.sqrt(np.maximum(0.0, 1.0 - axis ** 2)) + half[2] * np.abs(axis)
            if np.any(np.abs(local[:2]) + projected[:2] > 0.105 * np.asarray(self.bin_scale)[:2]):
                raise RuntimeError(label + ': gravity release crosses bin wall')
            payload = cylinder_envelope(p, rotation, shape['radius_m'], shape['z_low_m'], shape['z_high_m'])
            for obstacle in obstacles:
                separated = False
                for angle in np.radians([0.0, 15.0, 30.0, 45.0, 60.0, 75.0]):
                    (c, s) = (np.cos(angle), np.sin(angle))
                    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                    if not envelope_overlap(payload[0], payload[1] @ turn, payload[2], *obstacle, margin=0.001, cylindrical=True):
                        separated = True
                        break
                if not separated:
                    raise RuntimeError(label + ': gravity release intersects occupied space')

    def grip(self, arm, target, seconds):
        watch = getattr(self, '_release_watch', None)
        if not watch or watch[0] is not arm or target < OPEN - 1e-06:
            return super().grip(arm, target, seconds)
        self.release_fingers(arm, watch[1], target, seconds)
        answer = None
        label = watch[1]
        consecutive = 0
        required = max(1, round(0.12 / self.physics_dt))
        audit = dict(label=label, passed=False)
        self.result.setdefault('release_landing_checks', []).append(audit)
        for _ in range(round(2.0 / self.physics_dt)):
            (p, r) = self.pose(label)
            (local, half, margin) = opening_geometry(p, r, self.bin_center, self.bin_rotation, self.bin_scale, self.bottle_half(label), cylindrical=True)
            state = self.state(label)
            inside = bin_contains_centers(np.asarray([p]), self.bin_center, self.bin_rotation, self.bin_low, self.bin_high, xy_limit=0.085 * np.asarray(self.bin_scale)[:2])
            inside = bool(inside and np.all(margin >= 0.0))
            stable = np.linalg.norm(state['linear_velocity_m_s']) < 0.035 and np.linalg.norm(state['angular_velocity_rad_s']) < 0.35
            if inside and stable and (not self.deposit_slots):
                future = next((other for other in self.native_objects if other != label), None)
                if future is not None:
                    axis = self.bin_rotation.T @ r[:, 2]
                    shape = self.bottle_half(label)
                    occupied_half = cylinder_half_extents(r, self.bin_rotation, shape)
                    circular = abs(float(axis[2])) > 0.95
                    if circular:
                        occupied_half[:2] = shape[0] + shape[2] * np.linalg.norm(axis[:2])
                    try:
                        interior_targets(reserved_next_bottle_half(self.bottle_half(future)), self.bin_scale, [(local, occupied_half, circular)], inset=RELEASE_INSET_M, circular=True, inner_half_xy=self.placement_inner_half())
                        capacity = True
                    except RuntimeError:
                        capacity = False
                    audit['second_bottle_geometry_capacity'] = capacity
                    inside = inside and capacity
            consecutive = consecutive + 1 if inside and stable else 0
            audit.update(measured_center_m=p.tolist(), footprint_margin_xy_m=margin.tolist(), inside=inside, stable=bool(stable), stable_samples=consecutive)
            if consecutive >= required:
                audit['passed'] = True
                return answer
            self.step()
        raise RuntimeError(label + ': released bottle did not remain stable inside bin before retreat')

    def release_fingers(self, arm, label, target, seconds):
        start = float(arm.gripper_target)
        duration = max(seconds, abs(target - start) / 0.025)
        steps = max(1, int(np.ceil(duration / self.physics_dt)))
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        self.grip_holds.pop(label, None)
        self.result.setdefault('physical_release_ramps', []).append(dict(label=label, start_command_m=start, target_command_m=target, duration_s=steps * self.physics_dt, maximum_command_speed_m_s=0.025))
        for i in range(steps):
            arm.gripper_target = float(start + (target - start) * (i + 1) / steps)
            arm.command(q, arm.gripper_target)
            self.step()

    def verify_self_collision_path(self, arm, path, phase):
        super().verify_self_collision_path(arm, path, phase)
        if self.result.get('native_scene_admission', {}).get('passed'):
            from .native_bin_clearance import verify_robot
            verify_robot(self, arm, path, phase)

    def verify_open_hand_path(self, arm, path, phase):
        super().verify_open_hand_path(arm, path, phase)
        from .hard_clutter_clearance import verify_path
        verify_path(self, arm, path, phase)

    def verify_next_open_pose(self, arm, q):
        super().verify_next_open_pose(arm, q)
        import numpy as np
        from .hard_clutter_clearance import verify_path
        current = arm.robot.get_joint_positions()[arm.arm]
        verify_path(self, arm, np.asarray([current, q]), 'live_open_hand_step')

    def verify_carried_path(self, arm, label, path, offset, relative, phase):
        scale = np.asarray(self.bin_scale)
        boxes = [([x, 0.0, 0.0], [0.02, 0.25, 0.22]) for x in (-0.115, 0.115)]
        boxes += [([0.0, y, 0.0], [0.21, 0.02, 0.22]) for y in (-0.115, 0.115)]
        boxes += [([0.0, 0.0, -0.074], [0.25, 0.25, 0.072])]
        walls = [(self.bin_center + self.bin_rotation @ (np.asarray(c) * scale), self.bin_rotation, np.asarray(d) * scale / 2) for (c, d) in boxes]
        others = []
        for other in self.native_objects:
            if other == label:
                continue
            (p, r) = self.pose(other)
            s = self.target_collision_envelopes[other]
            others.append(cylinder_envelope(p, r, s['radius_m'], s['z_low_m'], s['z_high_m']))
        s = self.target_collision_envelopes[label]
        previous = np.asarray(path)[0]
        samples = 0
        for current in np.asarray(path):
            ticks = max(1, int(np.ceil(np.max(np.abs(current - previous)) / 0.025)))
            for fraction in np.arange(1, ticks + 1) / ticks:
                samples += 1
                if samples % 16 == 0:
                    self.check_time_budget()
                tool = arm.kine.fk(previous + fraction * (current - previous))
                payload = cylinder_envelope(tool[:3, 3] + tool[:3, :3] @ offset, tool[:3, :3] @ relative, s['radius_m'], s['z_low_m'], s['z_high_m'])
                for (number, wall) in enumerate(walls):
                    if envelope_overlap(*wall, *payload, margin=0.001, cylindrical=True):
                        raise RuntimeError(f'{phase}: carried {label} intersects dustbin_wall_{number}')
                for other in others:
                    separated = False
                    for angle in np.radians([0.0, 15.0, 30.0, 45.0, 60.0, 75.0]):
                        (c, t) = (np.cos(angle), np.sin(angle))
                        turn = np.array([[c, -t, 0.0], [t, c, 0.0], [0.0, 0.0, 1.0]])
                        if not envelope_overlap(payload[0], payload[1] @ turn, payload[2], *other, margin=0.001, cylindrical=True):
                            separated = True
                            break
                    if not separated:
                        raise RuntimeError(f'{phase}: carried {label} intersects other bottle')
            previous = current
        self.result.setdefault('carried_path_checks', []).append(dict(label=label, phase=phase, samples=samples, passed=True, geometry='certified_native_scaled_radial_envelopes', margin_m=0.001))
        from .hard_clutter_clearance import verify_carried_clutter
        verify_carried_clutter(self, arm, label, path, offset, relative, phase)
        if self.result.get('native_scene_admission', {}).get('passed'):
            from .native_bin_clearance import verify_payload
            verify_payload(self, arm, label, path, offset, relative, phase)

    def capture_after_step(self):
        if self.recorder is not None:
            limit = int(getattr(self.args, 'max_video_seconds', 40.0) * 30)
            if self.recorder.frame_count >= limit:
                raise TimeoutError('Hard video duration limit reached before task completion')
        return super().capture_after_step()

    def settle_initial_objects(self):
        from ..clean_task_geometry import audit_native
        self.result['clean_task_metric_size_audit'] = audit_native(self)
        from omni.isaac.dynamic_control import _dynamic_control
        dc = _dynamic_control.acquire_dynamic_control_interface()
        previous = {}
        for (label, obj) in self.native_objects.items():
            previous[label] = obj.get_sleep_threshold()
            obj.set_sleep_threshold(0.0)
            handle = dc.get_rigid_body(obj.prim_path)
            dc.wake_up_rigid_body(handle)
        self.result['hard_settling_policy'] = 'awake_physics_strict_velocity_audit'
        try:
            super().settle_initial_objects()
            if hasattr(self.native_env, 'quality_dynamic_clutter'):
                from .dynamic_clutter import settle
                settle(self, self.native_env.quality_dynamic_tabletop_z)
                super().settle_initial_objects()
            self.native_env.render()
            has_dynamic_clutter = hasattr(self.native_env, 'quality_dynamic_clutter')
            if has_dynamic_clutter:
                from .dynamic_visual_quality import qualify
                qualify(self)
            from ..hard_initial_clearance import audit_environment
            self.result['initial_clearance_after_settling'] = audit_environment(self.native_env)
            gates = ['initial_settling', 'initial_clearance_after_settling', 'clean_task_metric_size_audit']
            if has_dynamic_clutter:
                gates.extend(('dynamic_clutter_settling', 'dynamic_clutter_visual_acceptance'))
            if not all((self.result.get(key, {}).get('passed') for key in gates)):
                raise RuntimeError('Native scene admission failed before recording')
            admission = dict(passed=True, policy='native_initial_gate_before_recording_v1', gates=list(gates))
            self.result['native_scene_admission'] = admission
            self.result['scene_metadata']['static_scene_acceptance'] = admission
        finally:
            for (label, obj) in self.native_objects.items():
                obj.set_sleep_threshold(previous[label])
