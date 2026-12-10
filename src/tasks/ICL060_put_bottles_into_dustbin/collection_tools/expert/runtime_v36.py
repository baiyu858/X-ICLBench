"""Checked short post-trial lift before wrist reorientation at the reach boundary."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time, json
import numpy as np
from .runtime import TCP, transverse_grasps
from .runtime_v33 import Episode as BaseEpisode

class Episode(BaseEpisode):

    def _search_pick(self, label):
        self.args.lying_pregrasp_distances = (0.02, 0.04, 0.065)
        self.__dict__.setdefault('direct_pickups', {})[label] = False
        (center, object_r) = self.pose(label)
        upright = abs(object_r[2, 2]) > 0.8
        outward = np.sign(center[0] - self.bin_center[0]) or 1.0
        lateral = [('outside_x', np.array([-0.82 * outward, 0.0, -0.572]), np.array([0.0, 1.0, 0.0])), ('front_y', np.array([0.0, 0.8, -0.6]), np.array([1.0, 0.0, 0.0])), ('rear_y', np.array([0.0, -0.8, -0.6]), np.array([1.0, 0.0, 0.0]))]
        standard = ('diagonal_top', np.array([0.0, 0.6, -0.8]), np.array([1.0, 0.0, 0.0]))
        if upright:
            horizontal = ('horizontal_outside', np.array([-outward, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
            front_horizontal = ('horizontal_front', np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
            radial = []
            for yaw in (45, 135, 225, 315, 0, 90, 180, 270, 22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5):
                angle = np.radians(yaw)
                down = np.array([np.cos(angle), np.sin(angle), 0.0])
                side = np.array([-down[1], down[0], 0.0])
                radial.append((f'radial_{yaw}', down, side))
            overhead = []
            for yaw in (0, 45, 90, 135, 180, 225, 270, 315):
                angle = np.radians(yaw)
                overhead.append((f'vertical_top_{yaw}', np.array([0.0, 0.0, -1.0]), np.array([np.cos(angle), np.sin(angle), 0.0])))
            choices = [*overhead, front_horizontal, horizontal, *radial, *lateral, standard]
        else:
            axis = object_r[:, 2].copy()
            axis[2] = 0.0
            axis /= np.linalg.norm(axis)
            axial = ('axial_from_base', 0.9 * axis + np.array([0.0, 0.0, -0.435]), np.array([-axis[1], axis[0], 0.0]))
            base_shift = -0.025 * axis
            centered_base_shift = base_shift - 0.5 * np.dot(base_shift, standard[2]) * standard[2]
            centered_base_band = ('diagonal_top_centered_base_band', standard[1], standard[2], centered_base_shift)
            base_band = ('diagonal_top_base_band', standard[1], standard[2], base_shift)
            front_base_band = ('front_y_base_band', lateral[1][1], lateral[1][2], -0.025 * axis)
            standard_target_exempt = ('diagonal_top_target_proxy_exempt', standard[1], standard[2])
            away = -1.0 if np.dot(center[:2] - self.bin_center[:2], axis[:2]) < 0 else 1.0
            away_shift = 0.03 * away * axis
            away_shift -= np.dot(away_shift, standard[2]) * standard[2]
            away_band = ('diagonal_top_away_band_target_proxy_exempt', standard[1], standard[2], away_shift)
            half = np.abs(self.bin_rotation.T @ object_r) @ np.array([0.035, 0.035, 0.11])
            bin_local = self.bin_rotation.T @ (center - self.bin_center)
            gap = np.maximum(np.abs(bin_local[:2]) - 0.125 * np.asarray(getattr(self, 'bin_scale', [1.0, 1.0, 1.0]))[:2] - half[:2], 0.0)
            near_bin = np.linalg.norm(gap) < 0.04
            axis_band = ('diagonal_top_axis_band_target_proxy_exempt', -0.6 * axis + np.array([0.0, 0.0, -0.8]), np.array([-axis[1], axis[0], 0.0]), 0.025 * away * axis)
            steep_band = ('diagonal_top_axis_steep_band_target_proxy_exempt', -0.4 * axis + np.array([0.0, 0.0, -np.sqrt(0.84)]), np.array([-axis[1], axis[0], 0.0]), 0.025 * away * axis)
            central_axis = (axis_band[0] + '_center', *axis_band[1:3])
            central_steep = (steep_band[0] + '_center', *steep_band[1:3])
            transverse = transverse_grasps(axis)
            upper_band = [(name + '_upper_body', down, side, 0.04 * object_r[:, 2]) for (name, down, side) in transverse]
            axis_choices = [central_axis, central_steep]
            if near_bin:
                axis_choices += [axis_band, steep_band, away_band]
            axial_scan = []
            for tilt in (0.2, 0.75, 0.9):
                down = -tilt * axis + np.array([0.0, 0.0, -np.sqrt(1 - tilt * tilt)])
                for jaw in (1.0, -1.0):
                    axial_scan.append((f'diagonal_top_axis_scan_{tilt:g}_{jaw:+g}_target_proxy_exempt_center', down, jaw * np.array([-axis[1], axis[0], 0.0])))
            choices = transverse + upper_band + axis_choices + [standard, centered_base_band, base_band, standard_target_exempt, lateral[1], front_base_band, axial, lateral[0], lateral[2]] + axial_scan
        profile = getattr(self.args, 'grasp_profile', 0)
        extra_lift = 0.005 if label == 'bottle1' and (not upright) else 0.085 if upright or near_bin else 0.035
        if upright:
            choices = choices[profile:] + choices[:profile]
        else:
            order = ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), (8, 9, 10, 11, 6, 7, 2, 3, 4, 5, 0, 1), (10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1))[profile]
            choices = [choices[index] for index in order] + choices[12:]
            if profile:
                flat_jaw = [choice for choice in choices if 'axis' in choice[0] and choice[0].endswith('_center')]
                flat_names = {choice[0] for choice in flat_jaw}
                choices = flat_jaw + [choice for choice in choices if choice[0] not in flat_names]
        if not upright:
            centered = [c for c in choices if 'axis' in c[0] and c[0].endswith('_center')]
            choices = centered + [c for c in choices if c[0] not in {x[0] for x in centered}]
            body_bands = []
            for tilt in (1.0, 0.9, 0.6, 0.4, 0.2):
                for shift in (0.02, 0.04, 0.06):
                    for direction in (-1.0, 1.0):
                        down = direction * tilt * axis + np.array([0.0, 0.0, -np.sqrt(1 - tilt * tilt)])
                        for jaw in (1.0, -1.0):
                            body_bands.append((f'diagonal_top_axis_body_{direction:+g}_{tilt:g}_{shift:g}_{jaw:+g}', down, jaw * np.array([-axis[1], axis[0], 0.0]), -direction * shift * axis))
            choices = body_bands + choices
        cap_choices = []
        bottle_axis = object_r[:, 2]
        if not upright:
            for shift in getattr(self.args, 'neck_contact_bands', (0.095, 0.08, 0.105)):
                for tilt in (1.0, 0.9, 0.6, 0.4, 0.2, 0.0):
                    for direction in (-1.0, 1.0):
                        down = direction * tilt * axis + np.array([0.0, 0.0, -np.sqrt(1 - tilt * tilt)])
                        for jaw in (1.0, -1.0):
                            cap_choices.append((f'cap_neck_{shift:g}_{direction:+g}_{tilt:g}_{jaw:+g}', down, jaw * np.array([-axis[1], axis[0], 0.0]), shift * bottle_axis))
        else:
            for shift in (0.095, 0.08):
                cap_choices.extend(((name + '_cap_neck', down, side, shift * bottle_axis) for (name, down, side) in choices))
        body_choices = choices
        if upright:
            body_choices = choices + [(name + f'_body_band_{shift:g}', down, side, shift * bottle_axis) for shift in (0.025, 0.04, 0.055) for (name, down, side) in choices]
        choices = []
        for index in range(max(len(body_choices), len(cap_choices))):
            if index < len(body_choices):
                choices.append(body_choices[index])
            if index < len(cap_choices):
                choices.append(cap_choices[index])
        if getattr(self.args, 'body_grasps_only', False):
            choices = [choice for choice in choices if 'cap_neck' not in choice[0]]
        if getattr(self, '_direct_pick_search', False) or getattr(self.args, 'rank_fallback_grasps', False):
            choices = self.prioritize_grasp_choices(label, choices, center, object_r)
        attempts = []
        self._current_search_attempts = attempts
        handover_fallback = None
        arms = sorted(self.arms, key=lambda a: np.linalg.norm(center[:2] - a.kine.base[:2, 3]))
        for choice in choices:
            self.check_time_budget()
            (name, down, side) = choice[:3]
            contact_shift = choice[3] if len(choice) > 3 else np.zeros(3)
            down = down / np.linalg.norm(down)
            rotation = np.column_stack([down, side, np.cross(down, side)])
            tcp = center + contact_shift + np.array([0.0, 0.0, 0.006])
            grasp = tcp - rotation @ TCP
            if hasattr(self, 'open_hand_clearance'):
                tool = np.eye(4)
                tool[:3, 3] = grasp
                tool[:3, :3] = rotation
                try:
                    for target in self.native_objects:
                        for part in self.clearance_target_parts(target):
                            self.open_hand_clearance.check_tool_pose(tool, *part, **{'cylindrical': True} if getattr(part, 'cylindrical', False) else {})
                except RuntimeError as exc:
                    attempts.append(dict(label=label, candidate=name, reachable=False, error=str(exc)))
                    continue
            heights = (0.02, 0.04, 0.065, 0.14) if upright else tuple(getattr(self.args, 'lying_pregrasp_distances', (0.04,) if getattr(self, '_direct_pick_search', False) else (0.065,)))
            for height in heights:
                pre = grasp - down * height
                for arm in arms:
                    candidate_key = (label, arm.index, name)
                    if candidate_key in getattr(self, 'rejected_grasps', set()):
                        continue
                    current = arm.robot.get_joint_positions()[arm.arm]
                    try:
                        if hasattr(self, 'open_hand_clearance'):
                            (pos, rot, half) = self.clearance_target_pose(label)
                            if abs(rotation[:, 1] @ object_r[:, 2]) > 0.2 and (not upright):
                                raise RuntimeError('pregrasp clearance: jaw closing axis crosses bottle length')
                        try:
                            first = self.curobo_backend.plan_pose(arm.index, current, pre, rotation, 'approach', label)
                        except RuntimeError as exc:
                            if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                                raise
                            if not hasattr(self, 'open_hand_clearance'):
                                raise
                            staging = pre + np.array([0.0, 0.0, 0.08])
                            high_path = self.curobo_backend.plan_pose(arm.index, current, staging, rotation, 'approach', label)
                            entry_path = self.curobo_backend.plan_pose(arm.index, high_path[-1], pre, rotation, 'approach', label)
                            first = np.concatenate([high_path, entry_path[1:]])
                        if hasattr(self, 'open_hand_clearance'):
                            descent = self.curobo_backend.plan_open_descent(arm.index, first[-1], grasp, rotation, label)
                        else:
                            descent = self.curobo_backend.plan_pose(arm.index, first[-1], grasp, rotation, 'descend', label)
                        if getattr(self.args, 'pregrasp_check', None):
                            row = dict(label=label, arm=arm.index, candidate=name, reachable=True, diagnostic_only=True)
                            attempts.append(row)
                            self.result.setdefault('grasp_search', []).extend(attempts)
                            return (arm, pre, grasp, rotation, first)
                        offset = rotation.T @ (center - grasp)
                        relative = rotation.T @ object_r
                        if getattr(self, '_direct_pick_search', False):
                            direct_plan = self.plan_direct_transfer(arm, label, center, object_r, offset, descent[-1], rotation)
                            row = dict(label=label, arm=arm.index, candidate=name, pre_height_m=height, reachable=True, direct_transfer=True, contact_shift_m=contact_shift.tolist())
                            attempts.append(row)
                            self.result.setdefault('grasp_search', []).extend(attempts)
                            self.__dict__.setdefault('direct_pickups', {})[label] = True
                            self.__dict__.setdefault('direct_route_references', {})[label] = direct_plan
                            print('GRASP_SELECTED', json.dumps(row), flush=True)
                            return (arm, pre, grasp, rotation, first)
                        trial = grasp + np.array([0.0, 0.0, 0.052])
                        trial_path = self.curobo_backend.plan_pose(arm.index, descent[-1], trial, rotation, 'trial_lift', label)
                        lifted = center + np.array([0.0, 0.0, 0.052 + extra_lift])
                        lift_path = self.curobo_backend.plan_pose(arm.index, trial_path[-1], lifted - rotation @ offset, rotation, 'lift_clear', label)
                        staged = self.carry_staging_center(lifted, object_r)
                        if not np.allclose(staged, lifted):
                            lift_path = self.curobo_backend.plan_pose(arm.index, lift_path[-1], staged - rotation @ offset, rotation, 'lift_clear', label)
                            lifted = staged
                        try:
                            self.plan_placement(arm, label, lifted, object_r, offset, relative, lift_path[-1], rotation)
                        except RuntimeError as exc:
                            if 'no verified carry orientation' not in str(exc):
                                raise
                            if getattr(self, '_direct_only_search', False):
                                raise
                            self.plan_handover_stage(arm, label, offset, relative, lift_path[-1])
                            row = dict(label=label, arm=arm.index, candidate=name, pre_height_m=height, reachable=True, requires_handover=True, clear_lift_m=extra_lift, contact_shift_m=contact_shift.tolist())
                            if handover_fallback is None:
                                handover_fallback = (arm, pre.copy(), grasp.copy(), rotation.copy(), first.copy(), row)
                            attempts.append(row)
                            self.result.setdefault('grasp_search', []).extend(attempts)
                            self.__dict__.setdefault('pickup_lifts', {})[label] = extra_lift
                            row['selected_handover_fallback'] = True
                            return (arm, pre, grasp, rotation, first)
                    except RuntimeError as exc:
                        if any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory', 'device-side'))):
                            raise
                        attempts.append(dict(label=label, arm=arm.index, candidate=name, pre_height_m=height, reachable=False, error=str(exc)))
                        print('GRASP_SEARCH', json.dumps(attempts[-1])[:700], flush=True)
                    else:
                        attempts.append(dict(label=label, arm=arm.index, candidate=name, pre_height_m=height, reachable=True, clear_lift_m=extra_lift, contact_shift_m=contact_shift.tolist()))
                        print('GRASP_SELECTED', json.dumps(attempts[-1]), flush=True)
                        self.result.setdefault('grasp_search', []).extend(attempts)
                        self.__dict__.setdefault('pickup_lifts', {})[label] = extra_lift
                        return (arm, pre, grasp, rotation, first)
        if handover_fallback is not None:
            (arm, pre, grasp, rotation, first, row) = handover_fallback
            attempts.append(dict(row, selected_handover_fallback=True))
            self.result.setdefault('grasp_search', []).extend(attempts)
            self.__dict__.setdefault('pickup_lifts', {})[label] = extra_lift
            return (arm, pre, grasp, rotation, first)
        self.result.setdefault('grasp_search', []).extend(attempts)
        raise RuntimeError(f'{label}: no cuRobo physical pinch route')
