"""Prefer a proven base-side exchange with measured extra tolerance and checked release."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from .runtime import TCP, OPEN
from .runtime_v49 import Episode as BaseEpisode
from .runtime_v23 import fatal_planning_error
from .open_hand_clearance import cylinder_envelope

class Episode(BaseEpisode):

    def checked_recipient_pull(self, giver, receiver, label, start, center, object_r, tool_p, tool_r, distance):
        (giver_p, giver_r) = giver.pose()
        giver_q = giver.robot.get_joint_positions()[giver.arm]
        giver_actual = np.eye(4)
        giver_actual[:3, 3] = giver_p
        giver_actual[:3, :3] = giver_r
        giver_correction = giver_actual @ np.linalg.inv(giver.kine.fk(giver_q))
        measured_q = receiver.robot.get_joint_positions()[receiver.arm]
        (measured_p, measured_r) = receiver.pose()
        measured = np.eye(4)
        measured[:3, 3] = measured_p
        measured[:3, :3] = measured_r
        correction = measured @ np.linalg.inv(receiver.kine.fk(measured_q))
        offset = tool_r.T @ (center - tool_p)
        relative = tool_r.T @ object_r
        paths = []
        current = np.asarray(start)
        for progress in np.linspace(0.0, 1.0, int(np.ceil(distance / 0.008)) + 1)[1:]:
            self.check_time_budget()
            destination = tool_p + progress * distance * giver_r[:, 0]
            segment = self.curobo_backend.plan_pose(receiver.index, current, destination, tool_r, 'handover_stage', label)
            paths.append(segment if not paths else segment[1:])
            current = segment[-1]
        route = np.concatenate(paths)
        self.verify_carried_path(receiver, label, route, offset, relative, 'handover_stage')
        self.verify_self_collision_path(receiver, route, 'handover_stage')
        envelope = self.target_collision_envelopes[label]
        previous = np.asarray(route[0])
        samples = 0
        for current in route:
            ticks = max(1, int(np.ceil(np.max(np.abs(current - previous)) / 0.015)))
            for f in np.arange(1, ticks + 1) / ticks:
                self.check_time_budget()
                tool = correction @ receiver.kine.fk(previous + f * (current - previous))
                position = tool[:3, 3] + tool[:3, :3] @ offset
                rotation = tool[:3, :3] @ relative
                parts = [cylinder_envelope(position, rotation, item['radius_m'] + 0.001, item['z_low_m'] - 0.002, item['z_high_m'] + 0.002) for item in envelope.get('axial_slices', [envelope])]
                self.open_hand_clearance.check_path_many(np.asarray([giver_q]), giver.kine, parts, self.check_time_budget, giver_correction)
                samples += 1
            previous = current
        return (route, samples)

    def handover(self, giver, label):
        receiver = self.arms[1 - giver.index]
        (center, giver_r, path) = self.plan_handover_stage(giver, label, self.payload_offsets[label], self.payload_rotations[label], giver.robot.get_joint_positions()[giver.arm])
        self.move_object(giver, label, center, giver_r, 'handover_stage', path=path)
        (center, object_r) = self.pose(label)
        receiver.target = label
        audit = []
        selected = None
        initial = receiver.robot.get_joint_positions()[receiver.arm]
        for band in (-0.065, -0.075, 0.075, 0.065, -0.045, 0.045):
            for yaw in (0.0, -25.0, 25.0):
                self.check_time_budget()
                direction = Rotation.from_euler('z', yaw, degrees=True).apply([1.0 if receiver.index == 0 else -1.0, 0.0, 0.0])
                side = np.array([0.0, 0.0, 1.0])
                rotation = np.column_stack([direction, side, np.cross(direction, side)])
                target = center + band * object_r[:, 2] - rotation @ TCP
                pre = target - 0.055 * direction
                for high in (False, True):
                    try:
                        if high:
                            upper = pre + np.array([0.0, 0.0, 0.09])
                            p0 = self.curobo_backend.plan_pose(receiver.index, initial, upper, rotation, 'handover_approach', label)
                            p1 = self.curobo_backend.plan_pose(receiver.index, p0[-1], pre, rotation, 'handover_approach', label)
                            entry = np.concatenate([p0, p1[1:]])
                        else:
                            entry = self.curobo_backend.plan_pose(receiver.index, initial, pre, rotation, 'handover_approach', label)
                        contact = self.curobo_backend.plan_pose(receiver.index, entry[-1], target, rotation, 'handover_approach', label)
                        if hasattr(self, 'self_mesh_clearance'):
                            self.verify_self_collision_path(receiver, entry, 'handover_approach')
                            self.verify_self_collision_path(receiver, contact, 'handover_approach')
                        measured_q = receiver.robot.get_joint_positions()[receiver.arm]
                        (measured_p, measured_r) = receiver.pose()
                        actual = np.eye(4)
                        actual[:3, 3] = measured_p
                        actual[:3, :3] = measured_r
                        correction = actual @ np.linalg.inv(receiver.kine.fk(measured_q))
                        predicted = correction @ receiver.kine.fk(contact[-1])
                        (_, pull_samples) = self.checked_recipient_pull(giver, receiver, label, contact[-1], center, object_r, predicted[:3, 3], predicted[:3, :3], 0.065)
                    except RuntimeError as exc:
                        if fatal_planning_error(exc):
                            raise
                        audit.append(dict(band_m=band, yaw_deg=yaw, high_entry=high, passed=False, error=str(exc)))
                        continue
                    selected = (pre, target, rotation, entry, contact)
                    audit.append(dict(band_m=band, yaw_deg=yaw, high_entry=high, passed=True))
                    break
                if selected is not None:
                    break
            if selected is not None:
                break
        self.result.setdefault('recipient_entry_search', []).append(dict(label=label, attempts=audit))
        if selected is None:
            raise RuntimeError(label + ': all checked recipient entry routes failed')
        (pre, target, rotation, entry, contact) = selected
        self.move(receiver, pre, rotation, 'handover_approach', label, path=entry)
        self.move(receiver, target, rotation, 'handover_approach', label, path=contact)
        self.close_on_contact(receiver, label)
        self.grip(giver, OPEN, 0.1)
        giver.target = None
        self.wait(0.04)
        (giver_p, giver_r) = giver.pose()
        (before, object_r) = self.pose(label)
        (receiver_p, receiver_r) = receiver.pose()
        offset = receiver_r.T @ (before - receiver_p)
        relative = receiver_r.T @ object_r
        self.payload_offsets[label] = offset
        self.payload_rotations[label] = relative
        separation_attempts = []
        self.result.setdefault('recipient_separation_search', []).append(dict(label=label, attempts=separation_attempts))
        separated = False
        for distance in (0.065, 0.05, 0.08):
            destination = before + giver_r[:, 0] * distance
            try:
                (route, samples) = self.checked_recipient_pull(giver, receiver, label, receiver.robot.get_joint_positions()[receiver.arm], before, object_r, receiver_p, receiver_r, distance)
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                separation_attempts.append(dict(distance_m=distance, passed=False, error=str(exc)))
                continue
            separation_attempts.append(dict(distance_m=distance, passed=True, giver_mesh_samples=samples, full_payload_and_native_checks=True))
            self.move_object(receiver, label, destination, receiver_r, 'handover_stage', path=route)
            separated = True
            break
        if not separated:
            raise RuntimeError(label + ': no checked physical recipient separation route')
        away = np.array([-1.0 if giver.index == 0 else 1.0, 0.0, 0.0])
        retreats = []
        self.result.setdefault('giver_retreat_search', []).append(dict(label=label, attempts=retreats))
        retreated = False
        for (index, goal) in enumerate([path[int((len(path) - 1) * f)] for f in (0.4, 0.0)] + [self.parking[giver.index]]):
            try:
                route = self.curobo_backend.plan_joints(giver.index, giver.robot.get_joint_positions()[giver.arm], goal, 'handover_retreat')
                self.verify_self_collision_path(giver, route, 'handover_retreat')
                self.verify_open_hand_path(giver, route, 'handover_retreat')
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                retreats.append(dict(post_separation_joint_target=index, passed=False, error=str(exc)))
                continue
            retreats.append(dict(post_separation_joint_target=index, passed=True, complete_open_hand_check=True))
            self.follow(giver, route, 'handover_retreat')
            retreated = True
            break
        deltas = [-giver_r[:, 0] * distance for distance in (0.06, 0.09, 0.12)]
        deltas += [away * 0.1, away * 0.07 + np.array([0.0, 0.0, 0.04]), away * 0.07 + np.array([0.0, -0.04, 0.0]), away * 0.07 + np.array([0.0, 0.04, 0.0])]
        for delta in [] if retreated else deltas:
            try:
                route = self.curobo_backend.plan_pose(giver.index, giver.robot.get_joint_positions()[giver.arm], giver_p + delta, giver_r, 'handover_retreat')
                self.verify_self_collision_path(giver, route, 'handover_retreat')
                self.verify_open_hand_path(giver, route, 'handover_retreat')
            except RuntimeError as exc:
                if fatal_planning_error(exc):
                    raise
                retreats.append(dict(delta_m=delta.tolist(), passed=False, error=str(exc)))
                continue
            retreats.append(dict(delta_m=delta.tolist(), passed=True, complete_open_hand_check=True))
            self.move(giver, giver_p + delta, giver_r, 'handover_retreat', path=route)
            retreated = True
            break
        if not retreated:
            targets = [path[int((len(path) - 1) * fraction)] for fraction in (0.85, 0.65, 0.4, 0.0)]
            targets.append(self.parking[giver.index])
            for (index, goal) in enumerate(targets):
                if np.linalg.norm(giver.kine.fk(goal)[:3, 3] - giver_p) < 0.05:
                    continue
                try:
                    route = self.curobo_backend.plan_joints(giver.index, giver.robot.get_joint_positions()[giver.arm], goal, 'handover_retreat')
                    self.verify_self_collision_path(giver, route, 'handover_retreat')
                    self.verify_open_hand_path(giver, route, 'handover_retreat')
                except RuntimeError as exc:
                    if fatal_planning_error(exc):
                        raise
                    retreats.append(dict(native_joint_target=index, passed=False, error=str(exc)))
                    continue
                retreats.append(dict(native_joint_target=index, passed=True, complete_open_hand_check=True))
                self.follow(giver, route, 'handover_retreat')
                retreated = True
                break
        if not retreated:
            raise RuntimeError(label + ': all checked giver disengagement routes failed')
        (before, object_r) = self.pose(label)
        (tool_p, tool_r) = receiver.pose()
        self.payload_offsets[label] = tool_r.T @ (before - tool_p)
        self.payload_rotations[label] = tool_r.T @ object_r
        self.move_object(receiver, label, before + np.array([0, 0, 0.028]), tool_r, 'trial_lift')
        (after, _) = self.pose(label)
        if after[2] - before[2] < 0.01:
            raise RuntimeError(label + ': physical handover failed')
        self.handover_count += 1
        self.result.setdefault('handovers', []).append(dict(label=label, giver=giver.index, receiver=receiver.index, rise_m=float(after[2] - before[2])))
        receiver.mark('lift_clear')
        route = self.curobo_backend.plan_joints(giver.index, giver.robot.get_joint_positions()[giver.arm], self.parking[giver.index], 'return_to_origin')
        self.follow(giver, route, 'return_to_origin')
        return receiver
