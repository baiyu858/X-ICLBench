"""Bounded motor corrections along a saved object path, without route planning."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.x5_kinematics import solve_servo_increment

def rot(state):
    return Rotation.from_quat(np.roll(state['quaternion_wxyz'], -1)).as_matrix()

def socket_relative_goal(source, measured):
    transform = rot(measured['socket']) @ rot(source['socket']).T
    position = np.asarray(measured['socket']['position_m']) + transform @ (np.asarray(source['charger']['position_m']) - source['socket']['position_m'])
    return (position, transform @ rot(source['charger']))

def insertion_entry_aligned(error, angular_error):
    return np.linalg.norm(error[:2]) <= 0.0005 and error[2] <= 0.0005 and (angular_error <= 0.35)

def tracking_compensated_target(corrected, measured, previous, bounds):
    """Retain bounded motor bias rather than repeatedly losing it at measured q.

    Only joint targets change. Limit both compensation and tracking deflection;
    physical object poses and task thresholds are never changed.
    """
    corrected = np.asarray(corrected, float)
    measured = np.asarray(measured, float)
    bias = np.clip(1.0 * (np.asarray(previous, float) - measured), -0.015, 0.015)
    target = measured + np.clip(corrected - measured + bias, -0.035, 0.035)
    limits = np.asarray(bounds, float)
    return (np.clip(target, limits[:, 0], limits[:, 1]), bias)

class ReplayPoseFeedback:

    def __init__(self, episode, objects):
        self.episode = episode
        self.objects = objects
        self.commands = {}
        self.offsets = {}
        self.withdraw_started = {}
        self.alignment_clearance_arm = None
        self.report = {'policy': 'lateral/tilt-gated measured object servo; bounded axial catch-up; fixed wrist during insertion', 'route_planning_calls': 0, 'correction_updates': 0, 'entries': []}
        self.servo_gain = getattr(getattr(episode, 'args', None), 'replay_servo_gain', 1.0)
        self.report['bounded_alignment_increment_gain'] = self.servo_gain
        self.tracking_feedback = getattr(getattr(episode, 'args', None), 'replay_tracking_feedback', False)
        if self.tracking_feedback:
            self.report['tracking_compensation'] = {'gain': 1.0, 'maximum_bias_rad': 0.015, 'maximum_target_deflection_rad': 0.035, 'updates': 0, 'maximum_observed_bias_rad': 0.0, 'maximum_observed_tracking_rad': 0.0}
        episode.result['replay_pose_feedback'] = self.report

    def wait_for_insertion(self, arm, command, source_index, action_index):
        """Pause source time for lateral/tilt convergence within the budget."""
        env = self.episode
        budget = getattr(getattr(env, 'args', None), 'replay_base_budget_s', 29.0)
        recovery = getattr(getattr(env, 'args', None), 'replay_contact_slow', False)
        maximum_wait = min(0.9 if recovery else 0.5, max(0.0, (28.95 if recovery else 29.5) - budget))
        initial_error = None
        self.alignment_clearance_arm = arm.index if getattr(getattr(env, 'args', None), 'replay_clearance_alignment', False) else None
        for tick in range(round(maximum_wait / env.physics_dt) + 1):
            states = env.states()
            (goal, goalr) = socket_relative_goal(self.objects[int(source_index)], states)
            error = rot(states['socket']).T @ (goal - states['charger']['position_m'])
            angle = float(np.degrees(Rotation.from_matrix(goalr @ rot(states['charger']).T).magnitude()))
            if initial_error is None:
                initial_error = {'socket_local_error_m': error.tolist(), 'angular_error_deg': angle}
            if insertion_entry_aligned(error, angle):
                self.alignment_clearance_arm = None
                self.report.setdefault('alignment_waits', []).append({'steps': tick, 'socket_local_error_m': error.tolist(), 'angular_error_deg': angle, 'initial_error': initial_error, 'maximum_wait_s': maximum_wait})
                return
            if tick == round(maximum_wait / env.physics_dt):
                break
            arm.mark('approach_holes')
            corrected = self.command(arm, command, source_index, action_index + tick)
            for other in env.arms:
                if other is arm:
                    other.command(corrected[:6], float(corrected[6]))
                else:
                    other.command(other.commanded[other.arm].copy(), float(other.commanded[other.grip[0]]))
            env.step()
        self.report.setdefault('alignment_wait_failures', []).append({'steps': tick, 'initial_error': initial_error, 'maximum_wait_s': maximum_wait, 'socket_local_error_m': error.tolist(), 'angular_error_deg': angle})
        self.alignment_clearance_arm = None
        raise RuntimeError(f'Insertion lateral/tilt alignment did not converge after {maximum_wait:.3f}s: {error.tolist()}m, {angle}deg')

    def command(self, arm, command, source_index, action_index):
        phase = arm.phase
        env = self.episode
        index = arm.index
        precise = phase in ('align_socket', 'approach_holes', 'insert')
        if not precise:
            if index not in self.offsets:
                return command
            if phase == 'release':
                return np.r_[command[:6] + self.offsets[index], command[6]]
            start = self.withdraw_started.setdefault(index, action_index)
            fade = max(0.0, 1.0 - (action_index - start) * env.physics_dt / 0.5)
            return np.r_[command[:6] + fade * self.offsets[index], command[6]]
        current_phase = self.commands.get(index, {}).get('phase')
        if current_phase != phase or action_index % 4 == 0:
            states = env.states()
            (goal, goalr) = socket_relative_goal(self.objects[int(source_index)], states)
            obj = states['charger']
            p = np.asarray(obj['position_m'])
            r = rot(obj)
            (ep, er) = arm.pose()
            error = goal - p
            original_error = error.copy()
            if self.alignment_clearance_arm == index:
                goal = goal + rot(states['socket'])[:, 2] * 0.012
                error = goal - p
            angle = float(np.degrees(Rotation.from_matrix(goalr @ r.T).magnitude()))
            if current_phase != phase:
                entry = {'phase': phase, 'step': env.step_count, 'position_error_m': float(np.linalg.norm(error)), 'angular_error_deg': angle}
                self.report['entries'].append(entry)
                if phase == 'insert':
                    if not insertion_entry_aligned(rot(states['socket']).T @ error, angle):
                        raise RuntimeError(f'Feedback replay insertion entry is not aligned: {entry}')
                    self.insert_rotation = er.copy()
            translation_limit = {'align_socket': 0.001, 'approach_holes': 0.00035, 'insert': 0.00015}[phase]
            if phase == 'insert' and np.linalg.norm(error) > 0.001:
                translation_limit = 0.00075
            if phase in ('align_socket', 'approach_holes'):
                translation_limit *= self.servo_gain
            dp = error * min(1.0, translation_limit / max(np.linalg.norm(error), 1e-12))
            delta = Rotation.from_matrix(goalr @ r.T).as_rotvec()
            angle_limit = 0.015 if phase == 'align_socket' else 0.006 if phase == 'approach_holes' else 0.003
            if phase in ('align_socket', 'approach_holes'):
                angle_limit *= self.servo_gain
            delta *= min(1.0, angle_limit / max(np.linalg.norm(delta), 1e-12))
            target = Rotation.from_rotvec(delta).as_matrix() @ er
            if phase == 'insert':
                target = self.insert_rotation
            q = arm.robot.get_joint_positions()[arm.arm]
            model = arm.kine.fk(q)
            mapping = model[:3, :3] @ er.T
            relative = er.T @ (p - ep)
            (corrected, _) = solve_servo_increment(arm.kine, model[:3, 3], model[:3, :3], relative, mapping @ dp, mapping @ target, q, np.eye(3), np.eye(3), max_joint_step=0.025)
            if self.tracking_feedback and phase in ('align_socket', 'approach_holes'):
                previous = np.asarray(arm.commanded[arm.arm], float).copy()
                (corrected, bias) = tracking_compensated_target(corrected, q, previous, arm.kine.bounds)
                report = self.report['tracking_compensation']
                report['updates'] += 1
                report['maximum_observed_bias_rad'] = max(report['maximum_observed_bias_rad'], float(np.max(np.abs(bias))))
                report['maximum_observed_tracking_rad'] = max(report['maximum_observed_tracking_rad'], float(np.max(np.abs(previous - q))))
            self.commands[index] = {'phase': phase, 'q': corrected}
            self.offsets[index] = corrected - command[:6]
            self.report['correction_updates'] += 1
            self.report['last_error'] = {'phase': phase, 'position_m': float(np.linalg.norm(error)), 'rotation_deg': angle}
            samples = self.report.setdefault('servo_diagnostics', [])
            if len(samples) < 500 and (action_index % 100 == 0 or current_phase != phase):
                samples.append(dict(step=env.step_count, phase=phase, position_m=p.tolist(), socket_local_error_m=(rot(states['socket']).T @ original_error).tolist(), angular_error_deg=angle, measured_joints=q.tolist(), target_joints=corrected.tolist(), ee_position_m=ep.tolist(), measured_grasp_local=(er.T @ (p - ep)).tolist(), clearance_recovery=self.alignment_clearance_arm == index))
        return np.r_[self.commands[index]['q'], command[6]]
