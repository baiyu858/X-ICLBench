from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import os
'Motor-only body grasp and measured relative-pose insertion without attachments.'
import copy
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from core.common.x5_kinematics import solve_servo_increment
from tasks.ICL011_plug_in_charger.collection_tools.expert.planning import plan_episode, plan_charger, rotation, seated_pose
from tasks.ICL011_plug_in_charger.collection_tools.expert.success import VERSION, evaluate, insertion_metrics
from tasks.ICL011_plug_in_charger.collection_tools.expert.timing import validate_speed, alignment_scale, is_fast, dwell
from tasks.ICL011_plug_in_charger.collection_tools.expert.insertion import axial_insertion_goal

class ChargerEpisode:

    def duration_steps(self, seconds):
        return max(1, int(round(seconds / getattr(self, 'physics_dt', 1 / 240))))

    def make_plan(self, metadata, charger_only=False):
        reference = getattr(self.args, 'route_reference', None)
        if is_fast(self) and (not reference):
            metadata = copy.deepcopy(metadata)
            reference = copy.deepcopy(reference or {})
            metadata['direct_route_first'] = True
        if reference:
            metadata = copy.deepcopy(metadata)
            metadata['route_reference'] = reference
            self.result['route_reference'] = reference
        planner = plan_charger if charger_only else plan_episode
        kwargs = {'route_solver': self.curobo_backend.solve_candidate} if self.curobo_backend else {}
        outcome = planner(metadata, self.repo, **kwargs)
        if reference:
            outcome['route_reference'] = reference
        if self.curobo_backend:
            outcome.update(planner_backend='curobo', continuous_ik_checked=False, curobo_trajectories_checked=True, collision_scope='cuRobo self/table/perimeter/other-arm proxies; sampled tool and held-object/table clearance; contact validation at runtime')
        return outcome

    def sample(self):
        robots = []
        for arm in self.arms:
            pose = np.concatenate([arm.pose()[0], Rotation.from_matrix(arm.pose()[1]).as_quat()[[3, 0, 1, 2]]])
            previous = getattr(self, '_previous_ee_pose', {}).get(arm.index)
            if previous is None:
                delta_xyz = np.zeros(3)
                delta_rot = np.zeros(3)
            else:
                delta_xyz = pose[:3] - previous[:3]
                q = Rotation.from_quat(np.roll(pose[3:], -1)) * Rotation.from_quat(np.roll(previous[3:], -1)).inv()
                delta_rot = q.as_rotvec()
            self._previous_ee_pose[arm.index] = pose.copy()
            robots.append({'joint_names': arm.names, 'positions': arm.robot.get_joint_positions().tolist(), 'velocities': arm.robot.get_joint_velocities().tolist(), 'joint_position_command': arm.commanded.tolist(), 'ee_pose_world_xyz_wxyz': pose.tolist(), 'ee_delta_world_xyz_rotvec': {'translation_m': delta_xyz.tolist(), 'rotation_rad': delta_rot.tolist(), 'reference': 'previous trajectory sample; first sample is zero'}, 'phase': arm.phase})
        timestamp = {'step': self.step_count, 'time_s': self.step_count * getattr(self, 'physics_dt', 1 / 240)}
        native = getattr(getattr(self, 'native_env', None), 'sim', None)
        if native is not None and hasattr(native, '_sim_step_counter'):
            timestamp['native_physics_step'] = int(native._sim_step_counter)
        self.stream.write(json.dumps(dict(timestamp, robots=robots, objects=self.states())) + '\n')
        self.joint_stream.write(json.dumps(dict(timestamp, robots=[{'joint_names': r['joint_names'], 'positions': r['positions'], 'velocities': r['velocities'], 'joint_position_command': r['joint_position_command'], 'phase': r['phase']} for r in robots])) + '\n')
        self.ee_pose_stream.write(json.dumps(dict(timestamp, robots=[{'ee_pose_world_xyz_wxyz': r['ee_pose_world_xyz_wxyz'], 'phase': r['phase']} for r in robots])) + '\n')
        self.ee_delta_stream.write(json.dumps(dict(timestamp, robots=[{'ee_delta_world_xyz_rotvec': r['ee_delta_world_xyz_rotvec'], 'phase': r['phase']} for r in robots])) + '\n')

    def drive(self, generator):
        for _ in generator:
            self.step()

    def hold(self, arm, count, grip=None):
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for _ in range(count):
            arm.command(q, self.closed if grip is None else grip)
            self.step()

    def grasp_drift(self, arm):
        s = self.states()[self.held_name]
        (p, r) = (np.asarray(s['position_m']), rotation(s['quaternion_wxyz']))
        (ep, er) = arm.pose()
        relative = er.T @ (p + r @ self.grasp_local - ep)
        translation = float(np.linalg.norm(relative - self.grasp_reference))
        orientation = float(np.degrees(np.linalg.norm(Rotation.from_matrix(er.T @ r @ self.grasp_rotation_reference.T).as_rotvec())))
        precise_insert = arm.phase == 'insert'
        translation_limit = 0.004 if precise_insert else 0.05
        if translation > translation_limit or (precise_insert and orientation > 6.0):
            self.result.setdefault('grasp_failures', []).append({'step': self.step_count, 'phase': arm.phase, 'translation_drift_m': translation, 'orientation_drift_deg': orientation})
            if not precise_insert:
                raise RuntimeError(f'{arm.phase}: {self.held_name} lost grasp: grasp-point separation {translation * 1000:.2f} mm exceeds 50 mm')
            raise RuntimeError(f'{arm.phase}: {self.held_name} slipped {translation * 1000:.2f} mm / {orientation:.2f} deg')
        return (translation, orientation)

    def verify_grasp_stability(self, arm, label):
        cached = getattr(self, '_last_stable_grasp', None)
        if is_fast(self) and cached and (cached[:3] == (self.step_count, arm.index, self.held_name)):
            report = {**cached[3], 'label': label, 'reused_same_measured_state': True}
            self.result.setdefault('grasp_stability_checks', []).append(report)
            return report
        window_s = dwell(self, 'grasp_window', 0.25)
        window = []
        required = self.duration_steps(window_s)
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        report = {'phase': arm.phase, 'label': label, 'stable': False, 'window_s': window_s, 'translation_limit_m': 0.003, 'rotation_limit_deg': 3.0}
        self.result.setdefault('grasp_stability_checks', []).append(report)
        for tick in range(self.duration_steps(dwell(self, 'grasp_timeout', 2.0))):
            arm.command(joints, self.closed)
            self.step()
            self.grasp_drift(arm)
            state = self.states()[self.held_name]
            (position, orientation) = arm.pose()
            relative_p = orientation.T @ (np.asarray(state['position_m']) - position)
            relative_r = orientation.T @ rotation(state['quaternion_wxyz'])
            window.append((relative_p, relative_r))
            if len(window) > required:
                window.pop(0)
            if len(window) < required:
                continue
            translation = max((float(np.linalg.norm(sample[0] - window[0][0])) for sample in window))
            angle = max((float(np.degrees(Rotation.from_matrix(sample[1] @ window[0][1].T).magnitude())) for sample in window))
            report.update(translation_change_m=translation, rotation_change_deg=angle, elapsed_s=(tick + 1) * getattr(self, 'physics_dt', 1 / 240))
            if translation < 0.003 and angle < 3.0:
                report.update(stable=True, relative_position_m=relative_p.tolist(), relative_quaternion_wxyz=np.roll(Rotation.from_matrix(relative_r).as_quat(), 1).tolist())
                self._last_stable_grasp = (self.step_count, arm.index, self.held_name, report.copy())
                return report
        raise RuntimeError(f'{arm.phase}: grasp remains unstable before descent: {report}')

    def prepare_insertion_grasp(self, arm):
        self.verify_grasp_stability(arm, 'pre_insertion')
        states = self.states()
        state = states[self.held_name]
        (goal, goalr) = seated_pose(states['socket'], self.plan['pair'], self.plan['flip'], self.geometry, 0.0155)
        position_error = float(np.linalg.norm(goal - state['position_m']))
        angular_error = float(np.degrees(Rotation.from_matrix(goalr @ rotation(state['quaternion_wxyz']).T).magnitude()))
        if position_error >= 0.002 or angular_error >= 1.5:
            raise RuntimeError(f'Insertion entry is not aligned: {position_error:.6f} m / {angular_error:.3f} deg')
        (translation, angle) = self.grasp_drift(arm)
        (position, orientation) = arm.pose()
        object_r = rotation(state['quaternion_wxyz'])
        self.grasp_reference = orientation.T @ (np.asarray(state['position_m']) + object_r @ self.grasp_local - position)
        self.grasp_rotation_reference = orientation.T @ object_r
        self.result['insertion_grasp_reference'] = {'step': self.step_count, 'source': 'stable measured grasp after hole approach', 'previous_translation_drift_m': translation, 'previous_orientation_drift_deg': angle, 'entry_position_error_m': position_error, 'entry_angular_error_deg': angular_error, 'grasp_point_in_link6_m': self.grasp_reference.tolist(), 'object_rotation_in_link6_wxyz': np.roll(Rotation.from_matrix(self.grasp_rotation_reference).as_quat(), 1).tolist()}

    def measured_descent_transport(self, arm, relative_above, seconds):
        for attempt in range(2):
            self.verify_grasp_stability(arm, f'pre_descent_attempt_{attempt + 1}')
            states = self.states()
            (goal, goalr) = seated_pose(states['socket'], self.plan['pair'], self.plan['flip'], self.geometry, relative_above)
            (path, report) = self.curobo_backend.plan_measured_descent(arm.index, states[self.held_name], goal, goalr, arm.phase)
            report['attempt'] = attempt + 1
            self.result.setdefault('measured_descent_plans', []).append(report)
            duration = max(min(seconds, 0.7), report['distance_m'] / (0.08 if os.environ.get('T11_NINE_REPAIR') == '20261118' else 0.06)) if is_fast(self) else max(seconds, report['distance_m'] / 0.02)
            self.drive(arm._execute_path(path, duration, self.closed, carrying=True))
            self.verify_grasp_stability(arm, f'post_descent_attempt_{attempt + 1}')
            states = self.states()
            state = states[self.held_name]
            (goal, goalr) = seated_pose(states['socket'], self.plan['pair'], self.plan['flip'], self.geometry, relative_above)
            position_error = float(np.linalg.norm(goal - state['position_m']))
            angular_error = float(np.degrees(Rotation.from_matrix(goalr @ rotation(state['quaternion_wxyz']).T).magnitude()))
            (position, orientation) = arm.pose()
            relative_p = orientation.T @ (np.asarray(state['position_m']) - position)
            relative_r = orientation.T @ rotation(state['quaternion_wxyz'])
            grasp_shift = float(np.linalg.norm(relative_p - report['relative_position_m']))
            grasp_angle = float(np.degrees(Rotation.from_matrix(relative_r @ rotation(report['relative_quaternion_wxyz']).T).magnitude()))
            report.update(executed=True, position_error_m=position_error, angular_error_deg=angular_error, execution_grasp_shift_m=grasp_shift, execution_grasp_rotation_deg=grasp_angle)
            if is_fast(self) and position_error < 0.012 and (angular_error < 3.0) and (grasp_shift < 0.005) and (grasp_angle < 5.0):
                report['requires_measured_servo_refinement'] = True
                return
            if position_error < 0.005 and angular_error < 3.0 and (grasp_shift < 0.005) and (grasp_angle < 5.0):
                return
        raise RuntimeError(f'{arm.phase}: measured-grasp descent did not track after replanning: {report}')

    def servo(self, arm, point, relative_above=None, seconds=3.0):
        if self.curobo_backend and arm.phase in ('align_socket', 'approach_holes') and (relative_above is not None):
            self.measured_descent_transport(arm, relative_above, seconds)
            if is_fast(self):
                states = self.states()
                state = states[self.held_name]
                (goal, goalr) = seated_pose(states['socket'], self.plan['pair'], self.plan['flip'], self.geometry, relative_above)
                error = np.asarray(goal) - state['position_m']
                angle = float(np.degrees(Rotation.from_matrix(goalr @ rotation(state['quaternion_wxyz']).T).magnitude()))
                if np.linalg.norm(error) < 0.00035 and angle < 0.2:
                    self.result.setdefault('servo_reports', []).append(dict(phase=arm.phase, controller='measured_descent_endpoint', converged=True, position_error_m=error.tolist(), angular_error_deg=angle, socket_relative=True))
                    return
        if self.curobo_backend and relative_above is None and (self.held_name != 'socket') and (arm.phase not in ('lift', 'raise_clear', 'orient_pins_down', 'transfer_above_socket') or (is_fast(self) and arm.phase == 'transfer_above_socket')):
            current = self.states()[self.held_name]
            (ep, er) = arm.pose()
            object_r = rotation(current['quaternion_wxyz'])
            relative_p = er.T @ (np.asarray(current['position_m']) - ep)
            relative_r = er.T @ object_r
            target_r = rotation(point['object_quaternion_wxyz']) @ relative_r.T
            target_p = np.asarray(point['object_position_m']) - target_r @ relative_p
            if is_fast(self) and arm.phase == 'transfer_above_socket':
                (path, report) = self.curobo_backend.plan_measured_descent(arm.index, current, np.asarray(point['object_position_m']), rotation(point['object_quaternion_wxyz']), arm.phase)
                self.result.setdefault('measured_transport_plans', []).append(report)
                duration = max(seconds, report['distance_m'] / (0.08 if os.environ.get('T11_NINE_REPAIR') == '20261118' else 0.06))
                self.drive(arm._execute_path(path, duration, self.closed, carrying=True))
                self.verify_grasp_stability(arm, 'post_transfer')
            else:
                self.drive(arm.move(target_p, target_r, seconds=seconds, grip=self.closed))
            measured = self.states()[self.held_name]
            transport_error = np.asarray(point['object_position_m']) - measured['position_m']
            transport_angle = float(np.degrees(Rotation.from_matrix(rotation(point['object_quaternion_wxyz']) @ rotation(measured['quaternion_wxyz']).T).magnitude()))
            if np.linalg.norm(transport_error) < 0.002 and transport_angle < 1.0:
                (drift, _) = self.grasp_drift(arm)
                self.result.setdefault('servo_reports', []).append({'phase': arm.phase, 'controller': 'curobo_transport', 'converged': True, 'position_error_m': transport_error.tolist(), 'angular_error_deg': transport_angle, 'final_grasp_drift_m': drift, 'socket_relative': False})
                return
        start = self.states()[self.held_name]
        (p0, r0) = (np.asarray(start['position_m']), rotation(start['quaternion_wxyz']))
        (goal, goalr) = (np.asarray(point['object_position_m']), rotation(point['object_quaternion_wxyz']))
        lift_only = self.held_name == 'charger' and arm.phase in ('lift', 'raise_clear')
        lift_ee_rotation = arm.pose()[1].copy() if lift_only else None
        angle = 0.0 if lift_only else np.linalg.norm(Rotation.from_matrix(goalr @ r0.T).as_rotvec())
        fine = relative_above is not None
        scale = alignment_scale(arm.phase, getattr(self, 'motion_speed', 1.0))
        socket_carry = arm.phase in ('lift_socket', 'orient_socket', 'transfer_socket', 'place_socket')
        charger_carry = arm.phase in ('lift', 'raise_clear', 'orient_pins_down', 'transfer_above_socket')
        precise_insert = arm.phase == 'insert'
        repaired = os.environ.get('T11_NINE_REPAIR') == '20261118'
        (insertion_ee_position, insertion_ee_rotation) = arm.pose()
        insertion_ee_position = insertion_ee_position.copy()
        insertion_ee_rotation = insertion_ee_rotation.copy()
        if precise_insert:
            socket = self.states()['socket']
            (seated, _) = seated_pose(socket, self.plan['pair'], self.plan['flip'], self.geometry, 0.0)
            insertion_axis = -rotation(socket['quaternion_wxyz'])[:, 2]
            goal = axial_insertion_goal(p0, seated, insertion_axis)
            goalr = r0.copy()
            angle = 0.0
            self.result['insertion_control'] = {'policy': 'fixed entry-axis material-point drive with bounded measured roll/lever compensation; no socket chasing' if repaired else 'fixed entry end-effector orientation; axial position drive; no socket chasing', 'entry_object_position_m': p0.tolist(), 'goal_object_position_m': goal.tolist(), 'axis_world': insertion_axis.tolist(), 'reference_final_trajectory_used': False, 'force_control': False}
        step_limit = 0.0001 if precise_insert else 0.00035 if fine else 0.0015 if socket_carry or charger_carry else 0.003
        angle_limit = 0.0015 if precise_insert else 0.006 if fine else 0.004 if socket_carry or charger_carry else 0.012
        if is_fast(self) and (not precise_insert):
            seconds = min(seconds, 0.45 if fine else 0.65)
            step_limit = 0.00035 if fine else 0.0035
            angle_limit = 0.006 if fine else 0.024
        if is_fast(self) and precise_insert:
            step_limit = 0.00015
        seconds /= scale
        step_limit *= scale
        angle_limit *= scale
        control_dt = 4 * getattr(self, 'physics_dt', 1 / 240)
        step_limit *= control_dt * 60
        angle_limit *= control_dt * 60
        ticks = max(int(seconds / control_dt), int(1.5 * np.linalg.norm(goal - p0) / step_limit), int(np.ceil(1.5 * angle / angle_limit)))
        slerp = Slerp([0, 1], Rotation.from_matrix([r0, goalr]))
        convergence_ticks = 4 if is_fast(self) and (not precise_insert) else 8
        converged = 0
        max_drift = 0.0
        progress_error = None
        last_socket = np.asarray(self.states()['socket']['position_m'])
        for tick in range(ticks + int(round(4 / control_dt))):
            states = self.states()
            s = states[self.held_name]
            (p, r) = (np.asarray(s['position_m']), rotation(s['quaternion_wxyz']))
            (drift, _) = self.grasp_drift(arm)
            max_drift = max(max_drift, drift)
            if fine and (not precise_insert):
                (goal, goalr) = seated_pose(states['socket'], self.plan['pair'], self.plan['flip'], self.geometry, relative_above)
                if np.linalg.norm(np.asarray(states['socket']['position_m']) - last_socket) > 0.025:
                    raise RuntimeError('Socket moved more than 25 mm during alignment/insertion')
            progress = min(1.0, (tick + 1) / max(1, ticks))
            progress = progress * progress * (3 - 2 * progress)
            desired_p = p0 * (1 - progress) + goal * progress
            desired_r = Rotation.from_rotvec(Rotation.from_matrix(goalr @ r0.T).as_rotvec() * progress).as_matrix() @ r0 if fine else slerp(progress).as_matrix()
            error = goal - p
            angular = float(np.degrees(np.linalg.norm(Rotation.from_matrix(goalr @ r.T).as_rotvec())))
            if tick % max(1, int(round(2 / control_dt))) == 0:
                current_error = float(np.linalg.norm(error)) + (0.0 if lift_only else 0.05 * np.radians(angular))
                stall_error = 0.002 if precise_insert else 0.01
                stall_progress = 0.0001 if precise_insert else 0.0005
                if progress_error is not None and current_error > stall_error and (progress_error - current_error < stall_progress):
                    raise RuntimeError(f'{arm.phase}: servo stalled for 2 s; position_error={np.linalg.norm(error):.6f} m, angle={angular:.3f} deg')
                progress_error = current_error
            if tick >= ticks:
                if precise_insert:
                    pos_ok = np.linalg.norm(error[:2]) < 0.0002 and abs(error[2]) < 0.00045
                    angle_tolerance = 0.15
                elif fine:
                    pos_ok = np.linalg.norm(error) < 0.002
                    angle_tolerance = 1.5
                elif socket_carry:
                    pos_ok = np.linalg.norm(error) < 0.01
                    angle_tolerance = 10.0
                elif lift_only:
                    pos_ok = np.linalg.norm(error) < 0.005
                    angle_tolerance = 1.0
                else:
                    pos_ok = np.linalg.norm(error) < 0.002
                    angle_tolerance = 1.0
                converged = converged + 1 if pos_ok and (lift_only or angular < angle_tolerance) else 0
                if converged >= convergence_ticks:
                    break
            dp = desired_p - p
            dp *= min(1.0, step_limit / max(np.linalg.norm(dp), 1e-12))
            delta = Rotation.from_matrix(desired_r @ r.T).as_rotvec()
            delta *= min(1.0, angle_limit / max(np.linalg.norm(delta), 1e-12))
            (ep, er) = arm.pose()
            target_er = Rotation.from_rotvec(delta).as_matrix() @ er
            if lift_only:
                target_er = lift_ee_rotation
            q = arm.robot.get_joint_positions()[arm.arm]
            if precise_insert:
                desired_ee = insertion_ee_position + (desired_p - p0)
                dp = desired_ee - ep
                dp *= min(1.0, step_limit / max(np.linalg.norm(dp), 1e-12))
                target_er = insertion_ee_rotation
                if repaired:
                    correction = Rotation.from_matrix(goalr @ r.T).as_rotvec()
                    correction *= min(1.0, 0.0003 / max(np.linalg.norm(correction), 1e-12))
                    target_er = Rotation.from_rotvec(correction).as_matrix() @ er
                model = arm.kine.fk(q)
                measured_to_model = model[:3, :3] @ er.T
                relative = np.zeros(3)
                if repaired:
                    dp = desired_p - p
                    dp *= min(1.0, step_limit / max(np.linalg.norm(dp), 1e-12))
                    relative = er.T @ (p - ep)
                (command, scale) = solve_servo_increment(arm.kine, model[:3, 3], model[:3, :3], relative, measured_to_model @ dp, measured_to_model @ target_er, q, np.eye(3), np.eye(3))
            else:
                (command, scale) = solve_servo_increment(arm.kine, ep, er, er.T @ (p - ep), dp, target_er, q, np.eye(3), np.eye(3))
            joint_error = float(np.max(np.abs(q - arm.commanded[arm.arm])))
            if fine and joint_error > 0.04:
                raise RuntimeError(f'{arm.phase}: joint tracking deflection {joint_error:.4f} rad')
            if arm.phase == 'insert':
                metric = insertion_metrics(states, self.geometry, self.plan['pair'], self.native_boxes)
                if metric['body_shell_penetration_proxy_m'] > 0.0007:
                    raise RuntimeError('Charger body pushed into socket shell')
                if any((b['floor_clearance_m'] < 0.0005 for b in metric['blades'])):
                    raise RuntimeError('Blade approaching socket floor')
                if any((b['sections_checked'] and (not b['sections_inside']) for b in metric['blades'])):
                    self.result['insertion_aperture_failure'] = {'step': self.step_count, 'metrics': metric, 'end_effector_displacement_m': (ep - insertion_ee_position).tolist(), 'end_effector_rotation_deg': float(np.degrees(Rotation.from_matrix(er @ insertion_ee_rotation.T).magnitude())), 'object_displacement_m': (p - p0).tolist(), 'joint_tracking_error_rad': joint_error, 'model_position_bias_m': (model[:3, 3] - ep).tolist()}
                    raise RuntimeError('Blade cross-section outside selected socket aperture; see insertion_aperture_failure in result.json')
            for _ in range(4):
                arm.command(command, self.closed)
                self.step()
        report = {'phase': arm.phase, 'converged': converged >= convergence_ticks, 'maximum_grasp_drift_m': max_drift, 'position_error_m': error.tolist(), 'angular_error_deg': angular, 'socket_relative': fine, 'object_orientation_required': not lift_only}
        self.result.setdefault('servo_reports', []).append(report)
        if converged < convergence_ticks:
            raise RuntimeError(f'{arm.phase}: measured pose servo did not converge: {report}')

    def move_socket(self, plan):
        self.held_name = 'socket'
        self.grasp_local = np.asarray(plan['grasp_local_m'])
        self.closed = plan['closed_command_m']
        for a in self.arms:
            a.target = None
        arm = self.arms[plan['arm']]
        arm.target = 1
        initial = self.states()['socket']
        for point in plan['waypoints'][:2]:
            arm.mark(point['phase'])
            self.drive(arm.move(np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']), seconds=1.2, grip=0.044, cartesian=point['cartesian']))
        arm.mark('close_socket_body')
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for tick in range(self.duration_steps(dwell(self, 'grip_total', 1.0))):
            arm.command(q, 0.044 + (self.closed - 0.044) * min(1.0, (tick + 1) / self.duration_steps(dwell(self, 'grip_ramp', 0.8))))
            self.step()
        state = self.states()['socket']
        (ep, er) = arm.pose()
        r = rotation(state['quaternion_wxyz'])
        self.grasp_reference = er.T @ (np.asarray(state['position_m']) + r @ self.grasp_local - ep)
        self.grasp_rotation_reference = er.T @ r
        lift = plan['waypoints'][2]
        arm.mark('lift_socket')
        self.result['socket_transfer_execution_controller'] = {'controller': 'measured Cartesian incremental IK', 'nominal_planner': 'cuRobo', 'uses_curobo_joint_samples': False, 'collision_validation': 'cuRobo nominal route only; incremental IK execution is not fully collision-certified'}
        self.servo(arm, lift, seconds=2.5)
        minimum = float('inf')
        for _ in range(self.duration_steps(dwell(self, 'lift_verify', 0.5))):
            self.hold(arm, 1)
            self.grasp_drift(arm)
            state = self.states()['socket']
            minimum = min(minimum, state['position_m'][2] - initial['position_m'][2])
        self.result['socket_transfer_post_lift_velocity'] = {'linear_m_s': float(state['speed']), 'angular_rad_s': float(state['angular_speed'])}
        if minimum < 0.04:
            raise RuntimeError('Socket body grasp did not sustain measured lift')
        self.result['socket_transfer_measured_lift_m'] = minimum
        withdrawal_joints = None
        for point in plan['waypoints'][3:]:
            if point['phase'] == 'place_socket':
                withdrawal_joints = arm.robot.get_joint_positions()[arm.arm].copy()
            arm.mark(point['phase'])
            self.servo(arm, point, seconds=3.0)
        arm.mark('release_socket')
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for tick in range(self.duration_steps(dwell(self, 'grip_total', 1.0))):
            arm.command(q, self.closed + (0.044 - self.closed) * min(1.0, (tick + 1) / self.duration_steps(dwell(self, 'grip_ramp', 0.8))))
            self.step()
        self.withdraw_socket(arm, withdrawal_joints)
        self.drive(arm.park())
        arm.target = None
        for _ in range(self.duration_steps(dwell(self, 'socket_settle', 1.0))):
            self.step()
        final = self.states()['socket']
        error = float(np.linalg.norm(np.asarray(final['position_m']) - plan['target_position_m']))
        tilt = float(np.degrees(np.arccos(np.clip(rotation(final['quaternion_wxyz'])[2, 2], -1, 1))))
        self.result['socket_transfer_result'] = {'position_error_m': error, 'tilt_deg': tilt, 'state': final}
        if error > 0.03 or tilt > 10.0 or final['speed'] > 0.05:
            raise RuntimeError('Moved socket did not settle upright near target')
        if (getattr(self.args, 'route_reference', None) or {}).get('initial_charger_clearance_m'):
            states = self.states()
            delta = np.asarray(states['charger']['position_m']) - np.asarray(self.initial['charger']['position_m'])
            self.result['charger_during_socket_transfer'] = {'displacement_m': delta.tolist(), 'norm_m': float(np.linalg.norm(delta)), 'limit_m': 0.003}
            if np.linalg.norm(delta) > 0.003:
                raise RuntimeError('Socket placement displaced initial charger beyond 3mm')
        self.held_name = 'charger'
        self.grasp_local = np.asarray(self.geometry['grasp_local_m'])
        self.closed = self.geometry['grip_closed_command_m']

    def withdraw_socket(self, arm, withdrawal_joints):
        arm.mark('withdraw_socket')
        if self.curobo_backend:
            if withdrawal_joints is None:
                raise RuntimeError('Missing measured socket pre-placement configuration')
            self.result['socket_withdrawal'] = {'policy': 'curobo_return_to_measured_preplacement_joints', 'goal_joints_rad': np.asarray(withdrawal_joints).tolist()}
            self.drive(arm.move_joints(withdrawal_joints, seconds=2.0, grip=0.044))
        else:
            (ep, er) = arm.pose()
            self.drive(arm.move(ep + [0, 0, 0.14], er, seconds=2.0, grip=0.044))

    def run(self):
        for _ in range(self.duration_steps(dwell(self, 'initial_settle', 2.0))):
            self.step()
        self.initial = self.states()
        self.result['initial_states'] = copy.deepcopy(self.initial)
        if any((s['speed'] > 0.02 or s['angular_speed'] > 0.3 for s in self.initial.values())):
            raise RuntimeError('Initial official layout did not settle')
        for (name, s) in self.initial.items():
            self.metadata['objects'][name].update(position_m=s['position_m'], quaternion_wxyz=s['quaternion_wxyz'])
        for arm in self.arms:
            (ep, er) = arm.pose()
            t = arm.kine.fk(arm.robot.get_joint_positions()[arm.arm])
            if np.linalg.norm(ep - t[:3, 3]) > 0.004 or np.degrees(np.linalg.norm(Rotation.from_matrix(er @ t[:3, :3].T).as_rotvec())) > 2.0:
                raise RuntimeError('Runtime link6 differs from shared URDF FK')
        if not self.args.audit_only:
            self.setup_video()
        planned = self.make_plan(self.metadata)
        (self.args.output_dir / 'expert_plan.json').write_text(json.dumps(planned, indent=2) + '\n')
        self.result['planning_status'] = planned['status']
        if planned['status'] != 'planned':
            raise RuntimeError(planned['failure'])
        self.plan = planned['plan']
        arm = self.arms[self.plan['arm']]
        arm.target = 0
        self.result['socket_pair'] = self.plan['socket_pair']
        if self.args.audit_only:
            self.result['audit_passed'] = True
            return
        if planned.get('socket_transfer') is not None:
            self.move_socket(planned['socket_transfer'])
            measured_metadata = copy.deepcopy(self.metadata)
            for (name, state) in self.states().items():
                measured_metadata['objects'][name].update(position_m=state['position_m'], quaternion_wxyz=state['quaternion_wxyz'])
            replanned = self.make_plan(measured_metadata, charger_only=True)
            (self.args.output_dir / 'expert_plan_after_socket_transfer.json').write_text(json.dumps(replanned, indent=2) + '\n')
            if replanned['status'] != 'planned':
                raise RuntimeError('No charger route after measured socket placement')
            self.plan = replanned['plan']
            arm = self.arms[self.plan['arm']]
            arm.target = 0
            self.result['socket_pair'] = self.plan['socket_pair']
        for point in self.plan['waypoints'][:2]:
            arm.mark(point['phase'])
            self.drive(arm.move(np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']), seconds=1.2, grip=0.044, cartesian=point['cartesian']))
        arm.mark('close_on_body')
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for tick in range(self.duration_steps(dwell(self, 'grip_total', 1.0))):
            arm.command(q, 0.044 + (self.closed - 0.044) * min(1.0, (tick + 1) / self.duration_steps(dwell(self, 'grip_ramp', 0.8))))
            self.step()
        state = self.states()['charger']
        (ep, er) = arm.pose()
        r = rotation(state['quaternion_wxyz'])
        self.grasp_reference = er.T @ (np.asarray(state['position_m']) + r @ self.grasp_local - ep)
        self.grasp_rotation_reference = er.T @ r
        self.result['grasp_diagnostics'] = {'actual_finger_positions_m': arm.robot.get_joint_positions()[arm.grip].tolist(), 'closed_command_m': self.closed, 'before_lift_state': state}
        lift = self.plan['waypoints'][2]
        arm.mark('lift')
        self.servo(arm, lift, seconds=1.4)
        lift_samples = []
        for _ in range(self.duration_steps(dwell(self, 'lift_verify', 0.5))):
            self.hold(arm, 1)
            self.grasp_drift(arm)
            lift_samples.append(self.states()['charger']['position_m'][2] - self.initial['charger']['position_m'][2])
        self.measured_lift = float(min(lift_samples))
        self.result['measured_sustained_lift_m'] = self.measured_lift
        if self.measured_lift < 0.04:
            raise RuntimeError('Body grasp did not sustain a 40 mm measured lift')
        for point in self.plan['waypoints'][3:]:
            if point['phase'] == 'insert':
                self.prepare_insertion_grasp(arm)
            arm.mark(point['phase'])
            above = {'align_socket': 0.035, 'approach_holes': 0.0155, 'insert': 0.0}.get(point['phase'])
            self.servo(arm, point, relative_above=above, seconds=2.0 if above is not None else 1.5)
            if point['phase'] == 'orient_pins_down':
                self.verify_grasp_stability(arm, 'post_orientation')
        metrics = insertion_metrics(self.states(), self.geometry, self.plan['pair'], self.native_boxes)
        self.result['before_release_metrics'] = metrics
        if not metrics['passed']:
            raise RuntimeError('Both blades not correctly inserted before release')
        arm.mark('release')
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for tick in range(self.duration_steps(dwell(self, 'grip_total', 1.0))):
            arm.command(q, self.closed + (0.044 - self.closed) * min(1.0, (tick + 1) / self.duration_steps(dwell(self, 'grip_ramp', 0.8))))
            self.step()
        arm.mark('withdraw')
        (ep, er) = arm.pose()
        self.drive(arm.move(ep - er[:, 0] * 0.08, er, seconds=2.0, grip=0.044))
        arm.mark('retreat_up')
        (ep, er) = arm.pose()
        self.drive(arm.move(ep + [0, 0, 0.14], er, seconds=2.0, grip=0.044))
        self.drive(arm.park())
        arm.target = None
        window = []
        for tick in range(self.duration_steps(dwell(self, 'final_total', 2.0))):
            self.step()
            if tick >= self.duration_steps(dwell(self, 'final_delay', 1.5)):
                window.append(self.states())
        opened = all((min(a.robot.get_joint_positions()[a.grip]) > 0.035 for a in self.arms))
        parked = all((np.max(np.abs(a.robot.get_joint_positions()[a.arm] - self.parking[a.index])) < 0.05 for a in self.arms))
        s = self.states()['charger']
        cp = np.asarray(s['position_m'])
        retreated = all((np.linalg.norm(a.pose()[0] + a.pose()[1] @ a.tcp - cp) > 0.1 for a in self.arms))
        outcome = evaluate(window, self.geometry, self.plan['pair'], self.native_boxes, opened, parked, retreated, self.measured_lift, physics_dt=getattr(self, 'physics_dt', 1 / 240))
        self.result.update(success=outcome['success'], score=outcome['score'], success_contract=outcome)
        self.result['failure_reasons'].extend(outcome['failure_reasons'])
