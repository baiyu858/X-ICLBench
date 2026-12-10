from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import os
'cuRobo task-space routes for measured T11 evaluation scenes and motor execution.'
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from core.common.x5_execution import X5ArmExpert
from core.common.curobo_planning import CuroboPlanningBackend, resample_path
from core.common.curobo_scene import boxes_overlap
from tasks.ICL011_plug_in_charger.collection_tools.expert.planning import corners, quaternion, rotation, tool_mesh_vertices
from tasks.ICL011_plug_in_charger.collection_tools.expert.timing import transit_timing, is_fast, retime_path

class CuroboBackend(CuroboPlanningBackend):

    def planning_bounds(self, name, low, high):
        state = getattr(self, '_planning_socket_state', None)
        if name == 'socket' and state is not None:
            vertices = corners(self.env.geometry['socket_bounds_m']) @ rotation(state['quaternion_wxyz']).T + state['position_m']
            return (vertices.min(axis=0), vertices.max(axis=0))
        return (low, high)

    def check_path(self, index, path, grip, geometry=None, relative=None, phase='', carried_name=None):
        hard_scene = self.env.result.get('hard_scene', {})
        if hard_scene.get('reserved_robot_workspace'):
            if not hasattr(self, '_full_arm_path_guard'):
                from tasks.ICL011_plug_in_charger.collection_tools.layout_review.workspace_guard import FullArmPathGuard
                self._full_arm_path_guard = FullArmPathGuard(hard_scene, self.env.configs)
            self._full_arm_path_guard.check(index, path, grip, phase)
        kine = self.env.arms[index].kine
        mesh = tool_mesh_vertices(str(self.env.repo), round(float(grip), 5))
        lifting = phase in ('lift', 'lift_socket')
        minimum = 0.7648 if phase == 'place_socket' or lifting else 0.766
        initial_bottom = None
        if relative is not None and lifting:
            t0 = kine.fk(path[0])
            (rel_p, rel_r) = relative
            (p0, r0) = (t0[:3, 3] + t0[:3, :3] @ rel_p, t0[:3, :3] @ rel_r)
            initial_bottom = float((corners(geometry) @ r0.T + p0)[:, 2].min())
            minimum = max(minimum, initial_bottom - 0.0002)
        indices = np.arange(len(path)) if lifting else np.unique(np.r_[np.linspace(0, len(path) - 1, min(len(path), 160)).astype(int), len(path) - 1])
        obstacles = []
        if relative is not None:
            for (name, box) in self.active_scene['cuboid'].items():
                if name.startswith('obstacle_'):
                    half = np.asarray(box['dims']) / 2
                    obstacles.append((name, np.array(box['pose'][:3]), rotation(box['pose'][3:]), np.vstack([-half, half])))
        for sample in indices:
            t = kine.fk(path[sample])
            if (mesh @ t[:3, :3].T + t[:3, 3])[:, 2].min() < 0.7655:
                raise ValueError(f'{phase}: cuRobo swept finger/palm mesh intersects table')
            if relative is not None:
                (relative_p, relative_r) = relative
                (p, r) = (t[:3, 3] + t[:3, :3] @ relative_p, t[:3, :3] @ relative_r)
                bottom = float((corners(geometry) @ r.T + p)[:, 2].min())
                if bottom < minimum:
                    raise ValueError(f'{phase}: cuRobo held object intersects table; sample={sample}/{len(path) - 1}, bottom={bottom:.6f}m, allowed_floor={minimum:.6f}m, initial_bottom={initial_bottom}')
                if lifting and sample == len(path) - 1 and (bottom - initial_bottom < 0.04):
                    raise ValueError(f'{phase}: cuRobo lift endpoint gained only {(bottom - initial_bottom) * 1000:.3f}mm; requires 40mm')
                base = kine.base
                (local_p, local_r) = (base[:3, :3].T @ (p - base[:3, 3]), base[:3, :3].T @ r)
                for (name, other_p, other_r, other_bounds) in obstacles:
                    if boxes_overlap(local_p, local_r, geometry, other_p, other_r, other_bounds):
                        if name.startswith('obstacle_clutter_'):
                            guard = getattr(self.env, 'hard_clearance', None)
                            if guard is None or carried_name is None:
                                raise RuntimeError('Planned clutter mesh verification unavailable')
                            evidence = guard.planned_intersection(carried_name, p, r, int(name.removeprefix('obstacle_clutter_')))
                            if evidence:
                                raise ValueError(f'{phase}: planned held-object mesh intersects {name}: {evidence}')
                        else:
                            raise ValueError(f'{phase}: carried-object bounds overlap planner proxy {name}; mesh collision unconfirmed')

    def plan_measured_descent(self, index, state, goal, goal_rotation, phase):
        arm = self.env.arms[index]
        (position, orientation) = arm.pose()
        relative_p = orientation.T @ (np.asarray(state['position_m']) - position)
        relative_r = orientation.T @ rotation(state['quaternion_wxyz'])
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        grip = float(max(np.max(arm.robot.get_joint_positions()[arm.grip]), self.env.closed))
        start = np.asarray(state['position_m'])
        start_r = rotation(state['quaternion_wxyz'])
        distance = float(np.linalg.norm(goal - start))
        angle = float(Rotation.from_matrix(goal_rotation @ start_r.T).magnitude())
        spacing = 0.03 if is_fast(self.env) else 0.01
        rotation_spacing = 2.0
        count = max(1, int(np.ceil(distance / spacing)), int(np.ceil(angle / np.radians(rotation_spacing))))
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix([start_r, goal_rotation]))
        segments = []
        maximum_angle = 0.0
        for number in range(1, count + 1):
            progress = number / count
            object_p = start + (goal - start) * progress
            object_r = slerp(progress).as_matrix()
            target_r = object_r @ relative_r.T
            target_p = object_p - target_r @ relative_p
            path = self.plan_pose(index, current, target_p, target_r, phase, 'charger')
            self.check_path(index, path, grip, self.env.geometry['charger_bounds_m'], (relative_p, relative_r), phase, carried_name='charger')
            for joints in path:
                predicted_r = arm.kine.fk(joints)[:3, :3] @ relative_r
                deviation = float(np.degrees(Rotation.from_matrix(object_r @ predicted_r.T).magnitude()))
                maximum_angle = max(maximum_angle, deviation)
                if deviation > 5.0:
                    raise RuntimeError(f'{phase}: measured-grasp descent path rotates charger {deviation:.2f} deg from segment target')
            segments.append(path if not segments else path[1:])
            current = path[-1]
        path = np.concatenate(segments, axis=0)
        report = {'phase': phase, 'arm': index, 'planner': 'curobo_measured_grasp_descent', 'relative_position_m': relative_p.tolist(), 'relative_quaternion_wxyz': quaternion(relative_r), 'measured_finger_position_m': grip, 'goal_position_m': np.asarray(goal).tolist(), 'goal_quaternion_wxyz': quaternion(goal_rotation), 'distance_m': distance, 'segments': count, 'samples': len(path), 'maximum_planned_orientation_error_deg': maximum_angle, 'collision_scope': self.env.result.get('collision_scope'), 'positions_rad': path.tolist()}
        with (self.env.args.output_dir / 'measured_descent_paths.jsonl').open('a') as stream:
            stream.write(json.dumps(report) + '\n')
        return (path, {key: value for (key, value) in report.items() if key != 'positions_rad'})

    def solve_candidate(self, plan, kine, geometry, repo, continuous):
        previous = getattr(self, '_planning_socket_state', None)
        self._planning_socket_state = plan.get('planning_socket_state')
        try:
            return self._solve_candidate(plan, kine, geometry, repo, continuous)
        finally:
            self._planning_socket_state = previous

    def _solve_candidate(self, plan, kine, geometry, repo, continuous):
        index = plan['arm']
        arm = self.env.arms[index]
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        (endpoints, segments) = ([], [])
        grasp_relative = None
        for (i, point) in enumerate(plan['waypoints']):
            phase = point['phase']
            held = plan.get('object', 'charger') if i >= 2 else None
            path = self.plan_pose(index, q, point['ee_position_m'], rotation(point['ee_quaternion_wxyz']), phase, held)
            relative = None
            if held:
                if grasp_relative is None:
                    state = self.env.states()[held]
                    pickup = arm.kine.fk(q)
                    grasp_relative = (pickup[:3, :3].T @ (np.array(state['position_m']) - pickup[:3, 3]), pickup[:3, :3].T @ rotation(state['quaternion_wxyz']))
                relative = grasp_relative
            self.check_path(index, path, point['grip_m'], geometry['charger_bounds_m'], relative, phase, carried_name=held)
            increments = np.diff(np.vstack([q, path]), axis=0)
            segments.append({'phase': phase, 'samples': len(path), 'planner': 'curobo', 'max_joint_increment_rad': float(np.abs(increments).max())})
            q = path[-1]
            endpoints.append(q.tolist())
        plan.update(endpoint_joints_rad=endpoints, continuous_paths=segments, planner_backend='curobo')
        return plan

class CuroboArm(X5ArmExpert):

    def move(self, pos, rot, seconds=2.0, grip=0.044, cartesian=True):
        backend = self.env.curobo_backend
        q0 = self.robot.get_joint_positions()[self.arm].copy()
        carrying = grip < 0.035 and self.env.grasp_reference is not None
        carried = self.env.held_name if carrying else None
        path = backend.plan_pose(self.index, q0, pos, rot, self.phase, carried)
        geometry = relative = None
        if carrying:
            state = self.env.states()[carried]
            (ep, er) = self.pose()
            relative = (er.T @ (np.array(state['position_m']) - ep), er.T @ rotation(state['quaternion_wxyz']))
            geometry = self.env.geometry[carried + '_bounds_m']
        backend.check_path(self.index, path, grip, geometry, relative, self.phase, carried_name=carried)
        yield from self._execute_path(path, seconds, grip, carrying)
        (actual_p, actual_r) = self.pose()
        if os.environ.get('T11_NINE_REPAIR') == '20261118' and self.phase == 'approach_body':
            for _ in range(self.env.duration_steps(0.25)):
                if np.linalg.norm(actual_p - pos) <= self.env.tracking_position_tolerance_m:
                    break
                self.command(path[-1], grip)
                yield
                (actual_p, actual_r) = self.pose()
        if os.environ.get('T11_NINE_REPAIR') == '20261118' and self.phase == 'approach_body' and (not carrying):
            from core.common.x5_kinematics import solve_servo_increment
            for _ in range(30):
                if np.linalg.norm(actual_p - pos) <= self.env.tracking_position_tolerance_m and Rotation.from_matrix(rot @ actual_r.T).magnitude() <= np.radians(self.env.tracking_angle_tolerance_deg):
                    break
                q = self.robot.get_joint_positions()[self.arm].copy()
                model = self.kine.fk(q)
                dp = np.asarray(pos) - actual_p
                dp *= min(1.0, 0.0005 / max(np.linalg.norm(dp), 1e-12))
                dr = Rotation.from_matrix(rot @ actual_r.T).as_rotvec()
                dr *= min(1.0, 0.003 / max(np.linalg.norm(dr), 1e-12))
                mapping = model[:3, :3] @ actual_r.T
                goal_r = mapping @ Rotation.from_rotvec(dr).as_matrix() @ actual_r
                (command, _) = solve_servo_increment(self.kine, model[:3, 3], model[:3, :3], np.zeros(3), mapping @ dp, goal_r, q, np.eye(3), np.eye(3))
                backend.check_path(self.index, np.stack([q, command]), grip, None, None, self.phase)
                for _tick in range(4):
                    self.command(command, grip)
                    yield
                (actual_p, actual_r) = self.pose()
        error = float(np.linalg.norm(actual_p - pos))
        angle = float(np.degrees(Rotation.from_matrix(rot @ actual_r.T).magnitude()))
        position_limit = self.env.tracking_position_tolerance_m
        angle_limit = self.env.tracking_angle_tolerance_deg
        if not carrying and grip >= 0.035 and (self.phase in ('withdraw', 'retreat_up')):
            position_limit = max(position_limit, 0.008)
            angle_limit = max(angle_limit, 6.0)
        if hasattr(self.env, 'result'):
            self.env.result.setdefault('motor_tracking_reports', []).append({'phase': self.phase, 'arm': self.index, 'position_error_m': error, 'angle_error_deg': angle, 'position_limit_m': position_limit, 'angle_limit_deg': angle_limit, 'carrying': carrying})
        if error > position_limit or angle > angle_limit:
            raise RuntimeError(f'{self.phase}: cuRobo motor tracking error {error * 1000:.3f}mm/{angle:.3f}deg')

    def _execute_path(self, path, seconds, grip, carrying=False):
        requested_seconds = seconds
        (seconds, settle_steps) = transit_timing(self.phase, seconds, getattr(self.env, 'motion_speed', 1.0), getattr(self.env, 'execution_profile', 'standard'))
        if is_fast(self.env) and carrying:
            if self.phase in ('align_socket', 'approach_holes', 'transfer_above_socket'):
                seconds = requested_seconds
        dt = getattr(self.env, 'physics_dt', 1 / 240)
        if is_fast(self.env) or getattr(self.env, 'execution_profile', 'standard') == 'swift':
            path = retime_path(path, seconds, dt, carrying)
            geometry = relative = None
            if carrying:
                name = self.env.held_name
                state = self.env.states()[name]
                (ep, er) = self.pose()
                relative = (er.T @ (np.asarray(state['position_m']) - ep), er.T @ rotation(state['quaternion_wxyz']))
                geometry = self.env.geometry[name + '_bounds_m']
            self.env.curobo_backend.check_path(self.index, path, grip, geometry, relative, self.phase, carried_name=self.env.held_name if carrying else None)
        else:
            path = resample_path(path, int(np.ceil(seconds / dt)))
        if hasattr(self.env, 'result'):
            self.env.result.setdefault('motion_timing', []).append({'arm': self.index, 'phase': self.phase, 'requested_duration_s': requested_seconds, 'minimum_duration_s': seconds, 'executed_path_samples': len(path), 'settle_steps': settle_steps})
        for q in path:
            self.command(q, grip)
            yield
            if carrying:
                self.env.grasp_drift(self)
        for _ in range(int(np.ceil(settle_steps / (240 * getattr(self.env, 'physics_dt', 1 / 240))))):
            self.command(path[-1], grip)
            yield
            if carrying:
                self.env.grasp_drift(self)

    def move_joints(self, goal, seconds=2.0, grip=0.044):
        if grip < 0.035:
            raise ValueError('Joint return requires an open, empty gripper')
        backend = self.env.curobo_backend
        current = self.robot.get_joint_positions()[self.arm].copy()
        path = backend.plan_joints(self.index, current, np.asarray(goal), self.phase)
        backend.check_path(self.index, path, grip, phase=self.phase)
        yield from self._execute_path(path, seconds, grip)
        error = float(np.max(np.abs(self.robot.get_joint_positions()[self.arm] - goal)))
        if error > 0.05:
            raise RuntimeError(f'{self.phase}: cuRobo joint tracking error {error:.6f}rad')

    def park(self):
        self.mark('exit_frame')
        yield from self.move_joints(np.array(self.env.parking[self.index]), seconds=1.8)
        self.mark('outside_frame')
