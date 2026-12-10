"""Real PhysX stage-2 validation; every motion is a bounded drive target."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from .control import MotionSafety, QuinticTrajectory, hand_preset
from .ik import ROKAEIK
from .kinematics import PalmKinematics, pose_error, shifted_pose


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


class Stage2Experiment:
    sides = ('left', 'right')

    def __init__(self, sim, scene, manager, contracts, config, output, result):
        self.sim, self.scene, self.manager = sim, scene, manager
        self.cfg, self.out, self.result = config, Path(output), result
        self.dt, self.step, self.segment_id = config['dt'], 0, -1
        self.robots = {s: scene[f'robot{i}'] for i, s in enumerate(self.sides)}
        self.arm = {r.side: list(r.arm_joint_indices) for r in manager.robot_list}
        self.hand = {r.side: list(r.gripper_joint_indices) for r in manager.robot_list}
        self.palm = {s: r.find_bodies(f'{s}_palm_link')[0][0] for s, r in self.robots.items()}
        self.home = np.stack([r.data.default_joint_pos[0].cpu().numpy() for r in self.robots.values()]).astype(float)
        self.limits = np.stack([r.data.joint_pos_limits[0].cpu().numpy() for r in self.robots.values()]).astype(float)
        self.command = self.home.copy()
        self.root_initial = {s: r.data.root_pose_w[0].cpu().numpy().copy() for s, r in self.robots.items()}
        self.home_tcp = {s: self.actual_tcp(s) for s in self.sides}
        self.tcp_targets = {s: p.copy() for s, p in self.home_tcp.items()}
        q, v = self.joint_state()
        self.safety = MotionSafety(config, self.limits, self.arm, self.hand, q, v)
        self.models = {s: PalmKinematics(contracts[s]['source_mjcf'], s) for s in self.sides}
        self.solver = ROKAEIK(self.models, {s: self.limits[i, self.arm[s]] for i, s in enumerate(self.sides)},
                              config['ik'], config['arm']['position_margin_rad'])
        self.segments, self.ik_attempts = [], []
        self.history = {k: [] for k in ('time_s', 'segment_id', 'q_actual', 'qd_actual', 'qdd_actual',
                                      'q_target', 'qd_target_fd', 'qdd_target_fd', 'tcp_actual', 'tcp_target', 'tcp_error')}
        self.events = (self.out/'control_events.jsonl').open('w')
        self.states = (self.out/'states_25hz.jsonl').open('w')
        self.max_root_drift = {s: 0. for s in self.sides}
        self.min_link_height = {s: float('inf') for s in self.sides}
        self.max_body_speed = {s: 0. for s in self.sides}
        self.latest_error = None
        self.result.update(segments=self.segments, ik_attempts=self.ik_attempts, limits=config,
                           suite_endpoint_acceptance='5mm position and 5deg orientation',
                           trajectory_sample_hz=1/self.dt, jsonl_sample_hz=25)

    def actual_tcp(self, side):
        return self.robots[side].data.body_link_pose_w[0, self.palm[side]].cpu().numpy().astype(float).copy()

    def joint_state(self):
        return tuple(np.stack([getattr(r.data, key)[0].cpu().numpy() for r in self.robots.values()]).astype(float)
                     for key in ('joint_pos', 'joint_vel'))

    def event(self, event_type, **kwargs):
        event = {'event_type': event_type, 'step': self.step, 'time_s': self.step*self.dt, **kwargs}
        self.events.write(json.dumps(event, allow_nan=False)+'\n')
        self.events.flush()
        print('STAGE2_EVENT '+json.dumps(event, allow_nan=False), flush=True)

    def validate_frames(self):
        reports = {}
        q, _ = self.joint_state()
        for i, s in enumerate(self.sides):
            base = self.robots[s].data.root_pose_w[0].cpu().numpy().copy()
            pose, jac = self.models[s].evaluate(q[i, self.arm[s]], base)
            measured_pose, measured_jac, diagnostic = self.solver.physical_linearization(self.robots[s], self.palm[s], self.arm[s], True)
            pe, re = pose_error(measured_pose, pose)
            error = float(np.max(np.abs(jac-measured_jac)))
            save(self.out/f'{s}_jacobian_diagnostic.json', diagnostic | {'source_jacobian_world': jac.tolist(),
                 'corrected_physx_jacobian_world': measured_jac.tolist(), 'max_abs_corrected_error': error,
                 'max_abs_raw_error': float(np.max(np.abs(jac-np.array(diagnostic['raw_physx_jacobian_world']))))})
            if pe > 2e-4 or re > 2e-3 or error > 2e-4:
                raise RuntimeError(f'FK/Jacobian/base/palm frame disagreement: {s}, {pe}, {re}, {error}')
            reports[s] = {'palm_body': f'{s}_palm_link', 'palm_index': self.palm[s],
                          'fixed_base': bool(self.robots[s].is_fixed_base),
                          'jacobian_row': self.palm[s]-int(bool(self.robots[s].is_fixed_base)),
                          'root_pose_xyz_wxyz': base.tolist(), 'actual_palm_pose_xyz_wxyz': measured_pose.tolist(),
                          'position_error_m': pe, 'orientation_error_rad': re, 'max_jacobian_abs_error': error,
                          'source_jacobian_world': jac.tolist(), 'physx_jacobian_world': measured_jac.tolist()}
        save(self.out/'frame_jacobian_validation.json', reports)
        return reports

    def negative_command_checks(self):
        """Controller rejection checks only; no invalid target reaches PhysX."""
        checks = []
        for kind in ('position', 'target_rate', 'acceleration'):
            q, v = self.joint_state()
            guard = MotionSafety(self.cfg, self.limits, self.arm, self.hand, q, v)
            candidate = q.copy()
            j = self.arm['left'][0]
            if kind == 'position':
                candidate[0, j] = self.limits[0, j, 1]+.1
            elif kind == 'target_rate':
                candidate[0, j] += .01
            else:
                candidate[0, j] += 2*self.cfg['arm']['acceleration_limit_rad_s2']*self.dt**2
            try:
                guard.validate_command(candidate)
            except RuntimeError as exc:
                checks.append({'test': kind, 'rejected': True, 'reason': str(exc), 'dispatched_to_sim': False})
            else:
                raise RuntimeError(f'Expected invalid {kind} command was not rejected')
        q, _ = self.joint_state()
        unreachable = self.home_tcp['left'].copy()
        unreachable[0] += 10.
        bad = self.solver.solve('left', q[0, self.arm['left']], unreachable, self.root_initial['left'])
        if bad.success:
            raise RuntimeError('Unreachable input was not rejected')
        checks.append({'test': 'unreachable_pose', 'rejected': True, 'reason': bad.failure_reason, 'dispatched_to_sim': False})
        wrong = self.home_tcp['left'].copy()
        wrong[3:] = 0
        try:
            self.solver.solve('left', q[0, self.arm['left']], wrong, self.root_initial['left'])
        except ValueError as exc:
            checks.append({'test': 'invalid_quaternion', 'rejected': True, 'reason': str(exc), 'dispatched_to_sim': False})
        else:
            raise RuntimeError('Malformed quaternion was not rejected')
        save(self.out/'rejected_input_checks.json', {'classification': 'pre-dispatch guard checks, not physical stress tests', 'checks': checks})
        self.result['negative_input_checks_passed'] = len(checks)

    def tick(self, command):
        from env.robot_manager.control_manager import MetaControl
        command_v, command_a = self.safety.validate_command(command)
        payload = {}
        for i, r in enumerate(self.manager.robot_list):
            payload[self.manager.process_name(r.arm_name)] = {'position': command[i, self.arm[r.side]].tolist(), 'velocity': [0.]*7}
            payload[self.manager.process_name(r.gripper_name)] = {'position': command[i, self.hand[r.side]].tolist(), 'velocity': [0.]*20}
        self.manager.control_robot([MetaControl(payload)])
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.dt)
        self.step += 1
        q, v = self.joint_state()
        previous_v = self.safety.last_v.copy()
        try:
            actual_a = self.safety.observe(q, v, command, command_v, command_a)
        except Exception:
            save(self.out/'failure_state.json', {'step': self.step, 'q_actual': q.tolist(), 'qd_actual': v.tolist(),
                 'qdd_actual': ((v-previous_v)/self.dt).tolist(), 'q_target': command.tolist(),
                 'qd_target_fd': command_v.tolist(), 'qdd_target_fd': command_a.tolist()})
            raise
        poses = np.stack([self.actual_tcp(s) for s in self.sides])
        targets = np.stack([self.tcp_targets[s] for s in self.sides])
        errors = np.array([pose_error(p, t) for p, t in zip(poses, targets)])
        for s, robot in self.robots.items():
            root = robot.data.root_pose_w[0].cpu().numpy()
            body = robot.data.body_link_pose_w[0].cpu().numpy()
            body_v = robot.data.body_vel_w[0].cpu().numpy()
            if not np.isfinite(body).all() or not np.isfinite(body_v).all():
                raise RuntimeError(f'{s}: nonfinite rigid-body state')
            drift = float(np.linalg.norm(root[:3]-self.root_initial[s][:3]))
            self.max_root_drift[s] = max(self.max_root_drift[s], drift)
            self.min_link_height[s] = min(self.min_link_height[s], float(np.min(body[:, 2])))
            self.max_body_speed[s] = max(self.max_body_speed[s], float(np.max(np.linalg.norm(body_v[:, :3], axis=1))))
            if drift > self.cfg['acceptance']['root_translation_drift_m']:
                raise RuntimeError(f'{s}: fixed-base drift')
            if self.min_link_height[s] < self.cfg['acceptance']['minimum_robot_link_height_m']:
                raise RuntimeError(f'{s}: robot left the predeclared empty safe region')
        if self.result['contacts']['robot_contact_headers']:
            raise RuntimeError('Unexpected robot contact in the empty-space test')
        row = dict(time_s=self.step*self.dt, segment_id=self.segment_id, q_actual=q, qd_actual=v, qdd_actual=actual_a,
                   q_target=command.copy(), qd_target_fd=command_v, qdd_target_fd=command_a,
                   tcp_actual=poses, tcp_target=targets, tcp_error=errors)
        for key, value in row.items():
            self.history[key].append(value)
        if self.step % 10 == 0:
            self.states.write(json.dumps({k: x.tolist() if isinstance(x, np.ndarray) else x for k, x in row.items()}, allow_nan=False)+'\n')
        if self.step % 2500 == 0:
            print(f'STAGE2_PROGRESS steps={self.step} sim_s={self.step*self.dt:.3f} segment={self.segment_id}', flush=True)
        self.command = command.copy()
        self.latest_error = errors

    def screenshot(self, label, side=None):
        from PIL import Image
        camera = self.scene['inspection_camera']
        if side is None:
            eye, target = [1.1, -1.6, 1.8], [-.43, 0., 1.1]
        else:
            p = self.actual_tcp(side)[:3]
            eye, target = p+np.array([.48, -.44 if side == 'right' else .44, .36]), p
        camera.set_world_poses_from_view(torch.tensor([np.asarray(eye)], dtype=torch.float32),
                                         torch.tensor([np.asarray(target)], dtype=torch.float32))
        for _ in range(8):
            self.sim.render()
            camera.update(self.dt, force_recompute=True)
        image = camera.data.output['rgb'][0].cpu().numpy()[..., :3]
        if np.std(image) < 3:
            raise RuntimeError('Invalid/blank screenshot')
        path = self.out/'keyframes'/f'{self.segment_id:03d}_{label}.png'
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(image.astype(np.uint8)).save(path)
        return str(path.relative_to(self.out))

    def joint_segment(self, side, name, goal, target_tcp=None, kind='joint', ik=None, closeup=False):
        i = self.sides.index(side)
        self.segment_id += 1
        if target_tcp is not None:
            self.tcp_targets[side] = np.asarray(target_tcp).copy()
        start_idx = len(self.history['time_s'])
        trajectory = QuinticTrajectory(self.command, goal, self.safety.profile_v, self.safety.profile_a,
                                        self.dt, self.cfg['minimum_segment_seconds'])
        segment = {'id': self.segment_id, 'name': name, 'side': side, 'kind': kind,
                   'start_step': self.step, 'start_time_s': self.step*self.dt, 'profile_seconds': trajectory.duration,
                   'target_palm_pose_w': self.tcp_targets[side].tolist(), 'goal_physics_order_rad': np.asarray(goal)[i].tolist(),
                   'arm_target_rad': np.asarray(goal)[i, self.arm[side]].tolist(),
                   'hand_target_rad': np.asarray(goal)[i, self.hand[side]].tolist(), 'ik': ik,
                   'status': 'running'}
        self.segments.append(segment)
        self.event('segment_start', **segment)
        for index in range(1, trajectory.steps+1):
            command, _, _ = trajectory.sample(index)
            self.tick(command)
        for _ in range(round(self.cfg['settle_seconds']/self.dt)):
            self.tick(np.asarray(goal))
        q, _ = self.joint_state()
        actual = self.actual_tcp(side)
        pe, re = pose_error(actual, self.tcp_targets[side])
        errors = np.array(self.history['tcp_error'][start_idx:])[:, i]
        tail = errors[-round(.25/self.dt):]
        joint_error = float(np.max(np.abs(q[i]-np.asarray(goal)[i])))
        segment.update(end_step=self.step, end_time_s=self.step*self.dt,
                       actual_palm_pose_w=actual.tolist(), final_position_error_m=pe, final_orientation_error_rad=re,
                       steady_max_position_error_m=float(np.max(tail[:, 0])), steady_max_orientation_error_rad=float(np.max(tail[:, 1])),
                       max_transient_position_error_m=float(np.max(errors[:, 0])), max_transient_orientation_error_rad=float(np.max(errors[:, 1])),
                       final_joint_error_rad=joint_error, final_arm_actual_rad=q[i, self.arm[side]].tolist(),
                       final_hand_actual_rad=q[i, self.hand[side]].tolist())
        acceptable = bool(np.max(tail[:, 0]) <= self.cfg['acceptance']['tcp_position_error_m'] and
                          np.max(tail[:, 1]) <= self.cfg['acceptance']['tcp_orientation_error_rad'] and
                          joint_error <= self.cfg['acceptance']['hand_joint_error_rad'])
        segment['status'] = 'passed' if acceptable else 'failed_endpoint_tracking'
        segment['screenshot'] = self.screenshot(name, side if closeup else None)
        self.event('segment_end', **segment)
        save(self.out/'segments.json', self.segments)
        if not acceptable:
            raise RuntimeError(f'{side}/{name}: actual steady-state tracking failed: {pe}m, {re}rad, {joint_error}rad joints')

    def pose_segment(self, side, name, target):
        i = self.sides.index(side)
        q, _ = self.joint_state()
        robot = self.robots[side]
        base = robot.data.root_pose_w[0].cpu().numpy().copy()
        linearization = self.solver.physical_linearization(robot, self.palm[side], self.arm[side])
        start = time.perf_counter()
        result = self.solver.solve(side, q[i, self.arm[side]], target, base, linearization)
        attempt = result.to_dict() | {'name': name, 'solve_wall_seconds': time.perf_counter()-start}
        self.ik_attempts.append(attempt)
        self.event('ik_preflight', **attempt)
        save(self.out/'ik_attempts.json', self.ik_attempts)
        if not result.success:
            raise RuntimeError(f'{side}/{name}: IK preflight failed: {result.failure_reason}')
        goal = self.command.copy()
        goal[i, self.arm[side]] = result.joint_target_rad
        self.joint_segment(side, name, goal, target_tcp=target, kind='pose_ik', ik=attempt)

    def home_segment(self, side, name):
        i = self.sides.index(side)
        goal = self.command.copy()
        goal[i] = self.home[i]
        self.joint_segment(side, name, goal, target_tcp=self.home_tcp[side], kind='return_home')
        q, _ = self.joint_state()
        if np.max(np.abs(q[i]-self.home[i])) > self.cfg['acceptance']['home_joint_error_rad']:
            raise RuntimeError(f'{side}: did not return to home joints')

    def hand_segment(self, side, action, ratio, label=None):
        i = self.sides.index(side)
        goal = self.command.copy()
        goal[i, self.hand[side]] = hand_preset(self.home[i, self.hand[side]], self.limits[i, self.hand[side]],
                                              ratio, self.cfg['hand']['position_margin_rad'])
        self.joint_segment(side, label or f'{side}_{action}', goal, kind=f'hand_{action}', closeup=True)

    def run(self, suite):
        self.result['frame_validation'] = self.validate_frames()
        self.negative_command_checks()
        for _ in range(250):
            self.tick(self.command)
        self.screenshot('initial_home')
        cycles = self.cfg['repeat_cycles'] if suite == 'full' else 1
        for side in ('right', 'left'):
            outward = -1 if side == 'right' else 1
            for repeat in range(cycles):
                # The reference is actual FK at this cycle's home, not an
                # arbitrary external coordinate or a commanded pose estimate.
                reference = self.actual_tcp(side)
                cases = [('translate_x_plus_2cm', (.02, 0, 0), (0, 0, 0)),
                         ('rotate_world_z_5deg', (0, 0, 0), (0, 0, np.deg2rad(5)))]
                if suite == 'full':
                    cases = [('translate_x_plus_2cm', (.02, 0, 0), (0, 0, 0)),
                             ('translate_x_minus_2cm', (-.02, 0, 0), (0, 0, 0)),
                             ('translate_y_out_2cm', (0, outward*.02, 0), (0, 0, 0)),
                             ('translate_z_plus_2cm', (0, 0, .02), (0, 0, 0)),
                             ('translate_x_plus_5cm', (.05, 0, 0), (0, 0, 0)),
                             ('translate_z_plus_5cm', (0, 0, .05), (0, 0, 0)),
                             ('rotate_world_z_5deg', (0, 0, 0), (0, 0, np.deg2rad(5)))]
                for label, translation, rotation in cases:
                    name = f'{side}_cycle{repeat+1}_{label}'
                    self.pose_segment(side, name, shifted_pose(reference, translation, rotation))
                    self.home_segment(side, name+'_home')
            # Programmed reach/open/pre-grasp/close/hold/release/home sequence.
            reference = self.actual_tcp(side)
            self.pose_segment(side, f'{side}_coordinated_reach', shifted_pose(reference, (.02, outward*.01, .01)))
            self.hand_segment(side, 'Open', 0.)
            self.hand_segment(side, 'Pre_grasp', self.cfg['hand_presets']['pre_grasp_ratio'])
            self.hand_segment(side, 'Close', self.cfg['hand_presets']['close_ratio'])
            self.hand_segment(side, 'Hold', self.cfg['hand_presets']['close_ratio'])
            self.hand_segment(side, 'Release', 0.)
            self.home_segment(side, f'{side}_coordinated_home')
        self.screenshot('both_home_final')
        q, _ = self.joint_state()
        self.result['final_home_joint_errors_rad'] = {s: float(np.max(np.abs(q[i]-self.home[i]))) for i, s in enumerate(self.sides)}
        self.result['final_home_tcp_errors'] = {s: dict(zip(('position_m', 'orientation_rad'), pose_error(self.actual_tcp(s), self.home_tcp[s]))) for s in self.sides}
        if max(self.result['final_home_joint_errors_rad'].values()) > self.cfg['acceptance']['home_joint_error_rad']:
            raise RuntimeError('Final home check failed')
        self.result.update(ik_successes=sum(x['success'] for x in self.ik_attempts), ik_total=len(self.ik_attempts),
                           passed_segments=sum(x['status'] == 'passed' for x in self.segments), total_segments=len(self.segments))

    def finalize(self):
        self.result.update(physics_steps=self.step, simulated_seconds=self.step*self.dt,
                           safety_statistics=self.safety.stats, safety_violations=self.safety.violations,
                           max_root_drift_m=self.max_root_drift, minimum_link_height_m={s: v if np.isfinite(v) else None for s, v in self.min_link_height.items()},
                           maximum_body_speed_m_s=self.max_body_speed)
        arrays = {k: np.asarray(v, dtype=np.int32 if k == 'segment_id' else np.float32) for k, v in self.history.items()}
        np.savez_compressed(self.out/'trajectory_250hz.npz', **arrays)
        save(self.out/'segments.json', self.segments)
        save(self.out/'ik_attempts.json', self.ik_attempts)
        save(self.out/'safety_statistics.json', {'statistics': self.safety.stats, 'violations': self.safety.violations})
        self.events.close()
        self.states.close()
