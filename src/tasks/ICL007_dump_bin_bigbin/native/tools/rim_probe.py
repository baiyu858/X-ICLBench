"""Validate a physical ICL007 source-bowl lift using the ICL062 rim grasp."""
import json
from collections import deque
from contextlib import ExitStack

import numpy as np
from scipy.spatial.transform import Rotation

from motion_probe import build_episode
from shared_runtime.motion_quality import check_path, timed_path
from shared_runtime.native_curobo import NativeCuroboBackend
from shared_runtime.native_x5 import numpy_value
from task_packages.ICL062_stack_bowls.tools.expert.policy import (
    HOLD, OPEN, TCP, bowl_grasp, bowl_side_grasp,
)


def probe(env, cfg, repo, output, recorder, *, vertical=False, rim_depth_mm=0,
          holding_gains=False, hold_m=HOLD, grasp_tab=False, pour=False,
          tab_pitch=90., pour_yaw=0., pour_direction=None, stiffness=23000.,
          dataset=False, axial_entry=False, joint_recovery=False, check_clearance=False,
          near_side=False, target_arm=False, screen_ik=False, wide_approach=False,
          smooth_transport=False, clear_after_pour=False, route_skip=0, rim_aim=False,
          transport_settle=False, retreat_before_upright=False, final_tilt=95, aim_inset_mm=None,
          hard_scene=None):
    from env.robot_manager.control_manager import MetaControl

    from task_packages.ICL062_stack_bowls.tools.expert.contacts import configure_pads
    from task_packages.ICL062_stack_bowls.tools.expert.timing import payload_timed_path

    episode = build_episode(env, cfg, repo, output)
    guard = None
    if hard_scene is not None:
        from shared_runtime.task_hard import RuntimeGuard, scene_placement

        _, _, objects = scene_placement(env)
        guard = RuntimeGuard(episode, objects, hard_scene, env._official_scene_profile.camera)
        guard.check(check_view=True)
        episode.result['hard_runtime_validation'] = guard.report
    configure_pads(episode)
    if holding_gains:
        for arm in episode.arms:
            arm.robot.key.write_joint_stiffness_to_sim(stiffness, joint_ids=arm.grip)
            arm.robot.key.write_joint_damping_to_sim(316. * (stiffness / 23000.)**.5,
                                                     joint_ids=arm.grip)
    episode.result['finger_pad_material']['icl062_holding_gains'] = holding_gains
    if holding_gains:
        episode.result['finger_pad_material']['grip_stiffness_n_m'] = stiffness
    (output / 'finger_pad_material.json').write_text(
        json.dumps(episode.result['finger_pad_material'], indent=2)
    )
    planner = NativeCuroboBackend(episode)
    episode.curobo_backend = planner
    episode.homes = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in episode.arms]
    layout_manager = env.scene_manager.layout_manager
    dt = episode.physics_dt
    steps = 0
    phases = []
    attempts = []
    measurements = {}
    recording = None
    target_initial, _ = layout_manager.get_instance_pose(0, label='cup', relative=False)
    target_initial = numpy_value(target_initial).reshape(3).copy()
    target_displacement = 0.

    def save():
        (output / 'rim_progress.json').write_text(json.dumps({
            'search': attempts, 'motion': phases, 'measurements': measurements,
            'max_target_displacement_m': target_displacement,
        }, indent=2) + '\n')

    def pose(label):
        position, quaternion = layout_manager.get_instance_pose(0, label=label, relative=False)
        return numpy_value(position).reshape(3), Rotation.from_quat(
            np.roll(numpy_value(quaternion).reshape(4), -1)
        ).as_matrix()

    def step():
        nonlocal steps, target_displacement
        env.step([MetaControl(episode.pending_controls)])
        env.sim_step(render=False)
        steps += 1
        if guard is not None and steps % 8 == 0:
            guard.check()
        if pour:
            target, _ = pose('cup')
            target_displacement = max(target_displacement, float(np.linalg.norm(target - target_initial)))
            if target_displacement > .012:
                save()
                raise RuntimeError(f'{active_arm.phase}: target moved {target_displacement:.3f} m')
        if recording is not None:
            recording.step_count = steps
            recording.capture_after_step()
        elif steps * dt * 30 + 1e-6 >= recorder.frame_count:
            recorder.capture(force=True)

    def measure(stage, arm):
        center, attitude = pose('bottle')
        tool, _ = arm.pose()
        measurements[stage] = {
            'bowl_center_m': center.tolist(), 'up_dot': float(attitude[2, 2]),
            'tool_position_m': tool.tolist(),
            'gripper_m': arm.robot.get_joint_positions()[arm.grip].tolist(),
        }
        save()

    def follow(arm, path, phase, grip, seconds, ee_speed):
        arm.phase = phase
        start = steps
        peak_speed = 0.0
        if smooth_transport and phase == 'transport':
            commands = payload_timed_path(path, arm.kine, dt, round(seconds / dt),
                                          joint_speed=1.5, ee_speed=ee_speed,
                                          max_acceleration=12.)
        else:
            commands = timed_path(path, arm.kine, dt, round(seconds / dt),
                                  joint_speed=1.5, ee_speed=ee_speed)
        for q in commands:
            arm.command(q, grip)
            step()
            peak_speed = max(peak_speed, float(np.abs(arm.robot.get_joint_velocities()[arm.arm]).max()))
        settle_start = steps
        window = deque(maxlen=round(.04 / dt) + 1)
        stable = False
        excursion = None
        settle_limit = .8 if phase == 'trial_lift' and grasp_tab else .4
        if transport_settle and phase == 'transport':
            settle_limit = .8
        for _ in range(round(settle_limit / dt)):
            step()
            measured = arm.robot.get_joint_positions()[arm.arm].copy()
            window.append(measured)
            error = float(np.abs(np.asarray(window) - path[-1]).max())
            speed = float(np.abs(arm.robot.get_joint_velocities()[arm.arm]).max())
            if len(window) == window.maxlen:
                excursion = float(np.ptp(window, axis=0).max())
                stable = error < .006 and excursion < .04 * dt * (len(window) - 1)
                if stable:
                    break
        phases.append({'phase': phase, 'duration_s': (steps - start) * dt,
                       'settle_s': (steps - settle_start) * dt, 'error_rad': error,
                       'settle_joint_excursion_rad': excursion,
                       'terminal_physx_joint_speed_rad_s': speed,
                       'peak_joint_speed_rad_s': peak_speed})
        save()
        if not stable:
            measure(phase + '_settle_failed', arm)
            raise RuntimeError(f'{phase}: motor did not settle, error {error:.4f} rad, '
                               f'40 ms excursion {excursion:.4f} rad')

    def plan(arm, q, point, rotation, phase, contact=None):
        position = point - rotation @ TCP
        bounds = np.asarray(arm.kine.bounds)
        try:
            path = planner.plan_pose(arm.index, q, position, rotation, phase, contact)
            corridor = 'approach_above_t' if wide_approach and phase == 'approach_above_rim' else phase
            return check_path(path, arm.kine, bounds, corridor)
        except RuntimeError as error:
            recoverable = (phase in ('transport', 'return_loaded')
                           or (near_side and phase.startswith('tilt_')))
            if (not joint_recovery or not recoverable
                    or any(term in str(error).lower() for term in
                           ('cuda error', 'device-side', 'out of memory', 'illegal memory'))):
                raise
        goal = arm.kine.solve(position, rotation, q)
        planner.refresh(arm.index, contact, phase)
        result = planner.planner.plan_joint(q, goal)
        if result.get('status') != 'Success':
            raise RuntimeError(f'{phase}: cuRobo rejected the IK joint target')
        path = np.asarray(result['position'], dtype=float)
        if (path.ndim != 2 or path.shape[1] != 6 or not len(path)
                or not np.isfinite(path).all() or np.max(np.abs(path[0] - q)) > .03
                or np.max(np.abs(path[-1] - goal)) > .006):
            raise RuntimeError(f'{phase}: invalid cuRobo joint-recovery path')
        path = check_path(path, arm.kine, bounds, phase)
        with (output / 'curobo_joint_recovery.jsonl').open('a') as log:
            log.write(json.dumps({'phase': phase, 'arm': arm.index, 'path_rad': path.tolist()}) + '\n')
        return path

    center, bowl_rotation = pose('bottle')
    bowl_yaw = np.arctan2(bowl_rotation[1, 0], bowl_rotation[0, 0])
    tab_rotation = Rotation.from_euler("z", bowl_yaw).as_matrix()
    reference = target_initial if target_arm else center
    options = sorted(episode.arms,
                     key=lambda arm: np.linalg.norm(arm.kine.base[:2, 3] - reference[:2]))
    if target_arm:
        options = options[:1]
    selected = None
    for arm in options:
        current = arm.robot.get_joint_positions()[arm.arm]
        angles = (0, 180) if grasp_tab else (-90, -45, -135, 0, 180, 45, 135, 90)
        for angle in angles:
            if grasp_tab:
                rim = center + tab_rotation @ [0., -.102, .022]
                _, rotation = bowl_grasp(center, angle)
                rotation = tab_rotation @ Rotation.from_euler(
                    "x", 90. - tab_pitch, degrees=True).as_matrix() @ rotation
                pregrasp = rim - .065 * rotation[:, 0] if axial_entry else rim + [0, 0, .065]
            elif vertical:
                rim, rotation = bowl_grasp(center, angle)
                offset = rim_depth_mm / 1000
                # Follow the inward slope of the bowl wall below its lip.
                pregrasp = rim + [0, 0, .085]
                rim -= offset * (np.array([0, 0, 1]) + .40 * rotation[:, 1])
            else:
                rim, rotation, pregrasp = bowl_side_grasp(center, angle, arm.index)
            lift = rim + [0, 0, .06]
            record = {'arm': arm.index, 'rim_angle_deg': angle, 'vertical': vertical,
                      'rim_depth_mm': rim_depth_mm}
            attempts.append(record)
            try:
                q = current
                for point in (pregrasp, rim, lift):
                    q = arm.kine.solve(point - rotation @ TCP, rotation, q)
                approach = plan(arm, current, pregrasp, rotation, 'approach_above_rim')
                plan(arm, approach[-1], rim, rotation, 'enter_bowl', 'bottle')
            except RuntimeError as error:
                record['error'] = str(error)
                if any(message in str(error).lower() for message in
                       ('cuda error', 'device-side', 'out of memory', 'illegal memory')):
                    raise
            else:
                selected = arm, rim, rotation, lift, approach
                break
            finally:
                save()
        if selected is not None:
            break
    if selected is None:
        raise RuntimeError('No reachable cuRobo rim grasp')

    arm, rim, rotation, lift, approach = selected
    active_arm = arm
    with ExitStack() as stack:
        if dataset:
            from episode_recording import EpisodeRecording

            recording = EpisodeRecording(episode, pose)
            stack.enter_context(recording.session())
        measure('initial', arm)
        follow(arm, approach, 'approach_above_rim', OPEN, .50, .30)
        measure('approach', arm)
        enter = plan(arm, arm.robot.get_joint_positions()[arm.arm], rim, rotation,
                     'enter_bowl', 'bottle')
        follow(arm, enter, 'enter_bowl', OPEN, .55, .15)
        measure('open_at_rim', arm)
        before, _ = pose('bottle')
        arm.phase = 'close_gripper'
        arm.command(enter[-1], hold_m)
        for _ in range(round(.25 / dt)):
            step()
        measure('closed_at_rim', arm)
        arm.target = 'bottle'
        path = plan(arm, arm.robot.get_joint_positions()[arm.arm], lift, rotation,
                    'trial_lift', 'bottle')
        follow(arm, path, 'trial_lift', hold_m, .55, .22)
        measure('lift', arm)
        after, attitude = pose('bottle')
        report = {'lift_m': float(after[2] - before[2]), 'upright_dot': float(attitude[2, 2]),
                  'hold_m': hold_m, 'gripper_m': arm.robot.get_joint_positions()[arm.grip].tolist()}
        report['passed'] = report['lift_m'] >= .04 and report['upright_dot'] >= .94
        (output / 'rim_lift.json').write_text(json.dumps(report, indent=2) + '\n')
        if not report['passed']:
            raise RuntimeError(f'Physical rim lift did not hold: {report}')
        if pour:
            from pour_probe import transfer

            transfer(episode, arm, before, after, attitude, hold_m, pose, plan, follow, step,
                     yaw=pour_yaw, direction_deg=pour_direction,
                     check_clearance=check_clearance, near_side=near_side, screen_ik=screen_ik,
                     clear_after_pour=clear_after_pour, route_skip=route_skip, rim_aim=rim_aim,
                     retreat_before_upright=retreat_before_upright, final_tilt=final_tilt,
                     aim_inset_mm=aim_inset_mm)
    if recording is not None:
        return {**episode.result, 'rgb_frames': recording.frame_count, 'motion': phases}
    return phases
