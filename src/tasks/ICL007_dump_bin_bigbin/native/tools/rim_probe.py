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
          hard_scene=None, rim_pitch=None, rim_radial_mm=0., rim_angle_offset=0., rim_roll=0.,
          rim_height_mm=0,
          preferred_pour=None, retrace_transport=False, execution_profile=None, preferred_arm=None,
          fast_tilt_dynamics=False, stabilize_lift=False, stabilize_source_return=False,
          stabilize_source_transport=False, joint_retimed_tilt=False, draft_trajectory_only=False,
          direct_home_after_release=False, reverse_pour_exit=False, draft_commands_only=False,
          reuse_tilt_plan=False, lift_height_mm=60, bowl_contact_numerics=False,
          pour_lateral_mm=0, level_lift=False, recover_placement=False, fast_tilt_exit=False,
          finish_draining=False, track_grasp=False, smooth_close=False, extend_motion_draft=False,
          check_tilt_clearance=False, upright_transport=False, lift_level_fraction=None):
    from env.robot_manager.control_manager import MetaControl

    from task_packages.ICL062_stack_bowls.tools.expert.contacts import configure_bowls, configure_pads
    from task_packages.ICL062_stack_bowls.tools.expert.timing import payload_timed_path

    episode = build_episode(env, cfg, repo, output)
    episode.args.execution_profile = execution_profile
    episode.step_count = 0
    episode.recorder = None
    if execution_profile == 'fast30':
        from shared_runtime.fast30 import MotionBudgetExceeded, check_next_step
    else:
        check_next_step = None
    if extend_motion_draft:
        from retimed_replay import MOTION_DRAFT_LIMIT_SECONDS
    guard = None
    if hard_scene is not None:
        from shared_runtime.task_hard import scene_placement
        from hard_profile import ClutterRuntimeGuard

        _, _, objects = scene_placement(env)
        guard = ClutterRuntimeGuard(episode, objects, hard_scene, env._official_scene_profile.camera, output)
        guard.check(check_view=True)
        episode.result['hard_runtime_validation'] = guard.report
    configure_pads(episode)
    if bowl_contact_numerics:
        configure_bowls(episode)
    elif rim_pitch is not None and not grasp_tab:
        from pxr import PhysxSchema
        for obj in episode.native_objects.values():
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(episode.stage.GetPrimAtPath(obj.prim_path))
            body.CreateSolverPositionIterationCountAttr(32)
            body.CreateSolverVelocityIterationCountAttr(8)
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
        if check_next_step is not None:
            episode.step_count = steps
            episode.recorder = recording
            if extend_motion_draft:
                if (steps + 1) * dt > MOTION_DRAFT_LIMIT_SECONDS + 1e-9:
                    raise MotionBudgetExceeded('extended motion draft exceeded 36 physics seconds')
            else:
                check_next_step(episode)
        env.step([MetaControl(episode.pending_controls)])
        env.sim_step(render=False)
        steps += 1
        episode.step_count = steps
        if guard is not None and steps % 8 == 0:
            guard.check()
        if pour:
            position, _ = layout_manager.get_instance_pose(0, label='cup', relative=False)
            target = numpy_value(position).reshape(3)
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
        smooth_payload = phase == 'transport' or (
            not grasp_tab and (phase.startswith('tilt_') or phase in (
                'clear_after_pour', 'retreat_after_pour', 'upright', 'return_loaded')))
        if execution_profile == 'fast30' and stabilize_lift and phase in ('trial_lift', 'lift_level'):
            commands = payload_timed_path(path, arm.kine, dt, round(.65 / dt),
                                          joint_speed=1.5, ee_speed=.22, max_acceleration=10.)
        elif execution_profile == 'fast30' and phase.startswith('tilt_'):
            empty_exit = fast_tilt_exit and phase.startswith('tilt_exit_')
            loaded_tilt = upright_transport and track_grasp and phase in (
                'tilt_10', 'tilt_20', 'tilt_30', 'tilt_40')
            if joint_retimed_tilt or empty_exit or loaded_tilt:
                from shared_runtime.fast30 import retime_path

                velocity, acceleration = (1.8, 24.) if empty_exit else (1.2, 8.5)
                if loaded_tilt:
                    velocity, acceleration = .75, 4.5
                commands = retime_path(path, seconds, dt, carrying=True,
                                       velocity_limit=velocity, acceleration_limit=acceleration)
            else:
                commands = payload_timed_path(path, arm.kine, dt, round(seconds / dt),
                                              joint_speed=1.5,
                                              ee_speed=ee_speed * (1.15 if fast_tilt_dynamics else 1.),
                                              max_acceleration=8.5 if fast_tilt_dynamics else 6.)
        elif execution_profile == 'fast30':
            from shared_runtime.fast30 import retime_path
            contact = phase in ('approach_above_rim', 'enter_bowl', 'trial_lift',
                                'place', 'withdraw')
            carrying = not contact and phase not in ('return_home', 'return_empty')
            velocity_limit = 2.3 if contact else 3.4 if carrying else 4.4
            acceleration_limit = 55. if contact else 85. if carrying else 120.
            pace = .68 if contact else .56 if carrying else .49
            if transport_settle and phase in ('trial_lift', 'transport'):
                velocity_limit = min(velocity_limit, 2.2)
                acceleration_limit = 32.
            if stabilize_source_transport and phase == 'transport':
                velocity_limit, acceleration_limit = 1.75, 17.
                if transport_settle and stabilize_lift:
                    velocity_limit, acceleration_limit = 1.25, 8.
            if stabilize_source_return and phase in (
                    'clear_after_pour', 'retreat_after_pour', 'upright', 'return_loaded',
                    'return_align'):
                velocity_limit, acceleration_limit = 1.65, 14.
            commands = retime_path(path, max(.08, seconds * pace), dt,
                                   carrying=carrying, contact=contact,
                                   velocity_limit=velocity_limit,
                                   acceleration_limit=acceleration_limit)
        elif smooth_transport and smooth_payload:
            commands = payload_timed_path(path, arm.kine, dt, round(seconds / dt),
                                          joint_speed=1.5, ee_speed=ee_speed,
                                          max_acceleration=12. if phase == 'transport' else 6.)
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
        if execution_profile == 'fast30' and phase.startswith('tilt_'):
            settle_limit = 1.5
        if transport_settle and phase == 'transport':
            settle_limit = .8
        # Replan each following tilt from measured joints. A stable first
        # tilt can continue with less than 0.5 degrees of residual motor error.
        settle_tolerance = .0085 if upright_transport and phase in ('tilt_10', 'tilt_20') else .006
        if joint_retimed_tilt and fast_tilt_exit and phase == f'tilt_{final_tilt}':
            # The physical bowl pose, retained liquid and new return plan
            # are checked after the final pour even with this sub-degree error.
            settle_tolerance = .0085
        for _ in range(round(settle_limit / dt)):
            step()
            measured = arm.robot.get_joint_positions()[arm.arm].copy()
            window.append(measured)
            error = float(np.abs(np.asarray(window) - path[-1]).max())
            speed = float(np.abs(arm.robot.get_joint_velocities()[arm.arm]).max())
            if len(window) == window.maxlen:
                excursion = float(np.ptp(window, axis=0).max())
                stable = error < settle_tolerance and excursion < .04 * dt * (len(window) - 1)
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

    def plan(arm, q, point, rotation, phase, contact=None, *, joint_goal=None):
        bounds = np.asarray(arm.kine.bounds)
        goals = []
        recovery_error = None
        if joint_goal is not None:
            goals.append(joint_goal)
        else:
            position = point - rotation @ TCP
            try:
                path = planner.plan_pose(arm.index, q, position, rotation, phase, contact)
                corridor = 'approach_above_t' if wide_approach and phase == 'approach_above_rim' else phase
                return check_path(path, arm.kine, bounds, corridor)
            except RuntimeError as error:
                recoverable = (phase in ('transport', 'return_loaded')
                               or (not grasp_tab and phase in ('trial_lift', 'lift_level', 'clear_after_pour', 'upright',
                                  'return_join', 'return_align', 'retreat_after_pour', 'place', 'withdraw'))
                               or (near_side and phase.startswith('tilt_')))
                if (not joint_recovery or not recoverable
                        or any(term in str(error).lower() for term in
                               ('cuda error', 'device-side', 'out of memory', 'illegal memory'))):
                    raise
            try:
                goals.append(arm.kine.solve(position, rotation, q))
            except RuntimeError as error:
                if grasp_tab or execution_profile != 'fast30':
                    raise
                recovery_error = error
            if not grasp_tab and execution_profile == 'fast30':
                from pour_reach import branches

                for candidate in branches(arm.kine, position, rotation, q):
                    if (np.max(np.abs(candidate - q)) > 3.
                            or any(np.max(np.abs(candidate - goal)) < .005 for goal in goals)):
                        continue
                    reached = arm.kine.fk(candidate)
                    if (np.linalg.norm(reached[:3, 3] - position) < .0005
                            and np.linalg.norm(reached[:3, :3] - rotation) < .001):
                        goals.append(candidate)
                    if len(goals) == 3:
                        break
        if not goals:
            raise recovery_error
        planner.refresh(arm.index, contact, phase)
        for goal in goals:
            result = planner.planner.plan_joint(q, goal)
            if result.get('status') != 'Success':
                recovery_error = RuntimeError(f'{phase}: cuRobo rejected the IK joint target')
                continue
            path = np.asarray(result['position'], dtype=float)
            if (path.ndim != 2 or path.shape[1] != 6 or not len(path)
                    or not np.isfinite(path).all() or np.max(np.abs(path[0] - q)) > .03
                    or np.max(np.abs(path[-1] - goal)) > .006):
                recovery_error = RuntimeError(f'{phase}: invalid cuRobo joint-recovery path')
                continue
            try:
                path = check_path(path, arm.kine, bounds, phase)
            except RuntimeError as error:
                recovery_error = error
            else:
                break
        else:
            raise recovery_error
        with (output / 'curobo_joint_recovery.jsonl').open('a') as log:
            log.write(json.dumps({'phase': phase, 'arm': arm.index, 'path_rad': path.tolist()}) + '\n')
        return path

    center, bowl_rotation = pose('bottle')
    bowl_yaw = np.arctan2(bowl_rotation[1, 0], bowl_rotation[0, 0])
    tab_rotation = Rotation.from_euler("z", bowl_yaw).as_matrix()
    reference = target_initial if target_arm else center
    options = sorted(episode.arms,
                     key=lambda arm: np.linalg.norm(arm.kine.base[:2, 3] - reference[:2]))
    if target_arm and grasp_tab:
        options = options[:1]
    if preferred_arm is not None and not grasp_tab:
        # Offline IK candidates include a physical arm index. A closest-bowl
        # heuristic can pick the other arm when both bowls are on one side.
        options.sort(key=lambda choice: choice.index != preferred_arm)
    selected = None
    retry_aim_insets = False
    for arm in options:
        current = arm.robot.get_joint_positions()[arm.arm]
        angles = (0, 180) if grasp_tab else (-90, -45, -135, 0, 180, 45, 135, 90)
        if not grasp_tab and rim_pitch is not None:
            angles += (-67.5, -112.5, -22.5, -157.5, 22.5, 157.5, 67.5, 112.5)
        for angle in angles:
            if not grasp_tab:
                angle += rim_angle_offset
            if grasp_tab:
                rim = center + tab_rotation @ [0., -.102, .022]
                _, rotation = bowl_grasp(center, angle)
                rotation = tab_rotation @ Rotation.from_euler(
                    "x", 90. - tab_pitch, degrees=True).as_matrix() @ rotation
                pregrasp = rim - .065 * rotation[:, 0] if axial_entry else rim + [0, 0, .065]
            elif rim_pitch is not None:
                rim, rotation = bowl_grasp(center, angle)
                axis = rotation[:, 1]
                twist = Rotation.from_rotvec(np.deg2rad(rim_pitch) * axis)
                rotation = twist.as_matrix() @ rotation
                depth = rim_depth_mm / 1000
                rim += (rim_radial_mm / 1000 - .40 * depth) * axis - [0., 0., depth - rim_height_mm / 1000]
                roll = Rotation.from_rotvec(np.deg2rad(rim_roll) * rotation[:, 2])
                rotation = roll.as_matrix() @ rotation
                pregrasp = rim - .085 * rotation[:, 0]
            elif vertical:
                rim, rotation = bowl_grasp(center, angle)
                offset = rim_depth_mm / 1000
                # Follow the inward slope of the bowl wall below its lip.
                pregrasp = rim + [0, 0, .085]
                rim -= offset * (np.array([0, 0, 1]) + .40 * rotation[:, 1])
            else:
                rim, rotation, pregrasp = bowl_side_grasp(center, angle, arm.index)
            lift = rim + [0, 0, lift_height_mm / 1000]
            record = {'arm': arm.index, 'rim_angle_deg': angle, 'vertical': vertical,
                      'rim_depth_mm': rim_depth_mm, 'rim_height_mm': rim_height_mm}
            attempts.append(record)
            try:
                q = current
                for point in (pregrasp, rim, lift):
                    if not grasp_tab and rim_pitch is not None:
                        from pour_reach import branches
                        if not branches(arm.kine, point - rotation @ TCP, rotation, q):
                            raise RuntimeError('X5 approach outside reach')
                    q = arm.kine.solve(point - rotation @ TCP, rotation, q)
                if not grasp_tab and screen_ik and near_side and rim_pitch is not None:
                    from pour_reach import possible
                    primary_inset = .025 if aim_inset_mm is None else aim_inset_mm / 1000
                    reachable_inset = next((inset for inset in
                                            dict.fromkeys((primary_inset, .025, -.025))
                                            if possible(arm.kine, center, target_initial, rim - rotation @ TCP,
                                                        rotation, q, inset, final_tilt)), None)
                    if reachable_inset is None:
                        raise RuntimeError('No feasible transport and tilt pair for this rim grasp')
                    record['prefilter_aim_inset_mm'] = reachable_inset * 1000
                approach = plan(arm, current, pregrasp, rotation, 'approach_above_rim')
                entry = plan(arm, approach[-1], rim, rotation, 'enter_bowl', 'bottle')
                if not grasp_tab:
                    plan(arm, entry[-1], lift, rotation, 'trial_lift', 'bottle')
            except RuntimeError as error:
                record['error'] = str(error)
                if any(message in str(error).lower() for message in
                       ('cuda error', 'device-side', 'out of memory', 'illegal memory')):
                    raise
            else:
                retry_aim_insets = (not grasp_tab and rim_pitch is not None and near_side and screen_ik
                                    and reachable_inset != primary_inset)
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

            recording = EpisodeRecording(episode, pose, validate_clutter=hard_scene is not None,
                                         motion_only=draft_trajectory_only,
                                         commands_only=draft_commands_only)
            episode.recorder = recording
            episode.result['video_start_step'] = steps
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
        if smooth_close and not grasp_tab:
            # Shape the first rim contact over 140 ms, then let the same
            # native holding controller settle before the loaded lift.
            for fraction in np.linspace(0., 1., round(.14 / dt) + 1)[1:]:
                blend = fraction * fraction * (3. - 2. * fraction)
                arm.command(enter[-1], OPEN + (hold_m - OPEN) * blend)
                step()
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
        before_level = None
        level_threshold = np.cos(np.deg2rad(13.)) if upright_transport else .94
        steep_grasp = abs(rim_roll) >= 50
        correction_minimum = .78 if steep_grasp else .90
        if (level_lift and not grasp_tab and after[2] - before[2] >= .04
                and correction_minimum <= attitude[2, 2] < level_threshold):
            before_level = {'lift_m': float(after[2] - before[2]),
                            'upright_dot': float(attitude[2, 2])}
            if steep_grasp:
                tool, tool_rotation = arm.pose()
                current = arm.robot.get_joint_positions()[arm.arm]
                inward = arm.kine.base[:2, 3] - after[:2]
                inward /= max(np.linalg.norm(inward), 1e-9)
                for distance in (.085, .06, .04):
                    tip = tool + tool_rotation @ TCP + np.r_[distance * inward, .012]
                    try:
                        retraction = plan(arm, current, tip, tool_rotation, 'lift_level', 'bottle')
                    except RuntimeError as error:
                        if any(term in str(error).lower() for term in
                               ('cuda error', 'out of memory', 'illegal memory', 'device-side')):
                            raise
                    else:
                        follow(arm, retraction, 'lift_level', hold_m, .36, .18)
                        measure('lift_retraction', arm)
                        after, attitude = pose('bottle')
                        before_level['retraction_m'] = distance
                        break
            axis = np.cross(attitude[:, 2], [0., 0., 1.])
            length = np.linalg.norm(axis)
            angle = np.arctan2(length, attitude[2, 2])
            axis /= max(length, 1e-9)
            tool, tool_rotation = arm.pose()
            current = arm.robot.get_joint_positions()[arm.arm]
            retreat = arm.kine.base[:2, 3] - after[:2]
            retreat /= max(np.linalg.norm(retreat), 1e-9)
            level_error = None
            adjustments = ((.65, 0.), (.45, 0.), (.65, .015), (.45, .015))
            if upright_transport:
                adjustments = ((.8, 0.), (.8, .012), *adjustments)
            if steep_grasp:
                adjustments = ((.8, .025), (.8, .04), (.65, .04), *adjustments)
            if lift_level_fraction is not None:
                adjustments = tuple((lift_level_fraction, distance) for distance in (0., .012, .025))
            for fraction, distance in adjustments:
                correction = Rotation.from_rotvec(axis * (angle * fraction))
                corrected_tcp = (after + correction.apply(tool + tool_rotation @ TCP - after)
                                 + np.r_[distance * retreat, 0.])
                try:
                    path = plan(arm, current, corrected_tcp, correction.as_matrix() @ tool_rotation,
                                'lift_level', 'bottle')
                except RuntimeError as error:
                    if any(term in str(error).lower() for term in
                           ('cuda error', 'device-side', 'out of memory', 'illegal memory')):
                        raise
                    level_error = error
                else:
                    before_level['correction_angle_deg'] = float(np.degrees(angle * fraction))
                    before_level['retreat_m'] = distance
                    break
            else:
                raise RuntimeError('lift_level: no reachable correction') from level_error
            follow(arm, path, 'lift_level', hold_m, .36, .18)
            measure('lift_level', arm)
            after, attitude = pose('bottle')
        report = {'lift_m': float(after[2] - before[2]), 'upright_dot': float(attitude[2, 2]),
                  'hold_m': hold_m, 'gripper_m': arm.robot.get_joint_positions()[arm.grip].tolist()}
        if before_level is not None:
            report['before_level'] = before_level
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
                     aim_inset_mm=aim_inset_mm, handleless=not grasp_tab,
                     preferred_pour=preferred_pour, retry_aim_insets=retry_aim_insets,
                     retrace_transport=retrace_transport, direct_home_after_release=direct_home_after_release,
                     reverse_pour_exit=reverse_pour_exit, reuse_tilt_plan=reuse_tilt_plan,
                     stabilize_source_return=stabilize_source_return, pour_lateral_mm=pour_lateral_mm,
                     recover_placement=recover_placement, finish_draining=finish_draining,
                     track_grasp=track_grasp, check_tilt_clearance=check_tilt_clearance,
                     fast_tilt_exit=fast_tilt_exit, upright_transport=upright_transport,
                     segment_transport=stabilize_source_transport and transport_settle and stabilize_lift)
    if draft_trajectory_only:
        episode.result.update(steps_completed=steps, execution_profile=execution_profile,
                              recorded_motion_duration_s=steps * dt)
        return {**episode.result, 'motion': phases}
    if recording is not None:
        episode.result['video_frames'] = int(recording.frame_count)
        episode.result['video_fps'] = 30
        episode.result['steps_completed'] = int(steps)
        if execution_profile == 'fast30':
            episode.frame_count = recording.frame_count
            from shared_runtime.fast30 import finalize
            finalize(episode.result, episode)
            if not episode.result.get('within_motion_budget'):
                raise RuntimeError('fast30 motion or video exceeded the 30 second budget')
        return {**episode.result, 'rgb_frames': recording.frame_count, 'motion': phases}
    return phases
