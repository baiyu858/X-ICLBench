"""Replay the saved ICL025 joint commands through the native motor controller."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scene import FILL_MAX, FILL_MIN, REPO, ROOT, TARGET_LEVEL, write_json
from expert import object_pose


def read(path):
    return json.loads(path.read_text())


def replay(env, config, source: Path, output: Path, liquid, *, visibility_probe=False, optics_sweep=False,
           record=False, hard_guard=None):
    from env.robot_manager.control_manager import MetaControl
    from motion_probe import build_episode
    from task_packages.ICL062_stack_bowls.tools.expert.contacts import configure_bowls, configure_pads

    saved = read(source / 'episode.json')
    if saved['status'] != 'validated':
        raise ValueError('Replay requires a validated recorded episode')
    episode = build_episode(env, config, REPO, output)
    configure_bowls(episode)
    configure_pads(episode)
    drive = saved.get('gripper_drive', {'stiffness': 14000., 'damping': 235.})
    for arm in episode.arms:
        arm.robot.key.write_joint_stiffness_to_sim(drive['stiffness'], joint_ids=arm.grip)
        arm.robot.key.write_joint_damping_to_sim(drive['damping'], joint_ids=arm.grip)
    start = liquid.read(object_pose(env, 'bottle'), object_pose(env, 'cup'))
    if start['particle_total'] != saved['initial_fluid']['particle_total'] or start['outside_count'] > .005 * start['particle_total']:
        raise RuntimeError(f'Replay initial liquid differs from stored setup: {start}')
    observations = {sample['step']: sample for sample in saved.get('dual_pour_samples', ())}
    dual_hold_confirmed = []
    max_joint_error = 0.
    final_step = 0
    from contextlib import nullcontext
    from expert import recording_session

    recording = None
    if record:
        from episode_recording import EpisodeRecording
        recording = EpisodeRecording(episode, lambda name: object_pose(env, name))
    else:
        # The native synchronized recorder advances one render warmup step.
        env.sim_step(render=False)
    interval_peaks = np.zeros(len(saved['phase_report']))
    interval_index = 0
    previous = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in episode.arms]
    dual = []
    row = None
    trajectory = source / 'trajectory.jsonl'
    with recording_session(recording) if recording is not None else nullcontext():
        with (trajectory.open() if trajectory.is_file()
              else gzip.open(trajectory.with_suffix('.jsonl.gz'), 'rt')) as stream:
            for line in stream:
                row = json.loads(line)
                final_step = row['step']
                if not final_step:
                    continue
                for arm, robot in zip(episode.arms, row['robots'], strict=True):
                    commands = np.asarray(robot['joint_position_command'])
                    arm.command(commands[arm.arm], commands[arm.grip[0]])
                    if record:
                        arm.phase = robot['phase']
                        arm.target = robot['held_object']
                env.step([MetaControl(episode.pending_controls)])
                env.sim_step(render=False)
                if hard_guard is not None and final_step % 8 == 0:
                    hard_guard.episode.step_count = final_step
                    hard_guard.check()
                if visibility_probe and final_step in observations and 900 <= observations[final_step]['target_particles'] <= 3000:
                    from visibility_probe import snapshot
                    snapshot(env, episode, output, liquid, final_step, sweep=optics_sweep)
                    return
                if final_step in observations:
                    shot = observations[final_step]
                    poses = {name: object_pose(env, name) for name in ('bottle', 'cup')}
                    lifted = {name: float(poses[name][0][2]) for name in poses}
                    dual_hold_confirmed.append(
                        lifted['bottle'] > saved['initial']['bottle_xyz_m'][2] + .038
                        and lifted['cup'] > saved['initial']['cup_xyz_m'][2] + .058
                        and all(abs(lifted[name]-shot['vessel_base_z_m'][name]) <= .018 for name in lifted)
                    )
                    if record:
                        measured = liquid.read(poses['bottle'], poses['cup'])
                        owners = {robot['held_object']: index for index, robot in enumerate(row['robots'])
                                  if robot['held_object'] in ('bottle', 'cup')}
                        if owners != shot['arms']:
                            raise RuntimeError('The saved motors released a vessel during the recorded pour')
                        dual.append({'step': final_step, 'arms': owners,
                                     'vessel_base_z_m': lifted, 'target_particles': measured['target_count'],
                                     'measured': measured})
                phase = saved['phase_report'][interval_index]
                while final_step > phase['last_step'] and interval_index + 1 < len(interval_peaks):
                    interval_index += 1
                    phase = saved['phase_report'][interval_index]
                for arm, robot in zip(episode.arms, row['robots'], strict=True):
                    actual = arm.robot.get_joint_positions()[arm.arm]
                    delta = np.asarray(robot['positions'])[arm.arm] - actual
                    max_joint_error = max(max_joint_error, float(np.max(np.abs(delta))))
                    if record and phase['arm'] == arm.index and phase['first_step'] < final_step <= phase['last_step']:
                        velocity = np.max(np.abs(actual-previous[arm.index])) / episode.physics_dt
                        interval_peaks[interval_index] = max(interval_peaks[interval_index], float(velocity))
                    previous[arm.index] = actual.copy()
                if recording is not None:
                    recording.step_count = final_step
                    recording.capture_after_step()
    if row is None or not final_step:
        raise ValueError('Empty trajectory replay')
    bottle = object_pose(env, 'bottle')
    cup = object_pose(env, 'cup')
    fluid = liquid.read(bottle, cup)
    difference = float(abs(fluid['cup_level_m'] - saved['final_fluid']['cup_level_m']))
    checks = {
        'command_count': final_step == saved['steps_completed'],
        'both_vessels_airborne_during_pour': (bool(observations) and
                                              len(dual_hold_confirmed) == len(observations)
                                              and all(dual_hold_confirmed)),
        'end_pose_close': bool(np.linalg.norm(cup[0] - row['objects']['cup']['position_m']) < .014
                               and np.linalg.norm(bottle[0] - row['objects']['bottle']['position_m']) < .020),
        'both_upright': bool(min(bottle[1][2,2], cup[1][2,2]) > .96),
        'spill_within_limit': fluid['outside_count'] <= .020 * fluid['particle_total'],
        'matches_level': FILL_MIN <= fluid['cup_level_m'] <= FILL_MAX and difference <= .008,
        'has_residual': fluid['source_count'] >= .10 * fluid['particle_total'],
        'joint_tracking': max_joint_error < .080,
    }
    result = {'passed': all(checks.values()), 'method': 'saved_joint_commands', 'checks': checks, 'step_count': final_step,
              'max_joint_error_rad': max_joint_error, 'final_fluid': fluid, 'level_difference_m': difference}
    if hard_guard is not None:
        result['hard_runtime_validation'] = hard_guard.report
    write_json(output / 'physics_replay.json', result)
    print(f'[ICL025] Physics replay {result}', flush=True)
    if not result['passed']:
        raise RuntimeError('Saved layout and commanded trajectory failed independent physics replay')

    if recording is not None:
        if not dual or dual[-1]['target_particles'] < 100:
            raise RuntimeError('Fresh capture did not measure liquid entering the held cup')
        phase_report = [{**phase, 'peak_joint_speed_rad_s': float(peak)}
                        for phase, peak in zip(saved['phase_report'], interval_peaks, strict=True)]
        bottle_returned = np.linalg.norm(bottle[0] - saved['initial']['bottle_xyz_m']) < .028
        reevaluated = {
            'vessels_upright': checks['both_upright'],
            'bottle_returned': bool(bottle_returned),
            'both_grasped_above_table_during_transfer': checks['both_vessels_airborne_during_pour'],
            'spill_at_most_two_percent': checks['spill_within_limit'],
            'at_black_mark': checks['matches_level'],
            'source_has_residual': checks['has_residual'],
        }
        if not all(reevaluated.values()):
            raise RuntimeError(f'Fresh recording missed the clean contract: {reevaluated}')
        return {
            **recording.result, 'planner_backend': 'curobo',
            'planner_instance': 'physically executed joint commands planned by RoboDojo cuRobo',
            'recapture_source': str(source.relative_to(ROOT)),
            'recaptured_command_sha256': hashlib.sha256((source / 'trajectory.jsonl').read_bytes()).hexdigest(),
            'recapture_physics_checks': checks, 'amount_checks': reevaluated,
            **({'hard_runtime_validation': hard_guard.report} if hard_guard is not None else {}),
            'gripper_drive': drive, 'initial_fluid': start, 'final_fluid': fluid,
            'after_pour': dual[-1]['measured'], 'target_level_m': TARGET_LEVEL,
            'dual_pour_samples': dual, 'phase_report': phase_report, 'steps_completed': final_step,
        }
