"""Re-execute successful motor commands in a fresh scene, with live evidence."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
import json
from pathlib import Path
import numpy as np
from .human_correspondence import sha256
MECHANICAL_CHECKS = ('inserted_before_turn', 'clockwise_turn', 'core_unlocked', 'shackle_open', 'lock_lifted', 'key_lifted', 'separate_hands', 'held_during_operation')
CLEANUP_PHASES = ('retreat_after_release', 'return_to_origin', 'carry_open_lock_to_table', 'set_down_open_lock')

def load_source(directory, episode_id, source_layout):
    directory = Path(directory).resolve()
    result = _public_loads((directory / 'result.json').read_text())
    if result.get('human_episode_id') != episode_id:
        raise ValueError('Replay source must have verified mechanical success for the same human ID')
    if not all((result.get('success_checks', {}).get(k) is True for k in MECHANICAL_CHECKS)) and result.get('failure_stage') != 'post_unlock_setdown':
        raise ValueError('Replay source must have verified mechanical success for the same human ID')
    if _public_loads((directory / 'source_layout.json').read_text()) != source_layout:
        raise ValueError('Replay source human layout changed')
    rows = [_public_loads(line) for line in (directory / 'trajectory.jsonl').open()]
    if len(rows) < 2 or any((b['time_s'] <= a['time_s'] for (a, b) in zip(rows, rows[1:]))):
        raise ValueError('Replay requires a continuous increasing source trajectory')
    if not all((result.get('success_checks', {}).get(k) is True for k in MECHANICAL_CHECKS)):
        verified = result.get('failure_stage') == 'post_unlock_setdown' and any((all(({**row.get('padlock', {}).get('success_checks', {}), **row.get('bimanual', {}).get('success_checks', {})}.get(k) is True for k in MECHANICAL_CHECKS)) and (not operation_completed(row)) for row in rows))
        if not verified:
            raise ValueError('Replay source must have verified mechanical success for the same human ID')
    return (directory, result, rows)

def operation_started(row):
    return any((e['event'] == 'bimanual_operation_started' for e in row.get('bimanual', {}).get('events', [])))

def operation_completed(row):
    return any((e['event'] == 'bimanual_operation_completed' for e in row.get('bimanual', {}).get('events', [])))

def group_key(row):
    return (tuple(((r['phase'], r.get('held_object')) for r in row['robots'])), operation_started(row), operation_completed(row))

def retime_commands(commands, seconds, dt, scale, protected, held):
    """Use one clock for both arms and grippers; preserve command ordering."""
    commands = np.asarray(commands, float)
    if commands.ndim != 3 or commands.shape[1:] != (2, 8) or (not np.isfinite(commands).all()):
        raise ValueError('Replay commands must contain two finite eight-joint arrays')
    duration = max(dt, seconds * (1.0 if protected else scale))
    for _ in range(20):
        steps = max(2, int(np.ceil(duration / dt)) + 1)
        old = np.linspace(0.0, 1.0, len(commands))
        new = np.linspace(0.0, 1.0, steps)
        values = np.stack([np.column_stack([np.interp(new, old, commands[:, arm, joint]) for joint in range(8)]) for arm in range(2)], axis=1)
        padded = np.concatenate((values[:1], values, values[-1:]))
        v = np.diff(padded, axis=0) / dt
        a = np.diff(v, axis=0) / dt
        limits = np.array([1.2 if h else 2.8 for h in held])
        acceleration_limits = np.array([30.0 if h else 120.0 for h in held])
        ratio = max(float(np.max(np.abs(v[:, :, :6]) / limits[None, :, None])), float(np.max(np.abs(v[:, :, 6:])) / 0.12), float(np.sqrt(np.max(np.abs(a[:, :, :6]) / acceleration_limits[None, :, None]))))
        if ratio <= 1.000001:
            return values
        duration = (steps - 1) * dt * max(1.05, ratio)
    raise RuntimeError('Replay cannot satisfy joint/gripper speed limits')

def execute(env):
    (directory, source, rows) = env.replay_source
    env.result['failure_stage'] = 'success_replay'
    evidence = dict(source_directory=str(directory), source_result_sha256=sha256(directory / 'result.json'), source_trajectory_sha256=sha256(directory / 'trajectory.jsonl'), groups=[], passed=False)
    env.result['success_replay'] = evidence
    env.result['arm_assignment'] = source['arm_assignment']
    env.result['pickup_order'] = source.get('pickup_order')
    for (_, group) in itertools.groupby(rows, group_key):
        group = list(group)
        if operation_completed(group[0]) or any((r['phase'] in CLEANUP_PHASES for r in group[0]['robots'])):
            break
        robots = group[0]['robots']
        trial_starts = {}
        for (arm, robot) in zip(env.arms, robots):
            arm.phase = robot['phase']
            arm.target = robot.get('held_object')
            label = arm.target
            if label and arm.phase.startswith('trial_lift') and (label not in env.grasp_references):
                trial_starts[label] = env.object_pose(label)[0].copy()
                env._audit_live_grasp(arm, label, 'replay_before_trial_lift')
                (rel_p, rel_r) = env._object_in_tool(arm, *env.object_pose(label))
                env.grasp_references[label] = (arm.index, rel_p.copy(), rel_r.copy())
        if operation_started(group[0]) and (not env.bimanual_state.started):
            env.bimanual_state.begin_operation(env.step_count * env.physics_dt)
        raw = np.array([[r['joint_position_command'] for r in row['robots']] for row in group])
        start = np.array([arm.commanded for arm in env.arms])
        raw = np.concatenate((start[None], raw))
        seconds = max(env.physics_dt, group[-1]['time_s'] - group[0]['time_s'] + source['physics_dt_s'])
        moving = np.max(np.ptp(raw[:, :, :6], axis=0), axis=1) > 1e-06
        protected = any((m and r['phase'].startswith(('grasp_', 'trial_lift', 'insert_key', 'turn_key')) for (m, r) in zip(moving, robots))) or not any(moving)
        commands = retime_commands(raw, seconds, env.physics_dt, env.args.motion_time_scale, protected, [r.get('held_object') is not None for r in robots])
        for (arm, robot) in zip(env.arms, robots):
            if moving[arm.index]:
                env.curobo_backend.scene(arm.index, arm.target, arm.phase)
                env.curobo_backend.validate_path(arm.index, commands[:, arm.index, :6], arm.target, arm.phase)
        for frame in commands[1:]:
            for (arm, joints) in zip(env.arms, frame):
                arm.command(joints[arm.arm], float(np.mean(joints[arm.grip])))
            env.step()
        for arm in env.arms:
            if arm.target and arm.phase.startswith('trial_lift'):
                if arm.target in trial_starts:
                    delta = env.object_pose(arm.target)[0] - trial_starts[arm.target]
                    trial = dict(arm=arm.index, object=arm.target, requested_lift_m=0.015, measured_lift_m=float(delta[2]), xy_drift_m=float(np.linalg.norm(delta[:2])))
                    trial['passed'] = trial['measured_lift_m'] >= 0.01 and trial['xy_drift_m'] <= 0.01
                    env.result.setdefault('grasp_trials', []).append(trial)
                    if not trial['passed']:
                        raise RuntimeError(f'Replay failed measured trial lift: {trial}')
                env._audit_live_grasp(arm, arm.target, 'replay_after_trial_lift')
                (rel_p, rel_r) = env._object_in_tool(arm, *env.object_pose(arm.target))
                env.grasp_references[arm.target] = (arm.index, rel_p.copy(), rel_r.copy())
        evidence['groups'].append(dict(phases=[r['phase'] for r in robots], source_seconds=seconds, actual_seconds=(len(commands) - 1) * env.physics_dt))
    checks = env._evaluate_success()['success_checks']
    if not all((checks.get(k) is True for k in MECHANICAL_CHECKS)):
        raise RuntimeError(f'Replayed motion did not reproduce mechanical success: {checks}')
    evidence['passed'] = True
    env.finish_task(env.arms[source['arm_assignment']['key_arm']], env.arms[source['arm_assignment']['lock_arm']])
