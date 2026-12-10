"""Reject partial, unstable, or incompletely recorded ICL038 rollouts."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import hashlib
import json
import numpy as np
from tasks.ICL038_retrieve_use_return_tool.collection_tools.motion_profile import PROFILE
GATES = ('drawer_open', 'eraser_load_gate', 'robot_wipe', 'tool_return', 'drawer_close', 'tool_final_in_drawer')

def audit_motion(directory, dt):
    p = Path(directory)
    rows = [_public_loads(s) for s in (p / 'trajectory.jsonl').read_text().splitlines()]
    times = np.array([r['time_s'] for r in rows])
    if len(rows) < 2 or not np.allclose(times, np.arange(len(rows)) * dt, atol=1e-09):
        raise ValueError('Missing, repeated, or irregular physical state samples')
    metrics = {}
    for side in ('left', 'right'):
        robots = [next((a for a in r['robots'] if a['arm'] == side)) for r in rows]
        ids = [robots[0]['joint_names'].index(f'joint{i}') for i in range(1, 7)]
        joints = np.array([r['positions'] for r in robots])[:, ids]
        ee = np.array([r['ee_pose_world_xyz_wxyz'][:3] for r in robots])
        command = np.array([r['joint_position_command'] for r in robots])[:, ids]
        speed = float(np.max(np.abs(np.diff(joints, axis=0))) / dt)
        ee_speed = float(np.max(np.linalg.norm(np.diff(ee, axis=0), axis=1)) / dt)
        error = float(np.max(np.abs(command - joints)))
        if not all((np.isfinite(a).all() for a in (joints, ee, command))):
            raise ValueError('Non-finite measured or commanded state')
        if np.max(np.abs(joints)) > np.pi + 0.03 or speed > PROFILE['maximum_measured_joint_speed_rad_s'] or ee_speed > PROFILE['maximum_measured_link6_speed_m_s'] or (error > PROFILE['maximum_tracking_error_rad']):
            raise ValueError(f'{side}: measured motion limits failed: joint_speed={speed}, ee_speed={ee_speed}, tracking_error={error}')
        metrics[side] = dict(maximum_joint_speed_rad_s=speed, maximum_link6_speed_m_s=ee_speed, maximum_tracking_error_rad=error)
    return dict(passed=True, physics_samples=len(rows), metrics=metrics, duration_s=float(times[-1]), limits=dict(joint_speed_rad_s=PROFILE['maximum_measured_joint_speed_rad_s'], link6_speed_m_s=PROFILE['maximum_measured_link6_speed_m_s'], tracking_error_rad=PROFILE['maximum_tracking_error_rad']), commanded_limits=dict(joint_speed_rad_s=PROFILE['joint_speed_rad_s'], link6_speed_m_s=PROFILE['link6_speed_m_s']), motion_profile=dict(PROFILE))

def require_admissible(result, directory=None):
    if not (result.get('success') and result.get('full_robot_sequence_tested') and (result.get('until') == 'complete') and result.get('robot_motion_executed') and result.get('dataset_validation', {}).get('passed') and result.get('trajectory_quality', {}).get('passed') and (result.get('planner_calls', 0) > 0) and (not result.get('planning_fallback_used', True))):
        raise ValueError('Rollout is not a complete, physically executed and recorded expert episode')
    if result.get('traceback') or result.get('cleanup_error'):
        raise ValueError('Execution or recording failed')
    timing = result.get('task_timing', {})
    visual = result.get('board_visual_validation', {})
    videos = result.get('camera_videos', {})
    if not timing.get('passed') or not visual.get('passed') or visual.get('dark_pixel_count') != 0 or (not 0 < timing.get('duration_s', float('inf')) <= PROFILE['maximum_episode_s']) or (timing.get('playback_speed') != 1.0) or (result.get('motion_profile') != PROFILE) or (len(videos) != 5) or any((v.get('frames', 0) <= 0 or v['frames'] / PROFILE['video_fps'] > PROFILE['maximum_episode_s'] for v in videos.values())):
        raise ValueError('Require a complete original-speed five-camera episode within 40 seconds')
    if not all((result.get(key, {}).get('passed') for key in GATES + ('drawer_pinch', 'eraser_pinch'))):
        raise ValueError('Missing physical task success gates')
    wipe = result.get('robot_wipe', {})
    if not result.get('wipe_alignment', {}).get('passed') or wipe.get('remaining') != 0 or wipe.get('sweep_count') != 1 or (wipe.get('working_face') != 'black') or (wipe.get('reverse_or_cleanup_passes') != 0) or (wipe.get('ink_visibility') != 'invisible'):
        raise ValueError('Require aligned black face, one sweep, zero remaining ink and no visible ink mesh')
    if any((result.get(key) != 0 for key in ('task_teleports_during_demonstration', 'external_tool_forces_during_demonstration', 'drawer_motor_targets_during_demonstration'))):
        raise ValueError('Non-robot task actuation detected')
    if directory is not None:
        directory = Path(directory)
        for (name, digest) in result['source_sha256'].items():
            if hashlib.sha256((directory / 'source_snapshot' / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Source snapshot checksum failed: {name}')
    return True
