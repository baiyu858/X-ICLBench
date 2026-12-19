"""Verify recorded T11 timelines and export observation-to-action/state joins."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tasks.ICL011_plug_in_charger.collection_tools.expert.capture_contract import CAMERA_NAMES, CAPTURE_PROFILE

def require(condition, message):
    if not condition:
        raise ValueError(message)

def audit_episode(directory, *, legacy_drop_first=False, result=None):
    directory = Path(directory)
    if result is None:
        result = _public_loads((directory / 'result.json').read_text())
    rows = [_public_loads(line) for line in (directory / 'trajectory.jsonl').read_text().splitlines()]
    frames = [_public_loads(line) for line in (directory / 'video_frames.jsonl').read_text().splitlines()]
    actions = _public_loads((directory / 'replay_actions.json').read_text())
    require(bool(rows) and bool(frames), 'Empty trajectory or frame index')
    dt = float(result['physics_dt_s'])
    fps = float(result['video_fps'])
    steps = np.array([row['step'] for row in rows])
    times = np.array([row['time_s'] for row in rows])
    require(np.array_equal(steps, np.arange(len(rows))), 'Trajectory steps are not consecutive from zero')
    require(np.allclose(times, steps * dt, atol=1e-12, rtol=0), 'Trajectory timestamp/step mismatch')
    require(np.array_equal(actions['timestamp'], times), 'Action timestamps differ from observations')
    commands = []
    for row in rows:
        command = []
        for robot in row['robots']:
            command.extend((robot['joint_position_command'][robot['joint_names'].index(f'joint{i}')] for i in range(1, 8)))
        commands.append(command)
    require(np.array_equal(actions['action'], commands), 'Stored action differs from the applied command')
    counted = result.get('action_observation_alignment', {}).get('version') == 't11_counted_warmup_v1'
    five_camera = result.get('capture_profile') == CAPTURE_PROFILE
    require(counted or legacy_drop_first, 'Legacy uncounted warmup: use --legacy-drop-first to exclude frame zero')
    if five_camera:
        require(counted, 'Five-camera recording requires counted physics warmup')
    if counted:
        require(not legacy_drop_first, 'Do not discard the valid first frame of a counted-warmup episode')
        native = np.array([row['native_physics_step'] for row in rows])
        require(np.array_equal(np.diff(native), np.diff(steps)), 'An uncounted native physics step exists')
    parquet = {}
    for (name, kind, width) in [('joint', 'joint', 8), ('ee_pose', 'pose', 7), ('ee_delta', 'delta', 6)]:
        table = pq.read_table(directory / (name + '.parquet')).to_pydict()
        require(np.array_equal(table['frame_idx'], steps), f'{name}: row index mismatch')
        require(np.array_equal(table['timestamp'], times), f'{name}: timestamp mismatch')
        # The shared export uses the consecutive trajectory step as frame_idx.
        if five_camera and ('step' in table or 'native_physics_step' in table):
            require(np.array_equal(table.get('step'), steps), f'{name}: physics-step mismatch')
            require(np.array_equal(table.get('native_physics_step'), native), f'{name}: native physics-step mismatch')
        maximum = 0.0
        for (i, side) in enumerate(('left', 'right')):
            values = []
            for row in rows:
                robot = row['robots'][i]
                if kind == 'joint':
                    value = robot['positions']
                elif kind == 'pose':
                    value = robot['ee_pose_world_xyz_wxyz']
                else:
                    delta = robot['ee_delta_world_xyz_rotvec']
                    value = delta['translation_m'] + delta['rotation_rad']
                values.append(value)
            columns = [f'{side}_{j}' for j in range(width)]
            if not all(column in table for column in columns):
                columns = [f'{side}_{kind}_{j}' for j in range(width)]
            recorded = np.column_stack([table[column] for column in columns])
            maximum = max(maximum, float(np.max(np.abs(recorded - np.asarray(values)))))
        require(maximum < 1e-06, f'{name}: exported state values differ from the trajectory')
        parquet[name] = {'rows': len(steps), 'maximum_export_rounding_error': maximum}
    depth_columns = ['frame_idx', 'cam_name', 'depth_width', 'depth_height', 'depth_nbytes']
    if five_camera:
        depth_columns += ['timestamp', 'step', 'native_physics_step']
    depths = pq.read_table(directory / 'depth.parquet', columns=depth_columns).to_pylist()
    lookup = {(row['cam_name'], row['frame_idx']): row for row in depths}
    require(len(lookup) == len(depths), 'Duplicate camera/depth frame')
    camera_names = set(result['camera_videos'])
    if five_camera:
        require(counted, 'Five-camera recording requires counted physics warmup')
        require(camera_names == set(CAMERA_NAMES) == set(result['recording_camera_names']), 'Five-camera contract has missing or unexpected cameras')
    require(len(depths) == len(frames) * len(camera_names), 'Depth/video frame count mismatch')
    mapping = []
    rounding = []
    for (i, frame) in enumerate(frames):
        step = frame['step']
        require(frame['frame'] == i, 'Video frame indices are not consecutive')
        require(0 <= step < len(rows), 'Video frame has no trajectory row')
        require(abs(frame['time_s'] - times[step]) < 1e-12, 'Video/trajectory timestamp mismatch')
        if counted:
            require(frame['native_physics_step'] == rows[step]['native_physics_step'], 'Video and trajectory describe different native physics steps')
        require(set(frame['depth']) == camera_names, 'Missing camera in depth frame index')
        for (name, metadata) in frame['depth'].items():
            depth = lookup.get((name, i))
            require(metadata['frame'] == i and depth is not None, 'Missing/misindexed depth frame')
            require(depth['depth_width'] == metadata['width'] and depth['depth_height'] == metadata['height'], 'Depth dimensions differ from frame metadata')
            require(depth['depth_nbytes'] == depth['depth_width'] * depth['depth_height'] * 2, 'Invalid depth byte count')
            if five_camera:
                require(depth['step'] == step and depth['native_physics_step'] == frame['native_physics_step'] and (abs(depth['timestamp'] - frame['time_s']) < 1e-12), 'Depth frame describes a different simulation time/physics step')
                require(metadata['step'] == step and metadata['native_physics_step'] == frame['native_physics_step'] and (abs(metadata['timestamp'] - frame['time_s']) < 1e-12), 'Depth frame metadata describes a different simulation time/physics step')
        rounding.append(frame['time_s'] - frames[0]['time_s'] - i / fps)
        if legacy_drop_first and i == 0:
            continue
        mapping.append({'observation_index': len(mapping), 'video_frame_idx': i, 'video_timestamp_s': i / fps, 'timestamp_s': frame['time_s'], 'step': step, 'native_physics_step': frame.get('native_physics_step'), 'state_row': step, 'applied_action_row': step, 'next_action_row': step + 1 if step + 1 < len(rows) else None, 'depth_frames': {name: i for name in camera_names}})
    require(max(map(abs, rounding)) <= dt + 1e-09, 'Video frame schedule drifts beyond one physics tick')
    require(frames[0]['step'] == result['video_start_step'], 'Video origin does not match its first frame')
    videos = {}
    for (name, metadata) in result['camera_videos'].items():
        output = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=nb_frames,r_frame_rate,duration:frame=best_effort_timestamp_time', '-of', 'json', str(directory / metadata['file'])], capture_output=True, text=True, check=True)
        probe = _public_loads(output.stdout)
        stream = probe['streams'][0]
        pts = np.array([float(frame['best_effort_timestamp_time']) for frame in probe['frames']])
        require(int(stream['nb_frames']) == len(frames) and len(pts) == len(frames), 'Encoded video frame count mismatch')
        require(np.allclose(pts, np.arange(len(frames)) / fps, atol=1e-06, rtol=0), 'Encoded video PTS mismatch')
        videos[name] = stream
    report = {'status': 'native_step_alignment_verified' if counted else 'legacy_first_frame_excluded', 'episode': str(directory.resolve()), 'trajectory_rows': len(rows), 'action_rows': len(commands), 'video_frames': len(frames), 'usable_observation_rows': len(mapping), 'excluded_video_frames': [0] if legacy_drop_first else [], 'depth_frames_per_camera': dict(Counter((row['cam_name'] for row in depths))), 'physics_dt_s': dt, 'video_start_time_s': frames[0]['time_s'], 'maximum_video_grid_rounding_s': max(map(abs, rounding)), 'videos': videos, 'parquet': parquet, 'observation_order': 'Applied action row s -> physics tick -> state/image at step s. For a pre-action training input, observation at s uses next_action_row s+1.', 'limitations': ['Native step counters and capture order are verified; independent renderer timestamps are not recorded.']}
    if legacy_drop_first:
        report['limitations'].append('Original frame zero has no exact matching recorded state and is excluded without modifying source files; legacy native counters are unavailable.')
    (directory / 'observation_alignment.jsonl').write_text(''.join((json.dumps(row) + '\n' for row in mapping)))
    (directory / 'timeline_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--legacy-drop-first', action='store_true', help='Exclude the uncounted first frame in an old episode; preserve original videos/data')
    args = parser.parse_args()
    report = audit_episode(args.episode, legacy_drop_first=args.legacy_drop_first)
    print(json.dumps({key: report[key] for key in ['status', 'video_frames', 'usable_observation_rows', 'excluded_video_frames']}))
