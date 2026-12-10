"""Compact successful episodes without changing recorded actions or video timing."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import json
DATA_FILES = ('trajectory.jsonl', 'joint_trajectory.jsonl', 'ee_pose_world.jsonl', 'ee_delta_world.jsonl', 'video.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4', 'video_left_front.mp4', 'video_right_front.mp4', 'video_frames.jsonl', 'joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet', 'source_layout.json', 'replay_actions.json', 'replay_reference.json', 'result.json', 'observation_alignment.jsonl', 'timeline_verification.json')
DEBUG_FILES = ('curobo_nominal_paths.jsonl', 'curobo_planner_calls.jsonl', 'curobo_scene_snapshots.jsonl', 'expert_plan.json', 'expert_plan_after_socket_transfer.json', 'initial_framing.json', 'initial_head.png', 'measured_descent_paths.jsonl', 'scene_metadata.json')
RESULT_FIELDS = ('success', 'score', 'seed', 'environment', 'expert_implementation', 'planner_backend', 'cleanup_recovery', 'failure_reasons', 'success_contract_version', 'success_contract', 'official_reward', 'hard_runtime_validation', 'hard_smoke_passed', 'expert_collection_skipped', 'dataset_split', 'hard_scene', 'hard_episode_index', 'hard_batch_seed', 'hard_motion_clearance', 'task_layout_randomization', 'physical_gpu', 'gpu_selection', 'physics_dt_s', 'state_hz', 'video_fps', 'steps_completed', 'video_frames', 'camera_videos', 'camera_validation', 'camera_frame_index', 'video_start_step', 'camera_depth', 'end_effector_pose_schema', 'end_effector_delta_schema', 'action_observation_alignment', 'execution_profile', 'simulation_elapsed_s', 'timeline_validation', 'recording_complete', 'capture_profile', 'recording_camera_names', 'replay_timing_plan', 'replay_pose_feedback', 'recorded_motion_duration_s', 'recorded_video_duration_s', 'motion_budget_s', 'within_motion_budget', 'wall_elapsed_s', 'replay_time_scale', 'replay_executed_action_count', 'dataset_schema_version', 'replay_reference', 'visual_overrides', 'environment_overrides', 'motion_speed', 'scene', 'initial_states', 'native_config', 'task_body_initialization', 'collision_offsets', 'object_pose_commands_after_reset', 'grasp_attachment_constraints', 'layout_resampled', 'object_pose_source', 'render_transform_sync', 'collision_scope', 'replay_source_episode', 'replay_source_seed', 'replay_source_action_count', 'replay_source_layout', 'replay_camera_profile', 'replay_success_contract_version', 'replay_success_contract_socket_pair', 'replay_actions_completed', 'measured_sustained_lift_m')

def compact_episode(directory, result):
    """Remove only known debug products of a completed, validated native episode."""
    directory = Path(directory)
    if not result.get('success') or result.get('environment') != 'official':
        return result
    missing = [name for name in DATA_FILES if name != 'result.json' and (not (directory / name).is_file() or (directory / name).stat().st_size == 0)]
    if missing:
        raise ValueError(f'Cannot compact episode with missing data: {missing}')
    for name in DEBUG_FILES:
        (directory / name).unlink(missing_ok=True)
    compact = {key: result[key] for key in RESULT_FIELDS if key in result}
    compact['dataset_files'] = list(DATA_FILES)
    if result.get('cleanup_recovery'):
        report = result['cleanup_recovery']['report']
        if not (directory / report).is_file():
            raise ValueError('Cannot compact recovered episode without its revalidation report')
        compact['dataset_files'].append(report)
    if result.get('dataset_split') == 'hard':
        from tasks.ICL011_plug_in_charger.collection_tools.expert.hard import HARD_FILES
        required = list(HARD_FILES)
        texture = result.get('hard_scene', {}).get('table', {}).get('texture_file')
        if texture:
            required.append(texture)
        if any((not (directory / name).is_file() for name in required)):
            raise ValueError('Cannot compact Hard episode with missing scene provenance')
        compact['dataset_files'] += required
    compact['storage_profile'] = 'compact_native_expert_v1'
    return compact
import hashlib
MOTOR_NAMES = [name for side in ('left', 'right') for name in [f'{side}_arm_joint_{i}' for i in range(6)] + [f'{side}_gripper']]

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def export_parquet_modalities(directory):
    """Export native T11 JSONL streams; depth is already written to Parquet."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    trajectory = directory / 'trajectory.jsonl'
    frames_path = directory / 'video_frames.jsonl'
    if not trajectory.is_file() or not frames_path.is_file():
        raise ValueError('missing native trajectory/video frame index')
    rows = [_public_loads(line) for line in trajectory.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('empty trajectory')
    n = len(rows)
    ts = np.asarray([float(r.get('time_s', 0.0)) for r in rows], dtype=np.float64)

    def wide(kind):
        cols = {'frame_idx': np.arange(n, dtype=np.int64), 'timestamp': ts, 'step': np.asarray([r['step'] for r in rows], dtype=np.int64)}
        if all(('native_physics_step' in r for r in rows)):
            cols['native_physics_step'] = np.asarray([r['native_physics_step'] for r in rows], dtype=np.int64)
        for (ridx, side) in enumerate(('left', 'right')):
            vals = []
            for r in rows:
                robot = r.get('robots', [{}, {}])[ridx]
                if kind == 'joint':
                    vals.append(robot.get('positions', []))
                elif kind == 'pose':
                    vals.append(robot.get('ee_pose_world_xyz_wxyz', []))
                else:
                    d = robot.get('ee_delta_world_xyz_rotvec', {})
                    vals.append(list(d.get('translation_m', [])) + list(d.get('rotation_rad', [])))
            width = {'joint': 8, 'pose': 7, 'delta': 6}[kind]
            for j in range(width):
                cols[f'{side}_{kind}_{j}'] = np.asarray([v[j] if len(v) > j else np.nan for v in vals], dtype=np.float32)
        return pa.table(cols)
    pq.write_table(wide('joint'), directory / 'joint.parquet', compression='zstd')
    pq.write_table(wide('pose'), directory / 'ee_pose.parquet', compression='zstd')
    pq.write_table(wide('delta'), directory / 'ee_delta.parquet', compression='zstd')
    if not (directory / 'depth.parquet').is_file() or (directory / 'depth.parquet').stat().st_size == 0:
        raise ValueError('missing depth.parquet written by the episode capture')
    return ['joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'depth.parquet']
