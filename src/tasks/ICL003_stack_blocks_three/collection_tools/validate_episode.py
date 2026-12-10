"""Independent saved-state, official-reward and five-camera acceptance checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.five_camera_dataset import validate_dataset
from core.common.hard_lighting import hard_lighting_assignment

def check_stability(result):
    samples = result.get('stability_samples', [])
    if len(samples) < 10:
        raise ValueError('Insufficient post-release stability evidence')
    dimensions = result['layout_provenance']['dimensions_m']
    labels = ['block_0', 'block_1', 'block_2']
    initial = result['initial_states']
    for label in labels:
        if label != 'block_0' and result['final_states'][label]['position_m'][2] - initial[label]['position_m'][2] < 0.02:
            raise ValueError('Block was not physically stacked: ' + label)
    for sample in samples:
        for label in labels:
            s = sample[label]
            if np.linalg.norm(s['linear_velocity_m_s']) > 0.1 or np.linalg.norm(s['angular_velocity_rad_s']) > 1.0:
                raise ValueError('Stack has excessive raw contact velocity')
        for (low, high) in zip(labels, labels[1:]):
            a = np.asarray(sample[low]['position_m'])
            b = np.asarray(sample[high]['position_m'])
            if np.linalg.norm(a[:2] - b[:2]) > 0.006:
                raise ValueError('Stack XY error exceeds 6 mm')
            height = (dimensions[low][2] + dimensions[high][2]) / 2
            if abs(b[2] - a[2] - height) > 0.004:
                raise ValueError('Stack has an incorrect support height')
    stability_metrics = {}
    dt = result['physics_dt_s'] * 5
    for label in labels:
        points = np.asarray([s[label]['position_m'] for s in samples])
        quaternions = np.asarray([s[label]['quaternion_wxyz'] for s in samples])
        if not np.isfinite(points).all() or not np.isfinite(quaternions).all():
            raise ValueError('Nonfinite stability poses')
        rotations = Rotation.from_quat(np.roll(quaternions, -1, axis=1))
        speed = float(np.linalg.norm(np.diff(points, axis=0), axis=1).max() / dt)
        angular_speed = float((rotations[1:] * rotations[:-1].inv()).magnitude().max() / dt)
        angle_drift = float((rotations * rotations[0].inv()).magnitude().max())
        drift = float(np.linalg.norm(points - points[0], axis=1).max())
        if drift > 0.002:
            raise ValueError('Stack drift exceeds 2 mm')
        if speed > 0.001 or angular_speed > 0.02 or angle_drift > np.radians(1):
            raise ValueError('Stack is not settled according to consecutive measured poses')
        stability_metrics[label] = dict(max_position_drift_m=drift, max_pose_speed_m_s=speed, max_pose_angular_speed_rad_s=angular_speed, max_orientation_drift_deg=float(np.degrees(angle_drift)), max_raw_linear_velocity_m_s=max((float(np.linalg.norm(s[label]['linear_velocity_m_s'])) for s in samples)), max_raw_angular_velocity_rad_s=max((float(np.linalg.norm(s[label]['angular_velocity_rad_s'])) for s in samples)))
    return stability_metrics

def validate(directory, result=None):
    directory = Path(directory)
    result = result or _public_loads((directory / 'result.json').read_text())
    if not result.get('success') or result.get('expert_collection_skipped') or result.get('failure_reasons'):
        raise ValueError('Physical complete expert success is required')
    if result.get('official_reward') != dict(is_stacked=1.0, all_robot_back_to_origin=1.0):
        raise ValueError('Original official task reward did not pass')
    if not result.get('camera_stand', {}).get('visible'):
        raise ValueError('Official camera stand missing/invisible')
    arms = result.get('final_arm_checks', [])
    if len(arms) != 2 or {a['arm'] for a in arms} != {0, 1} or any((a['minimum_finger_opening_m'] < 0.04 or a['maximum_home_error_rad'] > 0.04 for a in arms)):
        raise ValueError('Both grippers must be open and both arms returned home')
    if result.get('dataset_split') != 'clean':
        hard = _public_loads((directory / 'hard_scene.json').read_text())
        assignment = hard_lighting_assignment(result['hard_episode_index'], result['hard_batch_seed'])
        lighting = hard['lighting_generalization']
        for key in ('episode_index', 'batch_seed', 'color_name', 'color_rgb', 'enabled'):
            if lighting[key] != assignment[key]:
                raise ValueError('Hard slot/light changed: ' + key)
        if hard.get('status') != 'applied':
            raise ValueError('Hard overlay was not applied')
    stability_metrics = check_stability(result)
    dataset = validate_dataset(directory, result, result['video_frames'], result['steps_completed'])
    return dict(passed=True, physical_stack_stable=True, dataset=dataset, stability_policy='post_contact_consecutive_pose_motion_v2', stability_metrics=stability_metrics)
