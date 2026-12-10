#!/usr/bin/env python3
"""Independently check full-rate actual traces and generate evidence plots."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT/'runs'):
        raise ValueError('Analysis output must stay under stage 2')
    result = json.loads((run/'result.json').read_text())
    segments = json.loads((run/'segments.json').read_text())
    mapping = json.loads((run/'joint_mapping.json').read_text())
    config = result['limits']
    data = np.load(run/'trajectory_250hz.npz')
    if not len(data['time_s']):
        raise RuntimeError('No physical trajectory to analyze')
    t = data['time_s'].astype(float)
    q, v, acc, targets = [data[key].astype(float) for key in ('q_actual', 'qd_actual', 'qdd_actual', 'q_target')]
    errors = data['tcp_error'].astype(float)
    pose, target_pose = data['tcp_actual'].astype(float), data['tcp_target'].astype(float)
    independent_position = np.linalg.norm(pose[..., :3]-target_pose[..., :3], axis=-1)
    actual_quat = pose[..., 3:]/np.linalg.norm(pose[..., 3:], axis=-1, keepdims=True)
    target_quat = target_pose[..., 3:]/np.linalg.norm(target_pose[..., 3:], axis=-1, keepdims=True)
    independent_angle = 2*np.arccos(np.clip(np.abs(np.sum(actual_quat*target_quat, axis=-1)), 0., 1.))
    # Saved pose arrays are float32; tolerate only their small serialization
    # quantization error, not an endpoint acceptance change.
    assert np.max(np.abs(independent_position-errors[..., 0])) < 1e-6
    assert np.max(np.abs(independent_angle-errors[..., 1])) < 1e-5
    all_finite = all(np.isfinite(data[k]).all() for k in data.files)
    checks = {'all_saved_arrays_finite': bool(all_finite),
              'execution_state_writes_zero': result['execution_state_writes'] == 0,
              'x5_registry_unchanged': result['global_x5_registries_unchanged'],
              'history_samples_match_physics_steps': len(t) == result['physics_steps'],
              'sample_count': len(t), 'groups': {}}
    endpoint_checks = []
    for segment in segments:
        selected = np.flatnonzero(data['segment_id'] == segment['id'])
        if not len(selected):
            endpoint_checks.append({'id': segment['id'], 'passed': False, 'reason': 'missing actual samples'})
            continue
        side_index = ('left', 'right').index(segment['side'])
        tail = selected[-round(.25/config['dt']):]
        pos = float(np.max(independent_position[tail, side_index]))
        angle = float(np.max(independent_angle[tail, side_index]))
        passed = bool(pos <= config['acceptance']['tcp_position_error_m'] and
                      angle <= config['acceptance']['tcp_orientation_error_rad'] and
                      segment.get('status') == 'passed' and
                      len(selected) == segment.get('end_step', -1)-segment['start_step'])
        endpoint_checks.append({'id': segment['id'], 'name': segment['name'], 'passed': passed,
                               'steady_max_position_m_from_saved_poses': pos,
                               'steady_max_orientation_rad_from_saved_poses': angle,
                               'steady_max_joint_speed_rad_s': float(np.max(np.abs(v[tail, side_index])))})
    checks['all_endpoints_independently_passed'] = bool(endpoint_checks and all(x['passed'] for x in endpoint_checks))
    expected_ik = 2*((7*config['repeat_cycles'] if result['suite'] == 'full' else 2)+1)
    expected_segments = 2*((14*config['repeat_cycles'] if result['suite'] == 'full' else 4)+7)
    checks['all_planned_targets_executed'] = result.get('ik_total') == expected_ik and len(segments) == expected_segments
    (run/'independent_endpoint_checks.json').write_text(json.dumps(endpoint_checks, indent=2)+'\n')
    joint_rows = []
    for i, side in enumerate(('left', 'right')):
        checks['groups'][side] = {}
        limits = np.asarray(mapping[side]['position_limits_rad'])
        no_violation = bool(np.all(q[:, i] >= limits[:, 0]-config['acceptance']['joint_limit_violation_rad']) and
                            np.all(q[:, i] <= limits[:, 1]+config['acceptance']['joint_limit_violation_rad']))
        checks['groups'][side]['positions_legal'] = no_violation
        for group, key in [('arm', 'arm_indices'), ('hand', 'hand_indices')]:
            ids = mapping[side][key]
            maxv = float(np.max(np.abs(v[:, i, ids])))
            maxa = float(np.max(np.abs(acc[:, i, ids])))
            maxrate = float(np.max(np.abs(data['qd_target_fd'][:, i, ids])))
            maxca = float(np.max(np.abs(data['qdd_target_fd'][:, i, ids])))
            budget = config[group]
            checks['groups'][side][group] = {'max_actual_velocity_rad_s': maxv, 'max_actual_acceleration_rad_s2': maxa,
                'max_target_rate_rad_s': maxrate, 'max_target_acceleration_rad_s2': maxca,
                'velocity_within_limit': maxv <= budget['velocity_limit_rad_s']+1e-6,
                'acceleration_within_limit': maxa <= budget['acceleration_limit_rad_s2']+1e-5,
                'target_rate_within_limit': maxrate <= budget['target_rate_limit_rad_s']+1e-6,
                'target_acceleration_within_limit': maxca <= budget['acceleration_limit_rad_s2']+1e-5}
        for canonical, index in zip(mapping[side]['canonical_names'], mapping[side]['canonical_to_physics_indices']):
            joint_rows.append({'side': side, 'joint': canonical, 'physics_index': index,
                'actual_min_rad': float(np.min(q[:, i, index])), 'actual_max_rad': float(np.max(q[:, i, index])),
                'lower_limit_rad': limits[index, 0], 'upper_limit_rad': limits[index, 1],
                'max_velocity_rad_s': float(np.max(np.abs(v[:, i, index]))),
                'max_acceleration_rad_s2': float(np.max(np.abs(acc[:, i, index]))),
                'max_target_rate_rad_s': float(np.max(np.abs(data['qd_target_fd'][:, i, index]))),
                'maximum_target_tracking_error_rad': float(np.max(np.abs(q[:, i, index]-targets[:, i, index])))})
    def all_boolean_checks(d):
        return all(all_boolean_checks(x) if isinstance(x, dict) else x if isinstance(x, bool) else True for x in d.values())
    checks['all_safety_checks_passed'] = all_boolean_checks(checks)
    endpoints = [s for s in segments if s.get('status') == 'passed']
    checks['endpoint_statistics'] = {side: {'segments': sum(s['side'] == side for s in endpoints),
        'max_steady_position_error_m': max((s['steady_max_position_error_m'] for s in endpoints if s['side'] == side), default=None),
        'max_steady_orientation_error_deg': max((float(np.rad2deg(s['steady_max_orientation_error_rad'])) for s in endpoints if s['side'] == side), default=None),
        'max_final_joint_error_rad': max((s['final_joint_error_rad'] for s in endpoints if s['side'] == side), default=None)} for side in ('left', 'right')}
    (run/'independent_analysis.json').write_text(json.dumps(checks, indent=2)+'\n')
    with (run/'per_joint_statistics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(joint_rows[0]))
        writer.writeheader(); writer.writerows(joint_rows)
    columns = ['id', 'name', 'side', 'kind', 'status', 'start_time_s', 'end_time_s', 'final_position_error_m',
               'final_orientation_error_rad', 'steady_max_position_error_m', 'steady_max_orientation_error_rad',
               'max_transient_position_error_m', 'max_transient_orientation_error_rad', 'final_joint_error_rad']
    with (run/'per_segment_statistics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader(); writer.writerows(segments)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for i, side in enumerate(('left', 'right')):
        axes[0].plot(t, errors[:, i, 0]*1000, label=side, linewidth=.9)
        axes[1].plot(t, np.rad2deg(errors[:, i, 1]), label=side, linewidth=.9)
    axes[0].axhline(5, color='crimson', linestyle='--', label='steady acceptance 5 mm')
    axes[1].axhline(5, color='crimson', linestyle='--', label='steady acceptance 5 deg')
    axes[0].set_ylabel('TCP error to final goal (mm)')
    axes[1].set_ylabel('TCP orientation error (deg)'); axes[1].set_xlabel('Simulated time (s)')
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(loc='upper right')
    fig.suptitle('Actual PhysX palm tracking; transient motion errors are included')
    fig.tight_layout(); fig.savefig(run/'tcp_error_curves.png', dpi=140); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for col, group in enumerate(('arm', 'hand')):
        for i, side in enumerate(('left', 'right')):
            ids = mapping[side][f'{group}_indices']
            axes[0, col].plot(t, np.max(np.abs(v[:, i, ids]), axis=1), label=side, linewidth=.8)
            axes[1, col].plot(t, np.max(np.abs(acc[:, i, ids]), axis=1), label=side, linewidth=.8)
        axes[0, col].axhline(config[group]['velocity_limit_rad_s'], color='crimson', linestyle='--', label='measured-state limit')
        axes[1, col].axhline(config[group]['acceleration_limit_rad_s2'], color='crimson', linestyle='--')
        axes[0, col].set_title(group); axes[0, col].set_ylabel('Max |dq| (rad/s)')
        axes[1, col].set_ylabel('Max |ddq| (rad/s²)'); axes[1, col].set_xlabel('Simulated time (s)')
        axes[0, col].legend()
    for ax in axes.flat: ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(run/'joint_dynamics.png', dpi=140); plt.close(fig)

    for group, rows in [('arm', 7), ('hand', 5)]:
        fig, axes = plt.subplots(rows, 2, figsize=(15, rows*2.0), sharex=True)
        for col, side in enumerate(('left', 'right')):
            ids = mapping[side][f'{group}_indices']
            if group == 'arm':
                for j, index in enumerate(ids):
                    ax = axes[j, col]
                    ax.plot(t, q[:, col, index], label='actual', linewidth=.8)
                    ax.plot(t, targets[:, col, index], '--', label='target', linewidth=.7, alpha=.7)
                    ax.set_ylabel(f'joint{j+1} (rad)')
            else:
                for finger in range(5):
                    ax = axes[finger, col]
                    for j in range(4):
                        index = ids[4*finger+j]
                        line, = ax.plot(t, q[:, col, index], label=f'joint{j+1}', linewidth=.8)
                        ax.plot(t, targets[:, col, index], '--', color=line.get_color(), alpha=.45, linewidth=.7)
                    ax.set_ylabel(f'finger{finger+1} (rad)')
                    ax.legend(ncol=4, fontsize=7, loc='upper left')
            axes[0, col].set_title(f'{side} {group}: actual (solid) / target (dashed)')
            axes[-1, col].set_xlabel('Simulated time (s)')
        for ax in axes.flat: ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(run/f'{group}_joint_trajectories.png', dpi=130); plt.close(fig)

    if endpoints:
        fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
        for side, marker in [('left', 'o'), ('right', 'x')]:
            ss = [s for s in endpoints if s['side'] == side]
            axes[0].scatter([s['id'] for s in ss], [s['steady_max_position_error_m']*1000 for s in ss], label=side, marker=marker, s=18)
            axes[1].scatter([s['id'] for s in ss], [np.rad2deg(s['steady_max_orientation_error_rad']) for s in ss], label=side, marker=marker, s=18)
        axes[0].axhline(5, color='crimson', linestyle='--'); axes[1].axhline(5, color='crimson', linestyle='--')
        axes[0].set_ylabel('Steady max TCP error (mm)'); axes[1].set_ylabel('Steady max angle error (deg)')
        axes[1].set_xlabel('Segment ID (see per_segment_statistics.csv)')
        for ax in axes: ax.grid(alpha=.2); ax.legend()
        fig.tight_layout(); fig.savefig(run/'steady_tcp_errors.png', dpi=140); plt.close(fig)
    print(json.dumps(checks, indent=2))
    if result['success'] and not checks['all_safety_checks_passed']:
        raise SystemExit('Independent trajectory validation failed')


if __name__ == '__main__':
    main()
