"""Independently audit saved physics states, physical lifts and final support graph."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import json, argparse
import numpy as np
from scipy.spatial.transform import Rotation
from tower_policy import LABELS, PROFILE, evaluate_structure, pose_motion_states, evaluate_stability_window, MAX_DATA_SECONDS
ROOT = Path(__file__).resolve().parents[1]

def validate(directory, result=None):
    directory = Path(directory)
    result = result or _public_loads((directory / 'result.json').read_text())
    errors = []

    def require(value, message):
        if not value:
            errors.append(message)
    require(result.get('success') is True, 'Tower task did not succeed')
    require(result.get('dataset_validation', {}).get('passed') is True, 'Shared five-camera dataset validation failed')
    require(result.get('trajectory_quality', {}).get('passed') is True, 'Measured motion audit failed')
    require(result.get('object_pose_commands_after_reset') == 0 and result.get('grasp_attachment_constraints') == 0, 'Pose/attachment shortcut used')
    dims = result.get('object_dimensions_m')
    if dims is None:
        source = ROOT / result['scene_metadata']['source_layout']
        dims = {o['id']: o['estimated_local_dimensions_m'] for o in _public_loads(source.read_text())['objects']}
    targets = {k: {'position': np.array(v['position_m']), 'rotation': np.array(v['rotation'])} for (k, v) in result.get('tower_targets', {}).items()}
    require(set(targets) == set(LABELS), 'Missing six target poses')
    rows = [_public_loads(s) for s in (directory / 'trajectory.jsonl').read_text().splitlines()]
    dt = result['physics_dt_s']
    needed = round(PROFILE['stable_window_s'] / dt)
    require(len(rows) >= needed + 1, 'Insufficient stable-window data')
    checks = []
    window = {'passed': False}
    require(bool(rows) and np.isfinite(dt) and (dt > 0) and all((isinstance(r.get('step'), int) for r in rows)) and all((b['step'] > a['step'] for (a, b) in zip(rows, rows[1:]))), 'Saved trajectory has invalid or non-increasing timestamps')
    if set(targets) == set(LABELS):
        snapshots = []
        for row in rows[-needed - 1:]:
            states = {}
            for label in LABELS:
                o = row['objects'][label]
                states[label] = {'position': o['position_m'], 'rotation': Rotation.from_quat(np.roll(o['quaternion_wxyz'], -1)).as_matrix(), 'linear_velocity': o['linear_velocity_m_s'], 'angular_velocity': o['angular_velocity_rad_s']}
            if snapshots:
                measured = pose_motion_states(states, snapshots[-1], dt)
                checks.append(evaluate_structure(measured, dims, targets=targets))
            snapshots.append(states)
        window = evaluate_stability_window(snapshots[-needed:])
        require(window['passed'], 'Saved stable window exceeds position/orientation excursion limits')
        require(len(checks) == needed and all((c['success'] for c in checks)), 'Saved final window is not a stable supported human tower')
    for label in LABELS:
        trial = [i for (i, r) in enumerate(rows) if any((a['held_object'] == label and a['phase'] == 'trial_lift' for a in r['robots']))]
        if not trial:
            require(False, 'No physical trial lift recorded for ' + label)
            continue
        start = max(0, trial[0] - 1)
        end = trial[-1]
        rise = rows[end]['objects'][label]['position_m'][2] - rows[start]['objects'][label]['position_m'][2]
        require(rise >= 0.012, 'Insufficient measured physical rise for ' + label)
    for arm in (0, 1):
        initial = rows[0]['robots'][arm]
        final = rows[-1]['robots'][arm]
        indices = [final['joint_names'].index(f'joint{i}') for i in range(1, 7)]
        error = max((abs(final['positions'][i] - initial['positions'][i]) for i in indices))
        require(error < 0.02, 'Saved final joints are not at the initial home pose')
        grip = [final['joint_names'].index('joint7'), final['joint_names'].index('joint8')]
        require(min((final['positions'][i] for i in grip)) > 0.04, 'Saved final fingers did not actually open')
    homes = [e for e in result.get('events', []) if e['phase'] == 'return_to_origin']
    release = [e for e in result.get('events', []) if e['phase'].startswith('release') and e.get('target') == 'top']
    require(len(homes) == 2 and {e['arm'] for e in homes} == {0, 1}, 'Expected exactly one final home per arm')
    require(bool(release) and bool(homes) and (min((e['step'] for e in homes)) > max((e['step'] for e in release))), 'Home occurred before all six placements')
    report = {'passed': not errors, 'errors': errors, 'stable_physics_samples_checked': len(checks), 'all_six_lifts_checked': True, 'support_graph': '2+2+1+1', 'saved_trajectory_recomputed': True, 'stability_velocity_source': 'finite differences of saved world poses at physics frequency; raw SDK velocities preserved', 'stability_window': window, 'final_structure': checks[-1] if checks else None}
    (directory / 'episode_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    a = p.parse_args()
    r = validate(a.directory)
    print(json.dumps(r, indent=2))
    raise SystemExit(0 if r['passed'] else 1)
