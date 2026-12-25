"""Audit completed ICL025 sessions against their source videos and saved data."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import imageio.v2 as imageio

from mp4_writer import MP4Reader, audit_motion

from shared_runtime.five_camera_dataset import validate_dataset
from scene import (ASSET_REVISION, BASE_OPACITY, COLLECTION_REVISION, FILL_MAX, FILL_MIN, FOOT_OPACITY,
                   MARK_HALF_WIDTH, RIM_OPACITY, ROOT,
                   SHELL_OPACITY, TARGET_LEVEL, VESSELS, VESSEL_SHADER, VISUAL_SEGMENTS, make_layout, write_json)

RENDER_AUDIT = ROOT.parent / 'ICL016_unscrew_bottle_cap' / 'validate_render.py'


def read(path):
    return json.loads(path.read_text())


def audit_episode(directory, source, *, inspect_payload=True):
    episode = read(directory / 'episode.json')
    profile = source.get('profile', 'clean')
    if (episode['status'] != 'validated' or episode['profile'] != profile
            or episode['human']['session_id'] != source['session_id']
            or episode['human']['preview_video_id'] != source['preview_video_id']
            or episode['seed'] != source['seed'] or episode['amount_rule'] != source['amount_rule']):
        raise ValueError(f'{directory}: episode provenance mismatch')
    if (episode.get('collection_revision') != COLLECTION_REVISION
            or str(episode.get('renderer', {}).get('rendermode')).casefold() != 'raytracedlighting'
            or episode.get('renderer', {}).get('vessel_shader') != VESSEL_SHADER
            or episode['renderer'].get('fractional_cutout_opacity') is not True
            or set(episode.get('renderer', {}).get('vessel_walls', {})) != {'bottle', 'cup'}
            or len(episode.get('renderer', {}).get('gripper_materials', {})) != 6
            or 'assets/materials/ICL025_Red_Opaque.mdl' not in episode.get('asset_sha256', {})):
        raise ValueError(f'{directory}: obsolete visual or motion revision')
    walls = episode['renderer']['vessel_walls']
    pink = walls['bottle']
    if (pink['shader'] != 'UsdPreviewSurface' or pink['opacity'] != 1.
            or pink['has_black_mark'] or not pink['base_and_inner_wall']):
        raise ValueError(f'{directory}: missing the matte pink source cup')
    if not all(any(f'icl025_{name}_{ASSET_REVISION}/' in asset for asset in episode['asset_sha256'])
               for name in ('bottle', 'cup')):
        raise ValueError(f'{directory}: obsolete cup geometries')
    target = walls['cup']
    if (target['black_mark_edge_heights_m'] != [round(TARGET_LEVEL - MARK_HALF_WIDTH, 6),
                                               round(TARGET_LEVEL + MARK_HALF_WIDTH, 6)]
            or max(target['black_mark_diffuse']) > .035):
        raise ValueError(f'{directory}: the target scale is not the black stopping band')
    expected = {'ShellMesh': (SHELL_OPACITY, VISUAL_SEGMENTS * (len(VESSELS['cup']['rings'])-1)),
                'RimVisual': (RIM_OPACITY, VISUAL_SEGMENTS * 4),
                'BottomVisual': (FOOT_OPACITY, VISUAL_SEGMENTS * 2),
                'BottomGlass': (BASE_OPACITY, VISUAL_SEGMENTS + 2)}
    parts = target['parts']
    if set(parts) != set(expected):
        raise ValueError(f'{directory}: incomplete small clear cup')
    for part, (opacity, faces) in expected.items():
        actual = parts[part]
        shader = 'UsdPreviewSurface' if part in ('RimVisual', 'BottomVisual') else 'OmniPBR'
        if (actual['shader'] != shader or abs(actual['opacity'] - opacity) > .00001
                or actual['face_count'] != faces):
            raise ValueError(f'{directory}: the small cup has an incorrect clear {part}')
    evidence = episode.get('dual_pour_samples', ())
    baseline = episode['initial']
    if (not evidence or evidence[-1]['target_particles'] < 100
            or not episode['amount_checks'].get('both_grasped_above_table_during_transfer')
            or any(set(sample['arms']) != {'bottle', 'cup'}
                   or len(set(sample['arms'].values())) != 2
                   or sample['vessel_base_z_m']['cup'] <= baseline['cup_xyz_m'][2] + .058
                   or sample['vessel_base_z_m']['bottle'] <= baseline['bottle_xyz_m'][2] + .038
                   for sample in evidence)):
        raise ValueError(f'{directory}: missing physical two-arm airborne transfer evidence')
    for asset, digest in episode['asset_sha256'].items():
        if hashlib.sha256((ROOT / asset).read_bytes()).hexdigest() != digest:
            raise ValueError(f'{directory}: asset hash mismatch at {asset}')
    source_layout = directory / 'source_layout.json'
    if (hashlib.sha256(source_layout.read_bytes()).hexdigest() != episode['source_layout_sha256']
            or read(source_layout) != episode['layout']
            or read(directory / 'seed.json') != {'seed': source['seed'], 'profile': profile}):
        raise ValueError(f'{directory}: replay layout or seed mismatch')
    hard = {}
    if profile == 'hard':
        from hard_profile import audit_hard
        expected = make_layout(source, source_shift=episode['source_shift_xy_m'], cup_shift=episode['cup_shift_xy_m'],
                               rule=source['amount_rule'])['layout']
        if read(source_layout) != json.loads(json.dumps(expected)):
            raise ValueError(f'{directory}: saved cup poses differ from the reviewed source positions and offsets')
        hard = {'hard_scene': audit_hard(directory, episode, source)}
    if 'recapture_source' in episode:
        command_path = ROOT / episode['recapture_source'] / 'trajectory.jsonl'
        if (not command_path.is_relative_to(ROOT)
                or hashlib.sha256(command_path.read_bytes()).hexdigest() != episode.get('recaptured_command_sha256')
                or not all(episode['recapture_physics_checks'].values())):
            raise ValueError(f'{directory}: recaptured command or fresh physics validation mismatch')
    final = episode['final_fluid']
    if (not episode['amount_checks'].get('at_black_mark') or not all(episode['amount_checks'].values())
            or final['outside_count'] / final['particle_total'] > .020
            or not FILL_MIN <= final['cup_level_m'] <= FILL_MAX
            or final['source_count'] / final['particle_total'] < .10):
        raise ValueError(f'{directory}: target-level success contract failed')
    validation = episode['dataset_validation']
    if validation['passed'] is not True or validation['camera_count'] != 5:
        raise ValueError(f'{directory}: missing passed camera validation')
    render_check = None
    if inspect_payload:
        frame_index = [json.loads(line) for line in (directory / 'video_frames.jsonl').read_text().splitlines()]
        with patch.object(imageio, 'get_reader', MP4Reader):
            validation = validate_dataset(directory, episode, len(frame_index), episode['steps_completed'])
        active_arms = {phase['arm'] for phase in episode['phase_report'] if phase['name'].startswith('lift_')}
        cameras = dict(episode['camera_videos'])
        for arm, name in enumerate(('cam_left_wrist', 'cam_right_wrist')):
            if arm not in active_arms:
                cameras.pop(name)
        motion_intervals = runpy.run_path(str(RENDER_AUDIT))['motion_intervals']
        pouring_steps = [sample['step'] for sample in evidence if sample['target_particles'] > 100]
        red_frames = [row['frame'] for row in frame_index if row['frame'] % 5 == 0
                      and min(pouring_steps) <= row['step'] <= max(pouring_steps)]
        if not red_frames:
            raise ValueError(f'{directory}: no video frames match the measured liquid transfer')
        render_check = audit_motion(directory, cameras, motion_intervals(directory), red_frames=red_frames)
        if profile == 'hard':
            from hard_profile import audit_red_target
            render_check['red_liquid_in_target_cup'] = audit_red_target(directory, episode, MP4Reader)
    return {**hard, 'session_id': source['session_id'], 'preview_video_id': source['preview_video_id'],
            'seed': source['seed'], 'cup_level_m': final['cup_level_m'],
            'target_particles': final['target_count'], 'spill_particles': final['outside_count'],
            'source_layout_sha256': episode['source_layout_sha256'],
            'source_shift_xy_m': episode['source_shift_xy_m'], 'cup_shift_xy_m': episode['cup_shift_xy_m'],
            'verified': validation['passed'], 'motion_render_check': render_check,
            'arms_at_pour': evidence[-1]['arms'],
            'peak_joint_speed_rad_s': max(p['peak_joint_speed_rad_s'] for p in episode['phase_report'])}


def audit_collection(path):
    profile = 'hard' if path.name == 'hard_collection' else 'clean'
    name = 'human_hard_layouts.json' if profile == 'hard' else 'human_layouts.json'
    expected = read(ROOT / 'layouts' / name)
    outputs = path / 'episodes'
    rows = []
    pending = []
    checkpoint_file = path / 'payload_audit_progress.json'
    checkpoint = read(checkpoint_file) if checkpoint_file.is_file() else {}
    for source in expected:
        directory = outputs / source['session_id']
        if directory.is_dir():
            rejection = None
            try:
                inventory = {item.name: [item.stat().st_size, item.stat().st_mtime_ns]
                             for item in directory.iterdir() if item.is_file()}
                cached = checkpoint.get(source['session_id'])
                if cached and cached['version'] == 2 and cached['inventory'] == inventory:
                    rows.append(cached['evidence'])
                else:
                    verification = audit_episode(directory, source)
                    checkpoint[source['session_id']] = {'version': 2, 'inventory': inventory,
                                                        'evidence': verification}
                    write_json(checkpoint_file, checkpoint)
                    rows.append(verification)
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                rejection = str(exc)
            if rejection:
                pending.append({'session_id': source['session_id'], 'error': rejection})
        else:
            pending.append({'session_id': source['session_id'], 'error': 'missing'})
    unique = len({row['preview_video_id'] for row in rows}) == len(rows)
    result = {'passed': not pending and unique and len(rows) == 75,
              'accepted': len(rows), 'unique_human_videos': unique, 'pending': pending, 'episodes': rows}
    if profile == 'hard':
        from collections import Counter
        for field in ('split', 'light', 'table_family', 'clutter_count'):
            result[field + '_counts'] = dict(Counter(row['hard_scene'][field] for row in rows))
        result['passed'] = (result['passed'] and result['split_counts'] == {'train': 50, 'eval': 25}
                            and result['light_counts'] == {'native': 37, 'red': 13, 'green': 13, 'blue': 12})
    write_json(path / 'delivery_audit.json', result)
    print(f'[ICL025] independently validated {len(rows)}/75')
    return result['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, default=ROOT / 'clean_collection')
    args = parser.parse_args()
    raise SystemExit(0 if audit_collection(args.collection.resolve()) else 1)
