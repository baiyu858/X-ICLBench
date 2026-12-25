"""Independently check recorded episodes against the human layouts."""
import argparse
from datetime import datetime
from hashlib import sha256
from math import hypot
import os
from pathlib import Path
from unittest.mock import patch

from collect_clean import ROOT, collection_dir, read, validation, write
from scene_layout import authored_scene
from shared_runtime.five_camera_dataset import validate_dataset


def audit_episode(directory, record, profile='clean', handleless=False):
    evidence = {}
    completion = validation(directory, record, profile, handleless, evidence=evidence)
    episode = read(directory / 'episode.json')
    settings = episode['motion_settings']
    layout_keys = ('rim_bowl', 'cup_source', 'grasp_tab', 'target_shift_x',
                   'target_shift_y', 'source_shift_x', 'source_shift_y', 'source_yaw')
    if profile == 'hard':
        layout_keys += ('hard_layout_scale',)
    scene = authored_scene(record['session_id'], hard=profile == 'hard',
                           **{key: settings[key] for key in layout_keys if key in settings})
    scene_keys = ['native_layout', 'target_shift_xy_m',
                  'human_layouts_sha256', 'asset_sha256']
    if 'source_shift_xy_m' in episode:
        scene_keys.append('source_shift_xy_m')
    for key in scene_keys:
        if episode[key] != scene[key]:
            raise ValueError(f'Recorded {key} differs from the reconstructed scene')
    if not handleless and hypot(*episode['target_shift_xy_m']) > .020001:
        raise ValueError('Target shift exceeds the allowed reachability adjustment')
    if profile == 'hard':
        plan = read(directory / 'hard_scene.json')
        if handleless:
            from hard_profile import validate_hard_profile

            validate_hard_profile(episode, plan, record)
        if (plan != episode['hard_scene']
                or plan['placement']['tabletop_z'] is None
                or plan['applied_table']['physics_modified'] is not False):
            raise ValueError('Hard scene metadata differs or tabletop physics changed')
        layer = directory / plan['overrides_file']
        if sha256(layer.read_bytes()).hexdigest() != plan['overrides_sha256']:
            raise ValueError('Hard USD override failed checksum verification')
        if handleless:
            catalog = directory / plan['catalog']['snapshot_file']
            if sha256(catalog.read_bytes()).hexdigest() != plan['catalog']['sha256']:
                raise ValueError('Hard distractor catalog failed checksum verification')
        texture = plan['table']['texture_file']
        if handleless and texture and (
                f'@./{texture}@' not in layer.read_text()
                or sha256((directory / texture).read_bytes()).hexdigest()
                != plan['applied_table']['texture_sha256']):
            raise ValueError('Hard tabletop texture failed portability or checksum verification')
    video_durations = {}
    if os.environ.get('ICL007_EXECUTION_PROFILE') == 'fast30':
        import imageio.v2 as imageio
        from mp4_writer import MP4Reader, load_av

        av = load_av()
        for metadata in episode['camera_videos'].values():
            filename = metadata['file']
            with av.open(str(directory / filename), 'r') as container:
                stream, = container.streams.video
                if stream.duration is None or stream.average_rate != 30:
                    raise ValueError(f'{filename}: invalid duration or frame rate')
                duration = stream.duration * stream.time_base
                if duration > 30 or duration * 30 != metadata['frames']:
                    raise ValueError(f'{filename}: encoded duration differs from the accepted timeline')
                video_durations[filename] = float(duration)
        with patch.object(imageio, 'get_reader', MP4Reader):
            result = validate_dataset(directory, episode, episode['rgb_frames'],
                                      episode['dataset_validation']['physics_samples'] - 1)
    else:
        result = validate_dataset(directory, episode, episode['rgb_frames'],
                                  episode['dataset_validation']['physics_samples'] - 1)
    return dict(session=record['session_id'], seed=record['seed'], completion=completion,
                shift=episode['target_shift_xy_m'], source_shift=episode.get('source_shift_xy_m', [0., 0.]),
                source_yaw=scene['source_yaw_deg'],
                video_durations_s=video_durations, **evidence, **result)


def main(profile='clean', handleless=False):
    reference = 'human_hard_layouts.json' if profile == 'hard' else 'human_layouts.json'
    run_dir = collection_dir(profile, handleless)
    records = {record['session_id']: record
               for record in read(ROOT / 'layouts' / reference)['records']}
    indices = set(range(76)) - {68} if profile == 'hard' else range(75)
    if set(records) != {f'session_{i:03d}' for i in indices}:
        raise ValueError('Human layout index does not match the 75 expected sessions')
    entries = sorted((run_dir / 'episodes').iterdir())
    episodes = []
    for directory in entries:
        try:
            if not directory.resolve().is_relative_to(ROOT):
                raise ValueError('Episode directory is outside the task workspace')
            episodes.append(audit_episode(directory, records[directory.name], profile, handleless))
        except (KeyError, ValueError, OSError) as error:
            print(f'{directory.name}: {error}', flush=True)
            episodes.append(dict(session=directory.name, passed=False, error=str(error)))
        else:
            print(f'{directory.name}: passed', flush=True)
    passed = sum(row['passed'] for row in episodes)
    write(run_dir / 'delivery_audit.json', dict(
        audited_at=datetime.now().astimezone().isoformat(), snapshot_count=len(entries),
        passed=passed, episodes=episodes))
    print(f'{passed}/{len(entries)} audited episodes passed', flush=True)
    return passed == len(entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('clean', 'hard'), default='clean')
    parser.add_argument('--handleless', action='store_true')
    args = parser.parse_args()
    raise SystemExit(0 if main(args.profile, args.handleless) else 1)
