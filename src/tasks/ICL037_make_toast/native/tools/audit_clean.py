"""Verify the collected final files, task stages, motion and layout coverage."""
import argparse
from collections import Counter
import hashlib
import json
import math
import statistics

from collect import DATASET, FAMILIES, REPORTS, ROOT, inspect, layout_spread, read, save
from revision import DATASET_REVISION


TARGETS = {'bread_0', 'bread_3'}
CAMERAS = {'cam_head', 'cam_left_wrist', 'cam_right_wrist', 'cam_left_front', 'cam_right_front'}


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def check_episode(row, asset_hash):
    episode_id = row.get('episode_id', f"episode_{row['seed']:06d}")
    directory = DATASET / episode_id
    result = read(directory / 'result.json')
    layout = read(directory / 'layout.json')
    layout_sha = hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if layout_sha != row['layout_sha256'] or layout_sha != result['layout_sha256']:
        raise ValueError(f'{episode_id}: inconsistent replay layout')
    if (result['dataset_revision'] != DATASET_REVISION or result['toaster_variant'] != 2
            or result['toaster_appearance']['package_sha256'] != asset_hash
            or not result['success'] or not result['complete_task'] or not result['replay']
            or not result['replayed_start_confirmed'] or result['replay_deviation_m'] > .025):
        raise ValueError(f'{episode_id}: revised asset or verified replay evidence is incomplete')
    events = result['events']
    for stage in ('slot_confirmed', 'slot_cleared', 'plated'):
        labels = [item['label'] for item in events if item['stage'] == stage]
        if len(labels) != 2 or set(labels) != TARGETS:
            raise ValueError(f'{episode_id}: {stage} did not verify both slices')
    phases = [event['stage'] for event in events]
    if not phases.index('start_confirmed') < phases.index('toast_cycle_complete') < phases.index('slot_cleared'):
        raise ValueError(f'{episode_id}: toaster cycle and extraction are out of order')

    media = result['dataset_validation']
    duration = row['motion_duration_s']
    frames = math.floor(duration * 30 + 1e-8) + 1
    samples = round(duration / result['physics_dt_s']) + 1
    if (not media['passed'] or media['physics_samples'] != samples
            or media['video_frames'] != dict.fromkeys(CAMERAS, frames)
            or media['depth_rows'] != dict.fromkeys(CAMERAS, frames)
            or media['depth_total_rows'] != frames * len(CAMERAS)
            or any(count != samples for count in media['trajectory_rows'].values())):
        raise ValueError(f'{episode_id}: RGB, depth or trajectory timestamps are incomplete')
    if row['maximum_segment_excursion_rad'] > math.pi + .025:
        raise ValueError(f'{episode_id}: excessive joint rotation')
    for name, digest in row['sha256'].items():
        if sha256(directory / name) != digest:
            raise ValueError(f'{episode_id}: content hash differs for {name}')
    return frames, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', action='store_true', help='Check accepted episodes during an active run')
    args = parser.parse_args()
    rows = inspect()
    counts = Counter(row['family'] for row in rows)
    if not args.checkpoint:
        manifest = read(DATASET / 'manifest.json')
        if (len(rows) != 75 or counts != {family: 15 for family in FAMILIES}
                or manifest['validated'] != 75 or manifest['dataset_revision'] != DATASET_REVISION
                or manifest['episodes'] != sorted(rows, key=lambda row: row['seed'])):
            raise ValueError('The final manifest must contain the 75 verified episodes across five layouts')

    asset = ROOT / 'runtime/Assets/Object/RoboDojo/Articulation/toaster/00002/object.usdz'
    asset_hash = sha256(asset)
    frame_counts = []
    sample_counts = []
    for row in rows:
        frames, samples = check_episode(row, asset_hash)
        frame_counts.append(frames)
        sample_counts.append(samples)

    archived = [read(path) for path in (ROOT / 'datasets/archive_final_clean').glob('episode_*/result.json')]
    baseline = statistics.median(item['events'][-1]['step'] * item['physics_dt_s'] for item in archived)
    durations = [item['motion_duration_s'] for item in rows]
    median = statistics.median(durations)
    proof = {
        'dataset_revision': DATASET_REVISION, 'validated': len(rows), 'counts': dict(counts),
        'all_accepted_file_hashes_verified': True, 'toaster_package_sha256': asset_hash,
        'motion_seconds': {'min': min(durations), 'median': median, 'max': max(durations)},
        'old_motion_median_seconds': baseline, 'old_episodes': len(archived),
        'motion_median_reduction_pct': round(100 * (1 - median / baseline), 2),
        'max_segment_rotation_deg': math.degrees(max(row['maximum_segment_excursion_rad'] for row in rows)),
        'max_replay_deviation_m': max(row['replay_deviation_m'] for row in rows),
        'rgb_frames_all_cameras': 5 * sum(frame_counts), 'depth_frames_all_cameras': 5 * sum(frame_counts),
        'physics_samples_per_track': sum(sample_counts), 'layout_spread': layout_spread(rows),
    }
    save(REPORTS / ('audit_checkpoint.json' if args.checkpoint else 'audit_final.json'), proof)
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
