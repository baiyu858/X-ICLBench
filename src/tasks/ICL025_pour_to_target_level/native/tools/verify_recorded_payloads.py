"""Decode delivered media and compare trajectory exports with recorded states."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

import audit
from mp4_writer import MP4Reader
from scene import ROOT, make_layout, write_json


TRACKS = (
    ('joint.parquet', 'positions', 8),
    ('ee_pose.parquet', 'ee_pose_world_xyz_wxyz', 7),
    ('ee_delta.parquet', 'ee_delta_world_xyz_rotvec', 6),
)


class CheckedMP4Reader(MP4Reader):
    def __iter__(self):
        context = self.stream.codec_context
        if context.name != 'h264':
            raise ValueError('Camera stream is not H.264')
        context.options = {**context.options, 'err_detect': 'explode'}
        for index, frame in enumerate(super().__iter__()):
            if (frame.is_corrupt or frame.pts is None or frame.time_base is None
                    or frame.pts * frame.time_base != Fraction(index, 30)):
                raise ValueError(f'Invalid decoded video frame or presentation timestamp at {index}')
            yield frame


def verify_episode(directory, source):
    evidence = audit.audit_episode(directory, source, inspect_payload=True)
    episode = audit.read(directory / 'episode.json')
    expected_layout = make_layout(
        source, source_shift=episode['source_shift_xy_m'], cup_shift=episode['cup_shift_xy_m'],
        rule=source['amount_rule'],
    )['layout']
    if audit.read(directory / 'source_layout.json') != json.loads(json.dumps(expected_layout)):
        raise ValueError('Saved layout differs from the human reference and recorded offsets')
    states = [json.loads(line) for line in (directory / 'trajectory.jsonl').read_text().splitlines()]
    if [row['step'] for row in states] != list(range(episode['steps_completed'] + 1)):
        raise ValueError('Recorded physics steps are missing or out of order')
    robots = []
    for row in states:
        by_arm = {robot['arm']: robot for robot in row['robots']}
        if len(row['robots']) != 2 or set(by_arm) != {'left', 'right'}:
            raise ValueError('Recorded state lacks one of the two arms')
        robots.append(by_arm)
    timeline = np.asarray([row['time_s'] for row in states])
    for filename, field, width in TRACKS:
        table = pq.read_table(directory / filename, use_threads=False)
        if not np.array_equal(table['timestamp'].to_numpy(), timeline):
            raise ValueError(f'{filename}: timestamps differ from the recorded state')
        for arm in ('left', 'right'):
            recorded = np.asarray([by_arm[arm][field] for by_arm in robots])
            exported = np.column_stack([table[f'{arm}_{column}'].to_numpy() for column in range(width)])
            if not np.array_equal(recorded, exported):
                raise ValueError(f'{filename}: {arm} values differ from the recorded state')
    frames = next(iter(episode['camera_videos'].values()))['frames']
    return {
        **evidence,
        'frames_per_camera': frames,
        'depth_rows': frames * 5,
        'rows_per_trajectory': len(states),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--accepted-only', action='store_true',
                        help='Validate the Hard episodes already present and retain the verified payload evidence')
    args = parser.parse_args()
    if args.accepted_only and not args.hard:
        parser.error('--accepted-only requires --hard')
    collection = ROOT / ('hard_collection' if args.hard else 'clean_collection')
    directory = collection / 'episodes'
    output = (collection if args.hard else ROOT / 'reports') / 'recorded_payload_recheck.json'
    sources = audit.read(ROOT / 'layouts' / ('human_hard_layouts.json' if args.hard else 'human_layouts.json'))
    expected = {row['session_id'] for row in sources}
    found = {entry.name for entry in directory.iterdir() if entry.name.startswith('session_') and entry.is_dir()}
    checkpoint = collection / 'strict_payload_progress.json'
    if args.accepted_only:
        output = collection / 'recorded_payload_partial.json'
        sources = [row for row in sources if row['session_id'] in found]
    cached = audit.read(checkpoint) if args.hard and checkpoint.is_file() else {}

    def verify(source):
        session = source['session_id']
        try:
            episode = directory / session
            inventory = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in episode.iterdir() if p.is_file()}
            previous = cached.get(session, {})
            if previous.get('version') == 1 and previous.get('inventory') == inventory:
                row = previous['result']
            else:
                row = verify_episode(episode, source)
        except Exception as error:
            print(f'{session}: {type(error).__name__}: {error}', flush=True)
            return {'session_id': session, 'error': f'{type(error).__name__}: {error}'}, None
        print(f'{session}: {row["frames_per_camera"]} frames per camera, {row["rows_per_trajectory"]} trajectory states', flush=True)
        return row, inventory

    with (patch.object(audit, 'MP4Reader', CheckedMP4Reader),
          patch.object(audit.imageio, 'get_reader', CheckedMP4Reader),
          ThreadPoolExecutor(max_workers=3) as pool):
        rows = []
        for row, inventory in pool.map(verify, sources):
            rows.append(row)
            if args.hard and inventory is not None:
                cached[row['session_id']] = {'version': 1, 'inventory': inventory, 'result': row}
                write_json(checkpoint, cached)
    passed = [row for row in rows if 'error' not in row]
    failed = [row for row in rows if 'error' in row]
    totals = Counter()
    for row in passed:
        totals.update(mp4_files=5, rgb_frames=5 * row['frames_per_camera'], depth_files=1,
                      depth_rows=row['depth_rows'], joint_files=1, ee_pose_files=1, ee_delta_files=1,
                      rows_per_trajectory_type=row['rows_per_trajectory'], layout_files=1, seed_files=1)
    unique = len({row['preview_video_id'] for row in passed})
    success = len(expected) == len(sources) == len(passed) == unique == 75 and found == expected
    write_json(output, {
        'passed': success, 'accepted': len(passed), 'unique_human_videos': unique,
        'totals': totals, 'missing_directories': sorted(expected - found),
        'extra_directories': sorted(found - expected), 'errors': failed, 'episodes': passed,
    })
    return 0 if success or (args.accepted_only and not failed) else 1


if __name__ == '__main__':
    raise SystemExit(main())
