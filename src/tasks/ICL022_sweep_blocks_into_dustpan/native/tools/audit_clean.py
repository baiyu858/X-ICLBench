"""Audit the actual clean files and their one-to-one human source mapping."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from validate_clean import check, load


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'datasets/clean'
CAMERA_NAMES = {'cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front'}


def audit_timeline(directory, frames):
    expected = np.arange(frames)
    for filename in ('joint.parquet','ee_pose.parquet','ee_delta.parquet','action.parquet'):
        data = pq.read_table(directory/filename,columns=['frame_idx','timestamp'])
        actual = data['frame_idx'].to_numpy()
        stamps = data['timestamp'].to_numpy()
        if not np.array_equal(actual,expected) or not np.all(np.diff(stamps)>0):
            raise ValueError(f'Trajectory frames or timestamps diverged in {filename}')
    for filename in ('depth.parquet','camera_pose.parquet'):
        data = pq.read_table(directory/filename,columns=['frame_idx','cam_name'])
        actual = data['frame_idx'].to_numpy()
        names = np.asarray(data['cam_name'].to_pylist())
        if set(names)!=CAMERA_NAMES:
            raise ValueError(f'Camera inventory differs in {filename}')
        for name in CAMERA_NAMES:
            if not np.array_equal(actual[names==name],expected):
                raise ValueError(f'Camera timeline diverged in {filename} for {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-complete',action='store_true')
    args = parser.parse_args()
    entries = {r['index']:r for r in load(ROOT/'layouts/source_index.json')['episodes']}
    if len(entries)!=75 or len({r['source_id'] for r in entries.values()})!=75:
        raise ValueError('Expected 75 unique human clean layout IDs')
    accepted = []
    for path in sorted(DATA.glob('episode_*/acceptance.json')):
        evidence = load(path)
        index = evidence['index']
        current = check(path.parent,entries[index],full_decode=False)
        if (not evidence.get('video_decoded') or
                current['result_sha256']!=evidence['result_sha256']):
            raise ValueError(f'Video acceptance evidence differs for episode {index:03d}')
        audit_timeline(path.parent,current['frames'])
        accepted.append(current)
    ids = {row['index'] for row in accepted}
    if len(ids)!=len(accepted):
        raise ValueError('Repeated accepted episode IDs')
    output = dict(accepted=len(accepted),expected=len(entries),missing=sorted(set(entries)-ids),
                  synchronized_modalities=True,episodes=accepted)
    path = ROOT/'reports/clean_batch/file_audit.json'
    staged = path.with_suffix('.new')
    staged.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    staged.replace(path)
    print(f'{len(accepted)}/{len(entries)} clean episodes pass source, layout and synchronized-file audit')
    return 1 if args.require_complete and output['missing'] else 0


if __name__=='__main__':
    raise SystemExit(main())
