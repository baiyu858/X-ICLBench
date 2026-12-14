"""Find reference clutter positions from depth above the measured tabletop."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from extract_human_layouts import ROOT, table_point


def observe(record):
    plane = record['table_plane']
    source = Path(record['video']).parents[1]
    if plane['session'] != record['session_id']:
        return {'status': 'depth_unavailable', 'observations': []}
    with pq.ParquetFile(source / 'depth.parquet') as parquet:
        for group in range(parquet.num_row_groups):
            try:
                row, = next(parquet.iter_batches(batch_size=1, row_groups=[group])).to_pylist()
            except OSError:
                continue
            if row['frame_idx'] == plane['frame_idx']:
                break
        else:
            raise ValueError(f'Missing reference depth frame: {source}')
    depth = np.frombuffer(row['depth_data'], dtype='<u2').reshape(row['depth_height'], row['depth_width'])
    height, width = depth.shape
    inverse_k = np.linalg.inv(plane['intrinsics'])
    normal = np.asarray(plane['normal'])
    offset = plane['offset']
    basis = np.asarray([plane['right'], plane['away']])
    origin = table_point((width / 2, height / 2), inverse_k, normal, offset)
    y, x = np.indices(depth.shape)
    distance = depth * row['depth_scale_m']
    signed_height = (np.stack((x, y, np.ones_like(x)), axis=-1)
                     @ (inverse_k.T @ normal)) * distance - offset
    keep = ((signed_height > .012) & (signed_height < .12) & (distance > .3)
            & (x > 60) & (x < width - 45) & (y > 55) & (y < height - 20))
    for obj in record['containers'].values():
        u, v = obj['center_px']
        keep &= ((x-u)/105)**2 + ((y-v)/90)**2 > 1
    mask = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    observations = []
    for i in range(1, count):
        if not 230 <= stats[i, cv2.CC_STAT_AREA] <= 28000:
            continue
        uv = centers[i]
        point = table_point(uv, inverse_k, normal, offset)
        observations.append(dict(uv=uv.tolist(), xy_m=(basis @ (point-origin)).tolist(),
                                 area_px=int(stats[i, cv2.CC_STAT_AREA])))
    return {'status': 'rgbd_components', 'frame_idx': row['frame_idx'],
            'observations': observations}


def main():
    cv2.setNumThreads(1)
    layouts = json.loads((ROOT / 'layouts/human_hard_layouts.json').read_text())['records']
    with ThreadPoolExecutor(max_workers=6) as pool:
        observations = dict(zip((r['session_id'] for r in layouts), pool.map(observe, layouts), strict=True))
    output = ROOT / 'layouts/human_hard_clutter.json'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(observations, indent=2) + '\n')
    temporary.replace(output)


if __name__ == '__main__':
    main()
