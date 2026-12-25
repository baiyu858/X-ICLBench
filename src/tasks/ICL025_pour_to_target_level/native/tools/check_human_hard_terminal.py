"""Review source liquid remaining in both vessels at the end of each Hard video."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'layouts/human_hard_layouts.json'
OUTPUT = ROOT / 'human/hard'


def examine(row):
    session = row['session_id']
    path = OUTPUT / f'terminal_{session[-3:]}.jpg'
    if not path.is_file():
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-threads', '1',
                        '-sseof', '-0.8', '-i', row['video'], '-vf', 'scale=320:-2',
                        '-frames:v', '1', str(path)], check=True, timeout=55)
    image = cv2.imread(str(path))
    b, g, r = np.moveaxis(image.astype(np.int16), -1, 0)
    # Dark saturated blue survives the six background styles and is distinct
    # from the blue tabletop. Two compact blobs are expected after transfer.
    mask = np.uint8((b > 55) & (b > 1.5 * g) & (b > 1.9 * r) & (g < 88))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if 22 <= area <= 780 and .52 <= w/h <= 1.9 and area >= .35*w*h and y > 32:
            candidates.append({'pixels': area, 'center_xy_px': centers[i].round(2).tolist(),
                               'bounds_xywh_px': [x, y, w, h]})
    candidates.sort(key=lambda item: item['pixels'], reverse=True)
    return {'session_id': session, 'preview_video_id': row['preview_video_id'],
            'terminal_blue_liquid_candidates': candidates,
            'two_blue_liquid_regions': len(candidates) >= 2}


def main():
    records = json.loads(SOURCE.read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        checked = list(pool.map(examine, records))
    (OUTPUT / 'terminal_evidence.json').write_text(json.dumps(checked, ensure_ascii=False, indent=2)+'\n')
    print('Two candidate blue liquid surfaces detected:', sum(r['two_blue_liquid_regions'] for r in checked), '/ 75')
    print('Manual review:', [r['session_id'] for r in checked if not r['two_blue_liquid_regions']])


if __name__ == '__main__':
    main()
