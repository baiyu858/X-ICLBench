"""Measure ICL025 Hard task and reference clutter from matched RGB-D recordings."""
from xiclbench.paths import expand_path
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
from extract_human_layouts import table_geometry, table_point
from scene import ROOT, write_json
RIMS = [(230, 114, 156, 132), (260, 149, 140, 101), (285, 137, 133, 95), (236, 96, 126, 113), (240, 115, 148, 121), (261, 144, 143, 84), (246, 71, 81, 148), (267, 57, 142, 85), (68, 104, 221, 93), (68, 127, 157, 120), (143, 88, 273, 154), (88, 129, 236, 96), (226, 121, 119, 130), (235, 71, 116, 139), (256, 140, 96, 94), (90, 121, 161, 86), (191, 99, 252, 90), (98, 133, 131, 106), (68, 126, 175, 88), (114, 117, 163, 85), (278, 55, 136, 75), (230, 122, 83, 124), (223, 119, 130, 77), (173, 143, 135, 104), (219, 127, 131, 62), (224, 86, 144, 102), (214, 66, 136, 133), (220, 80, 130, 87), (267, 64, 177, 105), (249, 103, 92, 137), (180, 104, 141, 90), (260, 133, 187, 97), (129, 123, 222, 121), (125, 122, 192, 107), (99, 84, 183, 102), (173, 100, 237, 65), (125, 67, 213, 140), (89, 98, 235, 138), (96, 116, 176, 89), (139, 105, 226, 116), (135, 109, 181, 83), (92, 116, 161, 80), (90, 133, 138, 92), (59, 89, 193, 101), (78, 78, 188, 89), (117, 126, 184, 87), (132, 111, 187, 61), (211, 131, 145, 82), (188, 75, 104, 116), (227, 76, 120, 69), (221, 60, 182, 109), (202, 84, 139, 99), (188, 58, 124, 109), (168, 38, 160, 115), (118, 72, 207, 115), (64, 131, 128, 102), (123, 135, 170, 81), (173, 135, 154, 75), (202, 94, 143, 110), (185, 60, 125, 132), (208, 62, 194, 129), (211, 95, 88, 49), (110, 132, 238, 111), (126, 134, 181, 84), (161, 70, 228, 129), (156, 109, 248, 100), (146, 109, 244, 123), (74, 100, 123, 80), (201, 83, 164, 80), (214, 109, 96, 103), (201, 139, 145, 87), (185, 85, 83, 146), (185, 133, 157, 87), (154, 102, 77, 118), (124, 148, 186, 74)]
REVIEWED_RIMS = {2: (251, 138, 132, 95), 4: (238, 115, 80, 120), 8: (68, 104, 235, 93), 17: (99, 132, 195, 106), 18: (64, 137, 174, 88), 20: (275, 72, 135, 75), 23: (141, 136, 132, 68), 25: (224, 93, 144, 102), 26: (214, 74, 136, 141), 27: (220, 88, 130, 87), 28: (267, 74, 177, 105), 29: (248, 110, 92, 141), 33: (133, 134, 192, 83), 38: (97, 126, 176, 99), 43: (59, 89, 192, 134), 46: (115, 134, 187, 61), 48: (188, 75, 120, 118), 50: (221, 82, 182, 133), 51: (202, 104, 139, 120), 52: (189, 78, 124, 129), 53: (168, 59, 160, 138), 54: (119, 94, 206, 137), 55: (129, 128, 192, 102), 58: (263, 94, 78, 111), 60: (208, 75, 194, 146), 61: (210, 110, 87, 64), 65: (156, 137, 247, 77), 66: (145, 117, 244, 99), 67: (78, 109, 181, 95), 68: (262, 66, 163, 85), 69: (213, 129, 96, 126), 70: (200, 122, 145, 70), 71: (185, 67, 83, 130), 72: (185, 116, 157, 72), 73: (250, 87, 78, 101), 74: (125, 128, 185, 58)}
GROUPS = [('red_diamond', 0, 12, [('mandarin', 72, 74), ('plum', 107, 94), ('green_long_pepper', 171, 36), ('starfruit', 224, 50), ('xylophone', 284, 62), ('button_green', 267, 105)]), ('sage_woven', 12, 25, [('green_long_pepper', 52, 56), ('strawberry', 38, 85), ('pumpkin', 68, 90), ('button_green', 100, 71), ('xylophone', 166, 47), ('carrot', 204, 30), ('button_yellow', 259, 30), ('mandarin', 257, 52), ('mango', 284, 65), ('peach', 303, 57), ('starfruit', 155, 114)]), ('yellow_woven', 25, 39, [('strawberry', 64, 65), ('green_long_pepper', 74, 76), ('button_yellow', 101, 59), ('carrot', 158, 57), ('peach', 201, 16), ('xylophone', 271, 64), ('starfruit', 310, 99), ('mandarin', 22, 118), ('mango', 111, 118), ('pumpkin', 48, 147), ('button_green', 179, 145)]), ('warm_solid', 39, 51, [('peach', 63, 47), ('carrot', 96, 26), ('green_long_pepper', 110, 55), ('strawberry', 165, 44), ('button_green', 190, 16), ('starfruit', 240, 50), ('pumpkin', 272, 55), ('button_yellow', 225, 72), ('mango', 198, 12), ('plum', 37, 106), ('xylophone', 268, 131)]), ('blue_solid', 51, 62, [('xylophone', 170, 14), ('starfruit', 133, 20), ('pumpkin', 110, 50), ('carrot', 53, 65), ('peach', 24, 111), ('strawberry', 44, 110), ('green_long_pepper', 222, 50), ('button_green', 294, 36), ('mandarin', 289, 73), ('button_yellow', 306, 116)]), ('purple_solid', 62, 75, [('pumpkin', 86, 38), ('green_long_pepper', 144, 44), ('plum', 206, 24), ('xylophone', 275, 32), ('carrot', 45, 50), ('peach', 118, 91), ('starfruit', 211, 91), ('strawberry', 290, 91), ('button_green', 44, 123), ('button_yellow', 270, 140)])]
NAS = Path(expand_path('${XICLBENCH_DATA_ROOT}'))
cv2.setNumThreads(1)

def extract(source):
    i = int(source['session'][-3:])
    family, start, stop, anchors = next((g for g in GROUPS if g[1] <= i < g[2]))
    path = NAS / source['streams'][0]['files'][0]
    if path.stat().st_size != source['streams'][0]['bytes']:
        raise ValueError(f'Preview/NAS video size mismatch: {path}')
    folder = path.parent.parent
    frame = cv2.imread(str(ROOT / 'human/hard' / f"{source['session']}.jpg"))
    centers = np.asarray(REVIEWED_RIMS.get(i, RIMS[i]), dtype=float).reshape(2, 2) * 4
    inverse = np.linalg.inv(json.loads((path.parent / 'intrinsics.json').read_text())['color']['k'])
    with pq.ParquetFile(folder / 'depth.parquet') as parquet:
        row, = next(parquet.iter_batches(batch_size=1, row_groups=[0])).to_pylist()
    if row['frame_idx'] != 0 or not row['aligned_depth_to_color']:
        raise ValueError(f'Unaligned first frame: {folder}')
    shape = (row['depth_height'], row['depth_width'])
    depth = np.frombuffer(row['depth_data'], dtype='<u2').reshape(shape)
    norm, offset, right, away, fit = table_geometry(depth, row['depth_scale_m'], inverse, centers)
    origin = table_point((640, 360), inverse, norm, offset)

    def xy(px, height):
        point = table_point(px, inverse, norm, offset + height) - height * norm
        return ((point - origin) @ np.stack((right, away)).T).tolist()
    objects = {}
    for label, px, height in zip(('bottle', 'cup'), centers, (0.105, 0.065), strict=True):
        objects[label] = {'rim_center_px': px.tolist(), 'estimated_rim_height_m': height, 'table_xy_m': xy(px, height)}
        cv2.drawMarker(frame, tuple(np.round(px / 4).astype(int)), (0, 255, 255) if label == 'bottle' else (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
    observed = []
    for kind, x, y in anchors:
        if kind == 'xylophone' and i in (39, 40):
            x, y = (74, 132)
        if kind == 'button_yellow' and i in (49, 50):
            x, y = (153, 95)
        if kind in ('green_long_pepper', 'mango') and i in (38, 49, 50):
            x, y = (85, 73) if kind == 'green_long_pepper' and i >= 49 else (212, 112) if kind == 'mango' and i == 38 else (x, y)
        observed.append({'apparent_type': kind, 'pixel': [x * 4, y * 4], 'table_xy_m': xy((4 * x, 4 * y), 0.02), 'observed_rgb_srgb': (frame[y, x, ::-1] / 255.0).tolist()})
    neutral = frame[25:156, 32:287, ::-1]
    rgb = np.median(neutral.reshape(-1, 3), axis=0) / 255.0
    meta = json.loads((folder / 'meta.json').read_text())
    record = dict(session_id=source['session'], preview_video_id=source['streams'][0]['id'], preview_record_id=source['id'], video=str(path), video_bytes=source['streams'][0]['bytes'], seed=125000 + i, profile='hard', amount_rule='target_level', amount_rule_evidence='target marked cup observed in this benchmark collection; retain ICL025 black mark contract', objects=objects, observed_clutter=observed, tabletop_family=family, observed_table_rgb_srgb=rgb.tolist(), plane_inlier_fraction=fit, source_camera={'recorded_collection': meta.get('collection'), 'color_sensor': meta.get('config', {}).get('color_sensor')})
    cv2.putText(frame, f'{i:03}', (8, 20), 0, 0.6, (0, 255, 255), 1)
    return (record, frame)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'layouts/human_hard_layouts.json')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / 'layouts'):
        parser.error('Output must be inside the project layout directory')
    listing = json.loads((ROOT / 'human/hard/catalog.json').read_text())
    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(extract, listing))
    write_json(args.output, [row for row, _ in pairs])
    for i in range(3):
        data = [frame for _, frame in pairs[25 * i:25 * (i + 1)]]
        image = np.vstack([np.hstack(data[r:r + 5]) for r in range(0, 25, 5)])
        cv2.imwrite(str(ROOT / 'human/hard' / f'review_{i}.jpg'), image)
    print('Measured', len(pairs), 'unique human Hard recordings', flush=True)
if __name__ == '__main__':
    main()
