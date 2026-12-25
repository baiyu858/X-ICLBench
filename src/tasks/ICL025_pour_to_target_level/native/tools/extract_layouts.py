"""Register ICL025 preview videos against their synchronized NAS depth."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from extract_human_layouts import table_geometry, table_point

ROOT = Path(__file__).resolve().parents[1]
NAS = Path("/nas/ouziyi/datasets")
cv2.setNumThreads(1)


def detect(frame):
    small = cv2.resize(frame, (640, 360))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, value = cv2.split(hsv)
    red = (((hue < 14) | (hue > 159)) & (sat > 115) & (value > 45)).astype('uint8')
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    biggest = max(contours, key=cv2.contourArea)
    source_patch = cv2.boundingRect(biggest)
    moments = cv2.moments(biggest)
    red_center = np.array((moments['m10'] / moments['m00'], moments['m01'] / moments['m00']))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(cv2.GaussianBlur(gray, (5, 5), 0), cv2.HOUGH_GRADIENT,
                              1, 13, param1=64, param2=12, minRadius=9, maxRadius=28)
    candidates = circles[0]
    candidates = candidates[(candidates[:, 0] > 38) & (candidates[:, 0] < 611)
                            & (candidates[:, 1] > 65) & (candidates[:, 1] < 323)]
    near = candidates[np.linalg.norm(candidates[:, :2] - red_center, axis=1) < 20]
    source_rims = near[near[:, 2] >= 18]
    source = source_rims[0, :2] if len(source_rims) else red_center
    far = candidates[(np.linalg.norm(candidates[:, :2] - red_center, axis=1) > 32)
                     & (candidates[:, 2] >= 10) & (candidates[:, 2] <= 20)]
    return 2 * np.array([source, far[0, :2]]), red, source_patch


def explicit_rule(value):
    if isinstance(value, dict):
        if 'amount_rule' in value:
            return value['amount_rule']
        for item in value.values():
            rule = explicit_rule(item)
            if rule is not None:
                return rule
    return None


def extract(session):
    stream, = session['streams']
    video = NAS / stream['files'][0]
    if video.stat().st_size != stream['bytes']:
        raise ValueError(f'Preview/NAS size mismatch for {session["session"]}')
    folder = video.parent.parent
    capture = cv2.VideoCapture(str(video))
    ok, frame = capture.read()
    if not ok:
        raise ValueError(f'Unreadable initial frame: {video}')
    terminal_index = min(session['frames'], int(capture.get(cv2.CAP_PROP_FRAME_COUNT))) - 4
    capture.set(cv2.CAP_PROP_POS_FRAMES, terminal_index)
    ok_end, end = capture.read()
    capture.release()
    if not ok_end:
        raise ValueError(f'Unreadable terminal frame: {video}')
    centers, _, _ = detect(frame)
    override = OVERRIDES.get(session['session'])
    if override:
        for index, point in enumerate(override):
            if point:
                centers[index] = np.multiply(point, [1280 / 250, 720 / 140])
    info = json.loads((video.parent / 'intrinsics.json').read_text())
    inv_k = np.linalg.inv(info['color']['k'])
    with pq.ParquetFile(folder / 'depth.parquet') as parquet:
        depth, = next(parquet.iter_batches(batch_size=1, row_groups=[0])).to_pylist()
    shape = depth['depth_height'], depth['depth_width']
    if shape != frame.shape[:2] or depth['frame_idx'] != 0 or not depth['aligned_depth_to_color']:
        raise ValueError(f'Invalid aligned frame zero: {folder}')
    depth_image = np.frombuffer(depth['depth_data'], dtype='<u2').reshape(shape)
    normal, offset, right, away, fraction = table_geometry(depth_image, depth['depth_scale_m'], inv_k, centers)
    origin = table_point((640, 360), inv_k, normal, offset)
    objects = {}
    for role, center, rim_height in zip(('bottle', 'cup'), centers, (.105, .065), strict=True):
        foot = table_point(center, inv_k, normal, offset + rim_height) - rim_height * normal
        xy = (foot - origin) @ np.stack((right, away)).T
        objects[role] = {'rim_center_px': center.tolist(), 'estimated_rim_height_m': rim_height,
                         'table_xy_m': xy.tolist()}
        cv2.drawMarker(frame, tuple(np.round(center).astype(int)),
                       (0, 230, 255) if role == 'bottle' else (0, 255, 50), cv2.MARKER_CROSS, 32, 4)
    hsv = cv2.cvtColor(cv2.resize(end, (640, 360)), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = (((h < 14) | (h > 159)) & (s > 115) & (v > 45)).astype('uint8')
    count, _, stats, ends = cv2.connectedComponentsWithStats(mask)
    evidence = [{'center_px': (2 * ends[i]).tolist(), 'area_px_at_640': int(stats[i, 4])}
                for i in sorted(range(1, count), key=lambda i: stats[i, 4], reverse=True)[:2]]
    amount = explicit_rule(json.loads((folder / 'meta.json').read_text()))
    record = {'session_id': session['session'], 'preview_video_id': stream['id'],
              'preview_record_id': session['id'], 'video': str(video), 'video_bytes': stream['bytes'],
              'seed': 25000 + int(session['session'][-3:]), 'initial_frame_idx': 0,
              'terminal_frame_idx': terminal_index, 'amount_rule_annotation': amount,
              'terminal_red_regions': evidence, 'objects': objects, 'plane_inlier_fraction': fraction}
    return record, cv2.resize(frame, (250, 140))


if __name__ == '__main__':
    override_file = ROOT / 'human/center_overrides.json'
    OVERRIDES = json.loads(override_file.read_text()) if override_file.exists() else {}
    catalog = json.loads((ROOT / 'human/icl025_catalog.json').read_text())
    sessions = sorted((row for row in catalog if row['group'] == 'clean' and row['outcome'] == 'success'),
                      key=lambda row: row['session'])
    assert len(sessions) == len({row['id'] for row in sessions}) == 75
    records = []
    panels = [np.zeros((5*140, 5*250, 3), dtype=np.uint8) for _ in range(3)]
    with ThreadPoolExecutor(max_workers=6) as workers:
        for i, (record, image) in enumerate(workers.map(extract, sessions)):
            records.append(record)
            r, c = divmod(i % 25, 5)
            cv2.putText(image, record['session_id'][-3:], (6, 18), 0, .55, (255, 255, 0), 1)
            panels[i // 25][r*140:(r+1)*140, c*250:(c+1)*250] = image
    for i, panel in enumerate(panels):
        cv2.imwrite(str(ROOT / f'human/layout_review_{i}.jpg'), panel)
    destination = ROOT / 'layouts/human_layouts.json'
    reviewed = {row['preview_video_id']: row for row in json.loads(destination.read_text())} if destination.exists() else {}
    for record in records:
        previous = reviewed.get(record['preview_video_id'], {})
        for field in ('amount_rule', 'amount_rule_evidence', 'human_container_appearance', 'layout_review'):
            if field in previous:
                record[field] = previous[field]
    destination.write_text(json.dumps(records, indent=2, ensure_ascii=False) + '\n')
