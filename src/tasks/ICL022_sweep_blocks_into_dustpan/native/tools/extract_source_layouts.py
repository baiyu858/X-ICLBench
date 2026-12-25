"""Build the fixed one-to-one clean manifest from the preview catalog and RGB-D."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
NAS = Path('/nas/ouziyi/datasets')
cv2.setNumThreads(1)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def components(mask, minimum):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    return [np.column_stack(np.where(labels == i)[::-1]).astype('float32')
            for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= minimum]


def footprint(points):
    box = cv2.boxPoints(cv2.minAreaRect(points))
    edges = np.roll(box, -1, axis=0) - box
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    return np.mean(box, axis=0), axis


TOOL_ANCHORS = {
    # Marked on source session_000: center and direction toward the working edge.
    'broom': ((430, 533), (414, 479)),
    'broom_shovel': ((1004, 523), (947, 458)),
}


def soft_shape(points):
    center = points.mean(axis=0)
    mask = np.zeros((128, 128), dtype=np.float32)
    pixels = np.round((points-center)*.40+64).astype(int)
    inside = np.all((pixels >= 0) & (pixels < 128), axis=1)
    mask[pixels[inside, 1], pixels[inside, 0]] = 1.
    return center, cv2.GaussianBlur(mask, (5, 5), 1.2)


def tool_template(img):
    parts = split_tools(img)
    banks = {}
    for name, points in parts.items():
        center, image = soft_shape(points)
        rows = []
        transforms = []
        for scale in (.78, .89, 1., 1.12, 1.24):
            for angle in range(0, 360, 4):
                matrix = cv2.getRotationMatrix2D((64, 64), angle, scale)
                patch = cv2.warpAffine(image, matrix, (128, 128)).ravel()
                rows.append(patch / np.linalg.norm(patch))
                transforms.append(matrix[:, :2])
        anchors = np.asarray(TOOL_ANCHORS[name], dtype=float)
        banks[name] = (np.stack(rows), np.stack(transforms), anchors - center)
    return banks


def fit_tool(points, template):
    center, observed = soft_shape(points)
    rows, rotations, anchors = template
    target = observed.ravel()
    scores = rows @ (target / np.linalg.norm(target))
    best = int(np.argmax(scores))
    pose = anchors @ rotations[best].T + center
    return pose[0], pose[1], float(scores[best])


def segmented(img):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    roi = np.zeros(h.shape, dtype=bool)
    roi[145:695, 45:1235] = True
    masks = {
        'cube_red': ((h >= 158) | (h <= 5)) & (s >= 95) & (v >= 75),
        'cube_yellow': (h >= 12) & (h <= 40) & (s >= 95) & (v >= 120),
        'cube_teal': (h >= 77) & (h <= 113) & (s >= 112) & (v >= 65),
    }
    return roi, h, s, v, masks


def split_tools(img):
    roi, h, s, v, masks = segmented(img)
    blue = ((h >= 77) & (h <= 125) & (s >= 30) & (s <= 120) & (v >= 90) & roi)
    for mask in masks.values():
        blue &= ~cv2.dilate(mask.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
    blue = cv2.morphologyEx(blue.astype('uint8'), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    tools = sorted(components(blue, 250), key=len, reverse=True)[:2]
    if len(tools) != 2:
        raise ValueError('two tool components required')
    return dict(zip(('broom_shovel', 'broom'), tools))


def detect(img, templates):
    roi, _, _, _, masks = segmented(img)
    result = {}
    for key, mask in masks.items():
        parts = components(mask & roi, 75)
        if not parts:
            raise ValueError(f'{key} missing')
        pixels = max(parts, key=len)
        center, axis = footprint(pixels)
        result[key] = (center, center + axis * .5, None)
    for key, pixels in split_tools(img).items():
        result[key] = fit_tool(pixels, templates[key])
    return result


def fit_table(row, camera):
    if row['frame_idx'] != 0 or not row['aligned_depth_to_color']:
        raise ValueError('expected aligned depth at frame zero')
    depth = np.frombuffer(row['depth_data'], dtype='<u2').reshape(
        row['depth_height'], row['depth_width'])
    u, v = np.meshgrid(np.arange(120, 1160, 12), np.arange(210, 680, 12))
    d = depth[v, u] * row['depth_scale_m']
    valid = (d > .2) & (d < 2.5)
    rays = np.stack(((u-camera['ppx'])/camera['fx'], (v-camera['ppy'])/camera['fy'],
                     np.ones(u.shape)), axis=-1)
    cloud = rays[valid] * d[valid, None]
    inliers = cloud
    for _ in range(4):
        center = np.median(inliers, axis=0)
        normal = np.linalg.svd(inliers - center, full_matrices=False)[2][-1]
        if normal[2] > 0:
            normal = -normal
        residual = np.abs((cloud - center) @ normal)
        inliers = cloud[residual < max(.007, np.quantile(residual, .75))]
    x_axis = np.array([1., 0., 0.]) - normal[0] * normal
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    basis = np.stack((x_axis, y_axis))
    return normal, float(center @ normal), basis, float(np.median(np.abs((cloud-center) @ normal)))


def map_xy(pixel, camera, normal, offset, basis):
    u, v = pixel
    ray = np.array([(u-camera['ppx'])/camera['fx'], (v-camera['ppy'])/camera['fy'], 1.])
    return basis @ (ray * (offset / (ray @ normal)))


def extract(session, templates):
    index = int(session['session'].split('_')[-1])
    stream = next(s for s in session['streams'] if s['camera'] == 'head')
    clip = NAS / stream['files'][0]
    source = NAS / session['path']
    reader = cv2.VideoCapture(str(clip))
    got_frame, frame = reader.read()
    reader.release()
    if not got_frame:
        raise ValueError(f'failed to decode {clip}')
    camera = read_json(source / 'head/intrinsics.json')['color']
    if frame.shape[:2] != (camera['height'], camera['width']):
        raise ValueError(f'intrinsics do not match {clip}')
    row = next(pq.ParquetFile(source / 'depth.parquet').iter_batches(batch_size=1)).to_pylist()[0]
    normal, offset, basis, error = fit_table(row, camera)
    source_anchor = map_xy((640, 440), camera, normal, offset, basis)
    poses = {}
    annotated = frame.copy()
    detections = detect(frame, templates)
    for obj, (center, head, score) in detections.items():
        world = map_xy(center, camera, normal, offset, basis)
        axis = map_xy(head, camera, normal, offset, basis) - world
        poses[obj] = dict(position_m=(world - source_anchor).tolist(),
                          yaw_rad=float(np.arctan2(axis[1], axis[0])),
                          source_pixel=center.tolist(), axis_pixel=head.tolist(),
                          template_score=score)
        point = tuple(np.int32(center))
        cv2.circle(annotated, point, 8, (20, 240, 20), 2)
        cv2.arrowedLine(annotated, point, tuple(np.int32(head)), (255, 60, 240), 2)
        cv2.putText(annotated, obj.replace('cube_', ''), (point[0]+10, point[1]+14),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 240, 20), 2)
    cv2.putText(annotated, str(index), (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    ref = ROOT / f'inputs/frames/{index:03d}.png'
    cv2.imwrite(str(ref), frame)
    preview = ROOT / f'reports/detections/{index:03d}.jpg'
    cv2.imwrite(str(preview), cv2.resize(annotated, (480, 270)))
    layout = ROOT / f'layouts/source/{index:03d}.json'
    write_json(layout, dict(index=index, source_id=session['id'], session=session['session'],
                            source_clip=str(clip), clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),
                            reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                            frame_idx=0, source_depth=str(source/'depth.parquet'),
                            tabletop_camera_normal=normal.tolist(), tabletop_camera_offset_m=offset,
                            tabletop_median_error_m=error, anchor_pixel=[640, 440],
                            poses=poses))
    return dict(index=index, seed=22000+index, source_id=session['id'], session=session['session'],
                layout=str(layout.relative_to(ROOT)), layout_sha256=hashlib.sha256(layout.read_bytes()).hexdigest())


def main():
    for directory in ('layouts/source', 'reports/detections', 'inputs/frames'):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    catalog = read_json(ROOT / 'inputs/preview_catalog_icl022.json')
    sessions = sorted((s for s in catalog['sessions'] if s['source'] == 'real' and s['group'] == 'clean'),
                      key=lambda s: s['session'])
    if len(sessions) != 75 or len({s['id'] for s in sessions}) != 75:
        raise ValueError('expected 75 unique clean sessions')
    templates = tool_template(cv2.imread(str(ROOT / 'inputs/frames/000.png')))
    accepted = []
    failures = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(extract, session, templates) for session in sessions]
        for session, future in zip(sessions, futures):
            try:
                accepted.append(future.result())
            except (ValueError, OSError) as exc:
                failures[session['session']] = str(exc)
    write_json(ROOT / 'layouts/source_index.json', dict(episodes=accepted, errors=failures))
    print(f'{len(accepted)}/75 extracted; failures={failures}', flush=True)


if __name__ == '__main__':
    main()
