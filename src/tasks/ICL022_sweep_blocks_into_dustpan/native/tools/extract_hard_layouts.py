"""Register each ICL022 hard source RGB-D frame to the official tabletop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from build_scene import bind_layout
from extract_source_layouts import (NAS, ROOT, components, fit_table, fit_tool,
                                    footprint, map_xy, read_json, tool_template, write_json)

DATA = ROOT / 'inputs/hard'
LAYOUTS = ROOT / 'layouts/hard'
PREVIEW = ROOT / 'reports/hard_batch/frames'
ANCHOR = (640, 440)
TOOLS = ('broom', 'broom_shovel')
CUBES = ('cube_red', 'cube_yellow', 'cube_teal')


def first_frame(clip, index=0):
    player = cv2.VideoCapture(str(clip))
    if index:
        player.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = player.read()
    player.release()
    if not ok:
        raise ValueError(f'Cannot decode frame {index} of {clip}')
    return frame


def height_map(row, camera, normal, offset):
    depth = np.frombuffer(row['depth_data'], dtype='<u2').reshape(
        row['depth_height'], row['depth_width'])
    y, x = np.ogrid[:depth.shape[0], :depth.shape[1]]
    rays = normal[2] + (x-camera['ppx'])*normal[0]/camera['fx'] + (
        y-camera['ppy'])*normal[1]/camera['fy']
    return depth*row['depth_scale_m']*rays-offset, depth > 0


def close(mask, size):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((size, size), np.uint8))


def separated_targets(index, frame, height, valid, hints, templates):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = np.moveaxis(hsv, -1, 0)
    y, x = np.ogrid[:h.shape[0], :h.shape[1]]
    roi = (x > 60) & (x < 1220) & (y > 135) & (y < 692)
    green = (h >= 35) & (h <= 87) & (s > 45)
    red = ((h >= 151) | (h <= 5)) & (s > 100)
    teal = (h >= 80) & (h <= 117) & (s > 95)
    yellow = (h >= 15) & (h <= 39) & (s > 140)
    masks = (green if index < 11 else red, yellow, green if index >= 52 else teal)
    targets = {}
    elevated = valid & (height > .012) & (height < .060)
    for name, mask in zip(CUBES, masks):
        choices = components(close(roi & mask & elevated, 5), 75)
        hint = hints.get(name)
        if hint:
            center, head = np.asarray(hint[:2], float)* (1280/300), None
            choices = sorted(choices,key=lambda points:np.linalg.norm(points.mean(0)-center))
            if not choices or np.linalg.norm(choices[0].mean(0)-center)>25:
                targets[name] = center, center+np.array([12.,0.]), None
                continue
        else:
            choices = [p for p in choices if 170<len(p)<2300 and
                       max(np.ptp(p,axis=0))/max(1,min(np.ptp(p,axis=0)))<2.1]
            choices.sort(key=lambda p: abs(np.log(len(p)/585)) +
                         .65*np.linalg.norm((p.mean(0)-[645,430])/[570,420]))
        if not choices:
            raise ValueError(f'{name} not found in source {index}')
        center, axis = footprint(choices[0])
        targets[name] = center, center+axis*.5, None
    sky = (h >= 77) & (h <= 131) & (s >= 19) & (s <= 126) & (v >= 65)
    dark_blue = (h >= 72) & (h <= 128) & (s >= 25) & (s <= 145) & (v >= 55)
    for name in TOOLS:
        hint = hints.get(name)
        if hint:
            center, head = np.asarray(hint, float).reshape(2,2)*(1280/300)
            targets[name] = center, head, None
            continue
        parts = components(close(roi & sky & (elevated | ~valid), 9), 230)
        parts += components(close(roi & dark_blue & (height > .004) & (height < .11), 9), 280)
        options = []
        for p in parts:
            if len(p)>32000 or np.min(np.ptp(p,axis=0))<20 or np.max(np.ptp(p,axis=0))>300:
                continue
            center, head, score = fit_tool(p, templates[name])
            if any(np.linalg.norm(center-r[0])<35 for r in targets.values()):
                continue
            options.append((center,head,score))
        if not options:
            raise ValueError(f'{name} not found in source {index}')
        targets[name] = max(options,key=lambda row:row[2])
    return targets, roi


def extract(session, templates, hints):
    index = int(session['session'][-3:])
    stream = next(s for s in session['streams'] if s['camera']=='head')
    clip = NAS / stream['files'][0]
    path = NAS / session['path']
    hint = hints.get(f'{index:03}', {})
    frame_index = hint.get('frame_idx',0)
    frame = first_frame(clip, frame_index)
    camera = read_json(path/'head/intrinsics.json')['color']
    depth = path/'depth.parquet'
    row = next(pq.ParquetFile(depth).iter_batches(batch_size=1)).to_pylist()[0]
    normal, offset, basis, error = fit_table(row, camera)
    height, valid = height_map(row,camera,normal,offset)

    def unproject(pixel):
        return map_xy(pixel,camera,normal,offset,basis)

    anchor = unproject(ANCHOR)
    detections, roi = separated_targets(index,frame,height,valid,hint,templates)
    poses = {}
    for name, (center,head,score) in detections.items():
        point = unproject(center)
        direction = unproject(head)-point
        c = np.rint(center).astype(int)
        color = np.median(frame[c[1]-3:c[1]+4,c[0]-3:c[0]+4,::-1],axis=(0,1))
        poses[name] = dict(position_m=(point-anchor).tolist(), yaw_rad=float(
            np.arctan2(direction[1],direction[0])), source_pixel=center.tolist(),
            axis_pixel=head.tolist(), template_score=score, observed_rgb=color.tolist())
    table_pixels = (np.abs(height)<.008) & valid & roi
    # Reduce the checkerboard to a single native material using area-weighted color.
    table = np.mean(frame[table_pixels,::-1],axis=0)/255.
    percentiles = np.quantile(frame[table_pixels,::-1],(.1,.5,.9),axis=0)/255.
    elevated = roi & valid & (height>.011) & (height<.19)
    for name,item in poses.items():
        radius = 94 if name=='broom_shovel' else 78 if name=='broom' else 32
        cv2.circle(elevated_u8:=elevated.astype(np.uint8),tuple(np.int32(item['source_pixel'])),
                   radius,0,-1)
        elevated = elevated_u8.astype(bool)
    objects = []
    for points in components(close(elevated, 13), 310):
        if len(points)>38000 or min(np.ptp(points,axis=0))<12:
            continue
        center = points.mean(0)
        px = points.astype(int)
        rgb = np.median(frame[px[:,1],px[:,0],::-1],axis=0)
        objects.append(dict(pixel=center.tolist(),xy_m=(unproject(center)-anchor).tolist(),
                            rgb=rgb.tolist(),area_px=len(points)))
    overlay = frame.copy()
    for name,item in poses.items():
        cx,cy = np.rint(item['source_pixel']).astype(int)
        cv2.circle(overlay,(cx,cy),11,(255,255,255),2)
        cv2.arrowedLine(overlay,(cx,cy),tuple(np.int32(item['axis_pixel'])),(255,255,255),2)
        cv2.putText(overlay,name,(cx+12,cy),0,.63,(12,20,12),2)
    for item in objects:
        cv2.circle(overlay,tuple(np.int32(item['pixel'])),8,(245,120,0),2)
    cv2.imwrite(str(PREVIEW/f'{index:03}_layout.jpg'),cv2.resize(overlay,(480,270)))
    data = dict(index=index, suite='hard', seed=122000+index, session=session['session'],
                source_id=session['id'], source_clip=str(clip), source_head_segments=stream['files'],
                clip_sha256=hashlib.file_digest(clip.open('rb'),'sha256').hexdigest(),
                source_depth=str(depth),frame_idx=frame_index,
                tabletop_camera_normal=normal.tolist(), tabletop_camera_offset_m=offset,
                tabletop_median_error_m=error, anchor_pixel=list(ANCHOR), poses=poses,
                table_rgb_srgb=table.tolist(),table_rgb_percentiles=percentiles.tolist(),
                observed_clutter=objects)
    layout, calibration = bind_layout(data)
    data['simulation_alignment'] = calibration
    target = LAYOUTS/'source'/f'{index:03}.json'
    write_json(target,data)
    write_json(LAYOUTS/'official'/target.name,layout)
    return dict(index=index, seed=data['seed'], source_id=data['source_id'], session=data['session'],
                layout=str(target.relative_to(ROOT)),layout_sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('indexes',type=int,nargs='*')
    args = parser.parse_args()
    hints = read_json(DATA/'pose_review.json') if (DATA/'pose_review.json').is_file() else {}
    sessions = sorted(read_json(DATA/'catalog.json')['sessions'],key=lambda row:row['session'])
    if len(sessions)!=75 or len({row['id'] for row in sessions})!=75:
        raise ValueError('Expected 75 distinct preview hard sessions')
    templates = tool_template(cv2.imread(str(ROOT/'inputs/frames/000.png')))
    errors = {}
    accepted = []
    indexes = args.indexes or range(75)
    with ThreadPoolExecutor(5) as pool:
        jobs = {i:pool.submit(extract,sessions[i],templates,hints) for i in indexes}
        for i, future in jobs.items():
            try:
                accepted.append(future.result())
            except (ValueError,OSError,cv2.error) as exc:
                errors[i] = str(exc)
    manifest = LAYOUTS/'source_index.json'
    if args.indexes and manifest.is_file():
        existing = read_json(manifest)
        accepted += [row for row in existing['episodes'] if row['index'] not in indexes]
        errors.update({key:value for key,value in existing['errors'].items() if int(key) not in indexes})
    write_json(manifest,dict(episodes=sorted(accepted,key=lambda row:row['index']),errors=errors))
    print(f'{len(accepted)}/75 extracted: {errors}',flush=True)


if __name__ == '__main__':
    main()
