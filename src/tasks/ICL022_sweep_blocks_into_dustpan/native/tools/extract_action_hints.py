"""Recover visible dustpan headings from the corresponding complete human videos."""
import json

import cv2
import numpy as np

from extract_source_layouts import NAS, ROOT, components, fit_tool, map_xy, segmented, tool_template


def frames(sessions):
    players = [cv2.VideoCapture(str(NAS/name)) for name in sessions]
    try:
        lengths = [int(player.get(cv2.CAP_PROP_FRAME_COUNT)) for player in players]
        count = sum(lengths)
        if any(length<1 for length in lengths):
            raise RuntimeError('Some human head camera segments could not be decoded')
        for fraction in (.27,.34,.41,.48,.55,.62,.69,.76):
            frame_index = round(fraction*(count-1))
            index = frame_index
            for player,length in zip(players,lengths):
                if index<length:
                    player.set(cv2.CAP_PROP_POS_FRAMES,index)
                    read,frame = player.read()
                    if read:
                        yield frame_index,frame
                    break
                index -= length
    finally:
        for player in players:
            player.release()


def detect_pan(frame, template):
    roi,hue,saturation,value,masks = segmented(frame)
    blue = ((hue>=77)&(hue<=125)&(saturation>=30)&(saturation<=120)&(value>=90)&roi)
    kernel = np.ones((5,5),np.uint8)
    for mask in masks.values():
        blue &= ~cv2.dilate(mask.astype('uint8'),kernel).astype(bool)
    blue = cv2.morphologyEx(blue.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    parts = sorted(components(blue,1000),key=len,reverse=True)[:3]
    candidates = [fit_tool(points,template) for points in parts]
    return max(candidates,key=lambda candidate:candidate[2],default=None)


def source_hints(row,catalog,template):
    source=json.loads((ROOT/row['layout']).read_text())
    session=catalog[row['source_id']]
    camera=json.loads((NAS/session['path']/'head/intrinsics.json').read_text())['color']
    stream=next(s for s in session['streams'] if s['camera']=='head')
    normal=np.asarray(source['tabletop_camera_normal'])
    offset=source['tabletop_camera_offset_m']
    axis_x=np.array([1.,0.,0.])-normal[0]*normal
    axis_x/=np.linalg.norm(axis_x)
    basis=np.stack((axis_x,np.cross(normal,axis_x)))

    def world(pixel):
        return map_xy(pixel,camera,normal,offset,basis)

    anchor=world(source['anchor_pixel'])
    candidates=[]
    for frame_index,frame in frames(stream['files']):
        detected=detect_pan(frame,template)
        if detected is None:
            continue
        center,mouth,score=detected
        if score<.45:
            continue
        xy=world(center)-anchor
        axis=world(mouth)-world(center)
        yaw=float(np.arctan2(axis[1],axis[0]))
        candidates.append(dict(frame_idx=frame_index,pan_source_xy_m=xy.tolist(),
                               pan_mouth_yaw_rad=yaw,shape_score=score))
    return dict(source_id=row['source_id'],candidates=candidates)


def main():
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hard',action='store_true')
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    catalog_path=ROOT/('inputs/hard/catalog.json' if args.hard else 'inputs/preview_catalog_icl022.json')
    layout_root=ROOT/('layouts/hard' if args.hard else 'layouts')
    catalog={row['id']:row for row in json.loads(catalog_path.read_text())['sessions']}
    episodes=json.loads((layout_root/'source_index.json').read_text())['episodes']
    template=tool_template(cv2.imread(str(ROOT/'inputs/frames/000.png')))['broom_shovel']
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.workers) as pool:
        values=pool.map(lambda row:source_hints(row,catalog,template),episodes)
        result={f"{row['index']:03}":value for row,value in zip(episodes,values)}
    path=layout_root/'human_pan_hints.json'
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(path)
    count=sum(sum(c['shape_score']>=.82 for c in row['candidates']) for row in result.values())
    print('sweep heading observations:',sum(len(row['candidates']) for row in result.values()),
          'high confidence:',count)


if __name__=='__main__':
    main()
