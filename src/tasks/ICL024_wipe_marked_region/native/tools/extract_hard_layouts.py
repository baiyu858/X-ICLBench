"""Recover initial Hard task targets, table tone, and clutter anchors from RGB-D."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from extract_layouts import contours, load, project, save, table_plane

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"inputs/hard"
OUT = ROOT/"reports/hard_layout_overlays"
cv2.setNumThreads(1)


def read_views(clip):
    cap = cv2.VideoCapture(str(clip))
    ok, first = cap.read()
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tail = []
    for fraction in (.58,.69,.78,.86,.92,.96,.99):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int((count-1)*fraction))
        success,img = cap.read()
        if success:
            tail.append(img)
    cap.release()
    if not ok or not tail:
        raise ValueError(f"Incomplete clip {clip}")
    return first,tail


def plane_separation(depth_path, camera, normal, offset):
    row = next(pq.ParquetFile(depth_path).iter_batches(batch_size=1)).to_pylist()[0]
    d = np.frombuffer(row["depth_data"],dtype="<u2").reshape(row["depth_height"],row["depth_width"])
    u,v = np.meshgrid(np.arange(d.shape[1]),np.arange(d.shape[0]))
    signed = ((u-camera["ppx"])*normal[0]/camera["fx"] +
              (v-camera["ppy"])*normal[1]/camera["fy"]+normal[2])
    return d*row["depth_scale_m"]*signed-offset,d>0


def detect_targets(frame, tail, dz, valid):
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    h,s,v = cv2.split(hsv)
    blue = (h>=88)&(h<=130)&(s>=88)&(v<=170)
    cloth = max(contours(cv2.morphologyEx(blue.astype('uint8'),cv2.MORPH_CLOSE,
                                         np.ones((7,7),np.uint8)),3500,125000),key=cv2.contourArea)
    exclusion = np.zeros_like(v)
    cv2.drawContours(exclusion,[cloth],-1,1,cv2.FILLED)
    exclusion = cv2.dilate(exclusion,np.ones((13,13),np.uint8))
    roi = np.zeros_like(v)
    cv2.fillConvexPoly(roi,np.array([(68,26),(1200,26),(1279,693),(1,693)],np.int32),1)
    dark = (v<104)&(roi>0)&(exclusion==0)&~((s>130)&(v>56))
    dark &= ~valid | (abs(dz)<.024)
    shapes = contours(cv2.morphologyEx(dark.astype('uint8'),cv2.MORPH_CLOSE,
                                      np.ones((5,5),np.uint8)),45,8500)
    cleared = np.zeros_like(v,dtype=np.uint8)
    for pic in tail:
        hh,ss,vv = cv2.split(cv2.cvtColor(pic,cv2.COLOR_BGR2HSV))
        brighter = (vv.astype(np.int16)-v>27)&~((hh>=88)&(hh<=130)&(ss>80)&(vv<175))
        cleared += brighter
    marks=[]
    for shape in shapes:
        x,y,w,ht=cv2.boundingRect(shape)
        if w<6 or ht<6 or max(w/ht,ht/w)>7:
            continue
        mask=np.zeros((ht,w),np.uint8)
        cv2.drawContours(mask,[shape-np.array([x,y])],-1,1,cv2.FILLED)
        gone=np.mean(cleared[y:y+ht,x:x+w][mask>0]>0)
        if gone>.24:
            marks.append(shape)
    return cloth,sorted(marks,key=lambda s:cv2.boundingRect(s)[:2]),hsv,roi,exclusion


def clutter_anchors(frame, hsv, dz, valid, roi, exclusion, calibration, anchor, marks):
    h,s,v=cv2.split(hsv)
    # Cloth/dirt are flat and excluded. Table patterns are eliminated by height.
    elevated = (roi>0)&(exclusion==0)&valid&(dz>.017)&(dz<.19)
    for mark in marks:
        cv2.drawContours(elevated_u8:=elevated.astype(np.uint8),[mark],-1,0,cv2.FILLED)
        elevated=elevated_u8>0
    mask=cv2.morphologyEx(elevated.astype('uint8'),cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))
    anchors=[]
    for shape in contours(mask,330,35000):
        moment=cv2.moments(shape)
        px=np.array([moment['m10'],moment['m01']])/moment['m00']
        x,y,w,ht=cv2.boundingRect(shape)
        if min(w,ht)<10 or y<10 or y+ht>714 or x<10 or x+w>1270:
            continue
        xy=project(px,*calibration)-anchor
        center_color=frame[int(px[1]),int(px[0]),::-1].tolist()
        anchors.append(dict(pixel=px.round(2).tolist(),xy_m=xy.tolist(),rgb=center_color,
                            extent_px=[w,ht],area_px=float(cv2.contourArea(shape))))
    return sorted(anchors,key=lambda a:a['xy_m'])


def main():
    data=load(DATA/'catalog.json')
    results=DATA/'layouts'
    results.mkdir(exist_ok=True)
    errors={}
    for session in data['sessions']:
        key=session['session']
        if (results/f"{key}.json").exists():
            continue
        try:
            clip=Path(data['root'])/session['streams'][0]['files'][0]
            frame,tail=read_views(clip)
            cam=load(clip.parent/'intrinsics.json')['color']
            depth=clip.parent.parent/'depth.parquet'
            normal,offset,basis,error=table_plane(depth,cam)
            cal=cam,normal,offset,basis
            anchor=project((640,440),*cal)
            dz,valid=plane_separation(depth,cam,normal,offset)
            cloth,marks,hsv,roi,excluded=detect_targets(frame,tail,dz,valid)
            rgb=np.median(frame[(roi>0)&valid&(np.abs(dz)<.007)&(excluded==0)],axis=0)[::-1]/255
            box=cv2.boxPoints(cv2.minAreaRect(cloth))
            xy=project(box,*cal)-anchor
            edges=np.roll(xy,-1,axis=0)-xy
            dimensions=np.linalg.norm(edges,axis=1)
            edge=edges[np.argmax(dimensions)]
            yaw=(np.arctan2(edge[1],edge[0])+np.pi/2)%np.pi-np.pi/2
            polys=[cv2.approxPolyDP(mark,1.6,True)[:,0] for mark in marks]
            anchors=clutter_anchors(frame,hsv,dz,valid,roi,excluded,cal,anchor,marks)
            for obj in anchors:
                cv2.circle(frame,tuple(map(int,obj['pixel'])),6,(255,200,0),2)
            cv2.polylines(frame,[box.astype(np.int32)],True,(0,255,0),3)
            cv2.drawContours(frame,marks,-1,(0,240,255),3)
            cv2.putText(frame,f"{key} marks={len(marks)} clutter={len(anchors)}",(15,34),0,.9,(0,255,0),2)
            cv2.imwrite(str(OUT/f"{key}.jpg"),cv2.resize(frame,(640,360)))
            polygons=[(project(p,*cal)-anchor).tolist() for p in polys if len(p)>=3]
            if not polygons:
                raise ValueError("No temporally disappearing flat mark")
            save(results/f'{key}.json',dict(session=key,source_id=session['id'],source_stream=session['streams'][0]['id'],
                 source_path=str(clip),source_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),frame_idx=0,
                 seed=124000+int(key[-3:]),anchor_pixel=[640,440],table_plane_normal=normal.tolist(),
                 table_plane_offset_m=offset,tabletop_median_residual_m=error,cloth_center_m=xy.mean(0).tolist(),
                 cloth_dimensions_m=sorted(dimensions[:2].tolist(),reverse=True),cloth_yaw_rad=float(yaw),
                 mark_polygons_m=polygons,mark_polygons_px=[p.tolist() for p in polys if len(p)>=3],
                 observed_clutter=anchors,table_rgb_srgb=rgb.tolist()))
        except (ValueError,OSError,cv2.error) as exc:
            errors[key]=str(exc)
    save(OUT/'extraction.json',dict(extracted=len(list(results.glob('*.json'))),errors=errors))
    print(errors,flush=True)


if __name__=='__main__':
    main()
