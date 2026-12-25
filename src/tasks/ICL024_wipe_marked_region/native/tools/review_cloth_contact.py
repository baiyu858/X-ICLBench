"""Inspect continuous overhead RGB frames around measured cloth/table contact."""
import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np


def wipe_contact_frames(episode):
    commands = [row for line in (episode/"commands.jsonl").open()
                if "control" in (row:=json.loads(line))]
    frames = [row["step"] for line in (episode/"video_frames.jsonl").open()
              if "step" in (row:=json.loads(line))]
    contacts = [row["step"] for row in map(json.loads,(episode/"cloth_contacts.jsonl").open())
                if 0 < row["step"] <= len(commands) and commands[row["step"]-1]["wipe"]
                and any("/Table/" in h["other"] and h["force_n"] >= .06 for h in row["contacts"])]
    if not contacts or not frames:
        raise ValueError(f"{episode.name}: no measured wipe/table contact frames")
    onset = [step for j,step in enumerate(contacts) if j==0 or step-contacts[j-1] > 8]
    return sorted({int(np.argmin(np.abs(np.asarray(frames)-step))) for step in onset})


def extract(episode, interest, camera="video.mp4"):
    areas, pictures = [], {}
    with av.open(str(episode/camera)) as video:
        video.streams.video[0].codec_context.thread_count = 1
        for i, frame in enumerate(video.decode(video=0)):
            img = frame.to_ndarray(format="bgr24")
            blue, green, red = np.moveaxis(img.astype(np.float32),-1,0)
            mask = (blue > 90) & (blue > 1.18*green) & (blue > 1.35*red)
            areas.append(int(mask.sum()))
            if i in interest:
                pictures[i] = img
    return areas,pictures


def review(episode, output, old=None, camera="video.mp4"):
    centers = wipe_contact_frames(episode)
    frame_ids = sorted({i for c in centers for i in range(max(0,c-4),c+5)})
    rows = []
    payload = {"session":episode.name,"camera":camera,"measured_contact_onset_frames":centers,"variants":{}}
    for name, folder in [("original cloth",episode),*([("previous cloth",old)] if old else [])]:
        areas, pictures = extract(folder,set(frame_ids),camera)
        area_windows = []
        for c in centers:
            ids = [i for i in range(max(0,c-3),c+4) if i in pictures]
            area_windows.append([areas[i] for i in ids])
            frames = []
            for i in ids:
                preview = cv2.resize(pictures[i],(240,180),interpolation=cv2.INTER_AREA)
                label = f"{name} | frame {i} | blue {areas[i]}"
                cv2.rectangle(preview,(0,0),(240,19),(0,0,0),-1)
                cv2.putText(preview,label,(4,13),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1)
                frames.append(preview)
            rows.append(np.hstack(frames))
        payload["variants"][name] = {"contact_window_blue_pixels":area_windows}
    width = max(row.shape[1] for row in rows)
    mosaic = np.vstack([cv2.copyMakeBorder(row,0,0,0,width-row.shape[1],cv2.BORDER_CONSTANT)
                        for row in rows])
    output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(output.with_suffix(".jpg")),mosaic):
        raise RuntimeError("Failed to save contact frame sheet")
    output.with_suffix(".json").write_text(json.dumps(payload,indent=2)+"\n")


def contact_scan(episode, camera):
    onsets = wipe_contact_frames(episode)
    indices = {i for c in onsets for i in range(max(0,c-3),c+4)}
    last_index = max(indices)
    frames = {}
    with av.open(str(episode/camera)) as video:
        video.streams.video[0].codec_context.thread_count = 1
        for i, frame in enumerate(video.decode(video=0)):
            if i > last_index:
                break
            if i not in indices:
                continue
            img = frame.to_ndarray(format="bgr24")
            b,g,r = np.moveaxis(img.astype(np.int32),-1,0)
            mask = (b>90) & (100*b>118*g) & (100*b>135*r)
            frames[i] = (mask,cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
    flags = []
    for i in sorted(frames):
        if i-1 not in frames or i+1 not in frames:
            continue
        before,now,after = (frames[k] for k in (i-1,i,i+1))
        common = before[0] & after[0]
        stable_pixels = int(common.sum())
        if stable_pixels < 500:
            continue
        retained = common & now[0]
        area_loss = 1-float(retained.sum())/stable_pixels
        luminance_delta = 0.
        if retained.sum() >= 500:
            baseline = (before[1][retained].astype(np.float32)+after[1][retained])/2
            luminance_delta = abs(float(np.median(now[1][retained]-baseline)))
        if area_loss > .15 or luminance_delta > 15.:
            flags.append(dict(frame=i,blue_area_loss=round(area_loss,3),
                              luminance_difference=round(luminance_delta,2)))
    return dict(session=episode.name,contact_onset_frames=onsets,frames_checked=len(frames),
                flagged_frames=flags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--old",type=Path)
    parser.add_argument("--scan-collection",action="store_true")
    parser.add_argument("--camera",default="video.mp4",choices=(
        "video.mp4","video_left_front.mp4","video_right_front.mp4",
        "video_left_wrist.mp4","video_right_wrist.mp4"))
    args = parser.parse_args()
    if args.scan_collection:
        results = [contact_scan(marker.parent,args.camera)
                   for marker in sorted(args.episode.glob("session_*/acceptance.json"))]
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(results,indent=2)+"\n")
        print(f"Scanned {len(results)} episodes. Flagged {sum(bool(row['flagged_frames']) for row in results)}.")
    else:
        review(args.episode,args.output,args.old,args.camera)
