"""Measure the initial bottle pose in the indexed ICL016 RGB recordings."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path("/nas/ouziyi/datasets")
REVIEWED_CAPS = {"session_017": (496, 380), "session_038": (816, 612)}


def detect(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    red = (((hue <= 12) | (hue >= 170)) & (sat > 105) & (val > 45)).astype("uint8")
    red[:100] = red[660:] = 0
    count, ids, stats, centers = cv2.connectedComponentsWithStats(red)
    labels = [i for i in range(1, count) if 120 <= stats[i, 4] <= 12000]
    if not labels:
        raise ValueError("No red label")
    label_id = max(labels, key=lambda i: stats[i, 4])
    label = centers[label_id]
    yy, xx = np.ogrid[: frame.shape[0], : frame.shape[1]]
    distance = np.hypot(xx - label[0], yy - label[1])
    dark = ((val < 93) & (distance > 28) & (distance < 180)).astype("uint8")
    count, _, cap_stats, cap_centers = cv2.connectedComponentsWithStats(dark)
    candidates = []
    for i in range(1, count):
        _, _, w, h, area = cap_stats[i]
        radius = np.linalg.norm(cap_centers[i] - label)
        if 55 < area < 1800 and min(w, h) >= 6 and max(w, h) <= 64:
            score = np.log(area) + area / (w * h) - abs(radius - 95) / 60
            candidates.append((score, i))
    if not candidates:
        raise ValueError("No dark cap")
    candidates.sort(reverse=True)
    cap = cap_centers[candidates[0][1]]
    return label, cap


def main():
    cv2.setNumThreads(1)
    catalog = json.loads((ROOT / "layouts/human_catalog.json").read_text())
    sessions = sorted(catalog["sessions"], key=lambda entry: entry["session"])
    assert len({row["session"] for row in sessions}) == len(sessions) == 100
    records = []
    panels = [np.zeros((900, 1600, 3), np.uint8) for _ in range(4)]
    for i, entry in enumerate(sessions):
        session = entry["session"]
        stream, = entry["streams"]
        video = DATA / stream["files"][0]
        record = dict(session_id=session, preview_id=entry["id"], video=str(video),
                      seed=16000 + int(session[-3:]), frame_index=0)
        records.append(record)
        capture = cv2.VideoCapture(str(video))
        ok, frame = capture.read()
        capture.release()
        try:
            if not ok:
                raise ValueError("Could not decode initial frame")
            label, cap = detect(frame)
            if session in REVIEWED_CAPS:
                cap = np.array(REVIEWED_CAPS[session], dtype=float)
            direction = cap - label
            record.update(label_px=label.tolist(), cap_px=cap.tolist(),
                          bottle_axis_image_rad=float(np.arctan2(direction[1], direction[0])),
                          video_bytes=video.stat().st_size,
                          catalog_bytes=stream["bytes"], status="reviewed",
                          manual_cap_correction=session in REVIEWED_CAPS)
            if record["video_bytes"] != stream["bytes"]:
                raise ValueError("Catalog and local video sizes differ")
            points = [tuple(np.rint(p).astype(int)) for p in (label, cap)]
            cv2.arrowedLine(frame, *points, (0, 220, 255), 4)
            cv2.drawMarker(frame, points[0], (0, 255, 0), cv2.MARKER_CROSS, 26, 4)
        except ValueError as exc:
            record.update(status="review_required", reason=str(exc))
        tile = cv2.resize(frame, (320, 180)) if ok else np.zeros((180, 320, 3), np.uint8)
        cv2.putText(tile, session, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (64, 220, 255), 1)
        row, col = divmod(i % 25, 5)
        panels[i // 25][row*180:(row+1)*180, col*320:(col+1)*320] = tile
    for i, panel in enumerate(panels):
        if not cv2.imwrite(str(ROOT / f"reports/layout_review_{i}.jpg"), panel):
            raise OSError("Could not save layout review")
    outfile = ROOT / "layouts/human_pose_candidates.json"
    temporary = outfile.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, indent=2) + "\n")
    temporary.replace(outfile)
    print(f"{sum(row['status'] == 'reviewed' for row in records)}/{len(records)} reviewed image poses")


if __name__ == "__main__":
    main()
