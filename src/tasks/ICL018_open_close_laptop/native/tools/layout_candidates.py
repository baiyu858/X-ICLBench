"""Measure each closed lid before contact and preserve the image evidence."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Lid corners read from 224×126 review tiles with weak or merged boundaries.
REVIEW_CORNERS = {
    "session_032": [(18, 57), (87, 57), (88, 105), (11, 107)],
    "session_050": [(87, 69), (156, 52), (168, 98), (95, 115)],
    "session_057": [(142, 39), (204, 72), (183, 116), (117, 80)],
    "session_061": [(127, 64), (200, 61), (205, 112), (129, 115)],
    "session_062": [(135, 46), (202, 72), (187, 117), (116, 86)],
}


def measure(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(smooth, 10, 34)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        center, sides, angle = cv2.minAreaRect(contour)
        short, long = sorted(sides)
        if not (205 < short < 330 and 340 < long < 480 and 1.25 < long / short < 1.7):
            continue
        fill = cv2.contourArea(contour) / (short * long)
        if fill < .8:
            continue
        candidates.append((fill, center, sides, angle))
    if not candidates:
        for cutoff in range(55, 151, 5):
            mask = (smooth < cutoff).astype(np.uint8)
            mask[:36] = mask[712:] = 0
            mask[:, :22] = mask[:, 1260:] = 0
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
            regions, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in regions:
                center, sides, angle = cv2.minAreaRect(contour)
                short, long = sorted(sides)
                if not (205 < short < 330 and 340 < long < 480 and 1.25 < long / short < 1.75):
                    continue
                fill = cv2.contourArea(contour) / (short * long)
                if fill >= .8:
                    candidates.append((fill, center, sides, angle))
    if not candidates:
        raise ValueError("Closed lid rectangle was not isolated")
    _, center, sides, angle = max(candidates)
    corners = cv2.boxPoints((center, sides, angle))
    return center, max(sides), angle if sides[0] >= sides[1] else angle - 90, corners


def main():
    cv2.setNumThreads(1)
    source = json.loads((ROOT / "reference/observations.json").read_text())
    output = []
    panels = []
    for row in source:
        frame = cv2.imread(str(ROOT / "reference/frames" / f"{row['session']}.jpg"))
        record = {"session": row["session"], "preview_id": row["preview_id"], "seed": row["seed"]}
        try:
            review = REVIEW_CORNERS.get(row["session"])
            if review is None:
                center, long_side, yaw, corners = measure(frame)
            else:
                corners = np.array(review, dtype=np.float32) * (1280 / 224)
                center, sides, angle = cv2.minAreaRect(corners)
                long_side = max(sides)
                yaw = angle if sides[0] >= sides[1] else angle - 90
            record.update(center_px=tuple(float(x) for x in center), long_side_px=long_side, lid_axis_deg=yaw,
                          corners_px=corners.tolist(), status="candidate",
                          source="visual_annotation" if review else "rectangle_fit")
            cv2.polylines(frame, [np.rint(corners).astype(np.int32)], True, (0, 240, 255), 5)
        except ValueError as exc:
            record.update(status="needs_annotation", reason=str(exc))
        output.append(record)
        tile = cv2.resize(frame, (224, 126))
        cv2.putText(tile, row["session"][-3:], (8, 20), 0, .6, (0, 255, 255), 1)
        panels.append(tile)
    for start in range(0, len(panels), 25):
        grid = np.vstack([np.hstack(panels[offset:offset + 5]) for offset in range(start, start + 25, 5)])
        cv2.imwrite(str(ROOT / "reports" / f"layout_candidate_{start:03d}.jpg"), grid)
    (ROOT / "reference/layout_candidates.json").write_text(json.dumps(output, indent=2) + "\n")
    print(sum(r["status"] == "candidate" for r in output), "/", len(output))


if __name__ == "__main__":
    main()
