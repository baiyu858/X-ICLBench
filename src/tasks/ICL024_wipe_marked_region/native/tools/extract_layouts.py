"""Recover the cloth and individual marks from each clean human recording."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
cv2.setNumThreads(1)


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def initial_frame(clip):
    cap = cv2.VideoCapture(str(clip))
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"No initial RGB frame in {clip}")
        return frame
    finally:
        cap.release()


def table_plane(path, camera):
    row = next(pq.ParquetFile(path).iter_batches(batch_size=1)).to_pylist()[0]
    if row["frame_idx"] != 0 or not row["aligned_depth_to_color"]:
        raise ValueError(f"Expected aligned depth at frame zero in {path}")
    depth = np.frombuffer(row["depth_data"], dtype="<u2").reshape(
        row["depth_height"], row["depth_width"])
    u, v = np.meshgrid(np.arange(170, 1100, 15), np.arange(140, 675, 15))
    d = depth[v, u] * row["depth_scale_m"]
    valid = (d > .2) & (d < 2.5)
    rays = np.stack(((u-camera["ppx"])/camera["fx"],
                     (v-camera["ppy"])/camera["fy"], np.ones(u.shape)), axis=-1)
    cloud = rays[valid] * d[valid, None]
    inliers = cloud
    for _ in range(5):
        center = np.median(inliers, axis=0)
        normal = np.linalg.svd(inliers - center, full_matrices=False)[2][-1]
        if normal[2] > 0:
            normal = -normal
        residual = np.abs((cloud - center) @ normal)
        inliers = cloud[residual < max(.004, np.quantile(residual, .65))]
    x_axis = np.array([1., 0., 0.]) - normal[0] * normal
    x_axis /= np.linalg.norm(x_axis)
    basis = np.stack((x_axis, np.cross(normal, x_axis)))
    return normal, float(center @ normal), basis, float(np.median(residual))


def project(pixels, camera, normal, offset, basis):
    u, v = np.asarray(pixels).T
    rays = np.stack(((u-camera["ppx"])/camera["fx"],
                     (v-camera["ppy"])/camera["fy"], np.ones_like(u)), axis=-1)
    return (rays * (offset / (rays @ normal))[..., None]) @ basis.T


def contours(mask, minimum, maximum):
    result, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [shape for shape in result if minimum <= cv2.contourArea(shape) <= maximum]


def detect(frame, background):
    h, s, v = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    blue = ((h >= 88) & (h <= 126) & (s >= 92) & (v <= 175)).astype("uint8")
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cloth = max(contours(blue, 4000, 120000), key=cv2.contourArea)
    cloth_mask = np.zeros_like(v)
    cv2.drawContours(cloth_mask, [cloth], -1, 1, thickness=cv2.FILLED)
    cloth_mask = cv2.dilate(cloth_mask, np.ones((13, 13), np.uint8))
    roi = np.zeros_like(v)
    cv2.fillConvexPoly(roi, np.array([(76, 58), (1193, 58), (1279, 699),
                                      (0, 699)], dtype=np.int32), 1)
    dark = ((background.astype(np.int16) - v > 35) & (v < 113)
            & (roi > 0) & (cloth_mask == 0))
    dark = cv2.morphologyEx(dark.astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    spots = contours(dark, 55, 6500)
    return cloth, sorted(spots, key=lambda shape: cv2.boundingRect(shape)[:2])


def main():
    catalog = load(ROOT / "inputs/catalog.json")
    evidence = ROOT / "reports/layout_overlays"
    evidence.mkdir(exist_ok=True)
    rows = []
    errors = {}
    for session in catalog["sessions"]:
        clip = Path(catalog["root"]) / session["streams"][0]["files"][0]
        frame = initial_frame(clip)
        rows.append((session, clip, frame))
    background = np.median(np.stack([
        cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2] for _, _, frame in rows
    ]), axis=0).astype("uint8")
    count = 0
    for session, clip, frame in rows:
        key = session["session"]
        try:
            camera = load(clip.parent / "intrinsics.json")["color"]
            depth = clip.parent.parent / "depth.parquet"
            normal, offset, basis, error = table_plane(depth, camera)
            calibration = camera, normal, offset, basis
            anchor_pixel = (640, 440)
            anchor = project(anchor_pixel, *calibration)
            cloth, spots = detect(frame, background)
            if key == "session_039":
                # The black mark at the left border stays in the final frame.
                spots = [shape for shape in spots if cv2.boundingRect(shape)[0] >= 35]
            if not spots:
                raise ValueError("No marks detected")
            box = cv2.boxPoints(cv2.minAreaRect(cloth))
            box_xy = project(box, *calibration) - anchor
            edges = np.roll(box_xy, -1, axis=0) - box_xy
            dimensions = np.linalg.norm(edges, axis=1)
            axis = edges[np.argmax(dimensions)]
            yaw = (np.arctan2(axis[1], axis[0]) + np.pi/2) % np.pi - np.pi/2
            polygons = []
            for mark in spots:
                simplified = cv2.approxPolyDP(mark, 1.6, True)[:, 0, :]
                if len(simplified) >= 3:
                    polygons.append((project(simplified, *calibration) - anchor).tolist())
            if not polygons:
                raise ValueError("No usable mark polygons")
            save(ROOT / "layouts" / f"{key}.json", dict(
                session=key, source_id=session["id"], source_stream=session["streams"][0]["id"],
                source_path=str(clip), source_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),
                frame_idx=0, seed=24000+int(key[-3:]), anchor_pixel=anchor_pixel,
                table_plane_normal=normal.tolist(), table_plane_offset_m=offset,
                tabletop_median_residual_m=error, cloth_center_m=box_xy.mean(axis=0).tolist(),
                cloth_dimensions_m=sorted(dimensions[0:2], reverse=True), cloth_yaw_rad=float(yaw),
                mark_polygons_m=polygons))
            cv2.polylines(frame, [np.int32(box)], True, (0, 240, 0), 3)
            cv2.drawContours(frame, spots, -1, (0, 240, 255), 3)
            cv2.putText(frame, f"{key}: {len(polygons)} marks", (32, 55), 0, 1.4, (0, 240, 255), 3)
            cv2.imwrite(str(evidence / f"{key}.jpg"), cv2.resize(frame, (640, 360)))
            count += 1
        except (OSError, ValueError, cv2.error) as exc:
            errors[key] = str(exc)
    save(ROOT / "reports/layout_extraction.json", dict(extracted=count, errors=errors))
    print(f"Extracted {count}/75 source layouts; errors: {errors}")


if __name__ == "__main__":
    main()
