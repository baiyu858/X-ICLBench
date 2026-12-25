"""Extract table-relative reference layouts from the original ICL007 RGB-D data."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
HUMAN = Path("/nas/ouziyi/datasets/ICL007_dump_bin_bigbin/clean")
SEED_OFFSET = 70000


def table_geometry(depth, scale, inverse_k, centers):
    # The visible tabletop includes the central region of the static head frame.
    y, x = np.mgrid[175:615:8, 215:1050:8].reshape(2, -1)
    keep = depth[y, x] > 0
    for center in centers:
        keep &= (x - center[0]) ** 2 + (y - center[1]) ** 2 > 115 ** 2
    x, y = x[keep], y[keep]
    points = (np.column_stack((x, y, np.ones(len(x)))) @ inverse_k.T
              * (depth[y, x] * scale)[:, None])
    if len(points) < 100:
        raise ValueError("Too few valid tabletop depth samples")
    rng = np.random.default_rng(7)
    triplets = points[rng.integers(len(points), size=(80, 3))]
    normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-8
    normals = normals[valid] / lengths[valid, None]
    offsets = np.sum(normals * triplets[valid, 0], axis=1)
    inliers = np.abs(points @ normals.T - offsets) < 0.008
    mask = inliers[:, np.argmax(inliers.sum(axis=0))]
    if mask.mean() < 0.65:
        raise ValueError(f"Table fit covers only {mask.mean():.1%} of depth samples")
    samples = points[mask]
    mean = samples.mean(axis=0)
    _, _, axes = np.linalg.svd(samples - mean, full_matrices=False)
    normal = axes[-1]
    if normal[2] > 0:
        normal = -normal
    right = np.array([1., 0., 0.]) - normal * normal[0]
    right /= np.linalg.norm(right)
    away = np.cross(normal, right)
    return normal, float(normal @ mean), right, away, float(mask.mean())


def table_point(pixel, inverse_k, normal, offset):
    ray = inverse_k @ [pixel[0], pixel[1], 1.]
    return ray * (offset / (normal @ ray))


def extract(session, source_color, centers, panel, *, human=HUMAN, seed_offset=SEED_OFFSET,
            recover_depth=False, reference_plane=None):
    folder = human / session
    videos = sorted((folder / "head").glob("chunk_*.mp4"))
    video = cv2.VideoCapture(str(videos[0]))
    ok, frame = video.read()
    video.release()
    if not ok:
        raise ValueError("Cannot decode first video frame")
    info = json.loads((folder / "head/intrinsics.json").read_text())
    height, width = frame.shape[:2]
    centers = centers * [width / 256, height / 144]
    inverse_k = np.linalg.inv(info["color"]["k"])
    if reference_plane is None:
        with pq.ParquetFile(folder / "depth.parquet") as parquet:
            for group in range(parquet.num_row_groups if recover_depth else 1):
                try:
                    depth_row, = next(parquet.iter_batches(batch_size=1, row_groups=[group])).to_pylist()
                    break
                except OSError:
                    if group == parquet.num_row_groups - 1 or not recover_depth:
                        raise
        if (depth_row["cam_name"], depth_row["depth_dtype"], depth_row["depth_width"],
            depth_row["depth_height"], depth_row["aligned_depth_to_color"]) != (
                "head", "uint16", width, height, True):
            raise ValueError("Depth does not match RGB geometry")
        if not recover_depth and depth_row["frame_idx"] != 0:
            raise ValueError("Expected first depth frame")
        depth = np.frombuffer(depth_row["depth_data"], dtype="<u2").reshape(height, width)
        normal, offset, right, away, support = table_geometry(
            depth, depth_row["depth_scale_m"], inverse_k, centers
        )
        plane = dict(normal=normal.tolist(), offset=offset, right=right.tolist(), away=away.tolist(),
                     support=support, session=session, frame_idx=depth_row["frame_idx"],
                     intrinsics=info["color"]["k"])
    else:
        plane = reference_plane
        if not np.allclose(info["color"]["k"], plane["intrinsics"], atol=.02, rtol=0):
            raise ValueError("Fallback table plane uses different camera intrinsics")
        normal, right, away = (np.asarray(plane[k]) for k in ("normal", "right", "away"))
        offset, support = plane["offset"], plane["support"]
    origin = table_point((width / 2, height / 2), inverse_k, normal, offset)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    roles = {}
    for role, center, color in zip(
        ("source", "target"), centers,
        (source_color, "ivory" if source_color == "green" else "green"),
        strict=True,
    ):
        point = table_point(center, inverse_k, normal, offset)
        x, y = center.astype(int)
        hue, saturation, value = cv2.split(hsv[y-25:y+25, x-25:x+25])
        red = ((hue < 12) | (hue >= 170)) & (saturation > 135) & (value > 65)
        roles[role] = {
            "appearance": color,
            "center_px": center.tolist(),
            "table_xy_m": ((point - origin) @ np.stack((right, away)).T).tolist(),
            "center_patch_red_fraction": float(red.mean()),
        }
        marker = (0, 100, 255) if role == "source" else (0, 240, 60)
        cv2.drawMarker(frame, (x, y), marker, cv2.MARKER_CROSS, 32, 4)
    if panel is not None:
        tile = cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, session[-3:], (5, 18), 0, .55, (255, 255, 255), 1, cv2.LINE_AA)
        row, col = divmod(int(session[-3:]) % 25, 5)
        panel[row*144:(row+1)*144, col*256:(col+1)*256] = tile
    source, target = roles["source"], roles["target"]
    return {
        "session_id": session,
        "candidate_episode_id": session.replace("session_", "episode"),
        "seed": seed_offset + int(session[-3:]),
        "video": str(videos[0]),
        "frame_idx": 0,
        **({"table_plane": plane} if recover_depth else {}),
        "rgb_size_wh": [width, height],
        "containers": roles,
        "material_visual": "red_liquid",
        "center_distance_m": float(np.linalg.norm(
            np.subtract(source["table_xy_m"], target["table_xy_m"])
        )),
        "plane_inlier_fraction": support,
        "review_source": source["center_patch_red_fraction"] < 0.4
                         or target["center_patch_red_fraction"] > 0.4,
        "review_initial_grasp": session in {"session_009", "session_058"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contact-sheets", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    panels = [np.zeros((720, 1280, 3), np.uint8) for _ in range(3)] if args.contact_sheets else None
    records = []
    for line in (ROOT / "layouts/human_centers.tsv").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        session, source_color, *coordinates = line.split()
        centers = np.array(coordinates, dtype=float).reshape(2, 2)
        panel = panels[int(session) // 25] if panels is not None else None
        records.append(extract(f"session_{session}", source_color, centers, panel))
    expected = {folder.name for folder in HUMAN.glob("session_*") if folder.is_dir()}
    actual = {item["session_id"] for item in records}
    if len(records) != len(actual) or actual != expected:
        raise ValueError(f"Human session mismatch. Missing {expected - actual}, extra {actual - expected}")
    payload = {
        "task_id": "ICL007",
        "profile": "clean",
        "status": "human_reference_pending_simulation_registration",
        "method": "Reviewed RGB apparent centers intersected with a robust aligned-depth tabletop plane.",
        "coordinates": "Human table tangent plane. Origin at image-center ray, +x image right, +y away.",
        "limitations": "Center rays have perspective bias from rim height. Sim-world registration and vessel dimensions are pending.",
        "records": records,
    }
    output = ROOT / "layouts/human_layouts.json"
    staging = output.with_suffix(".tmp")
    staging.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    staging.replace(output)
    if panels is not None:
        for i, panel in enumerate(panels):
            path = ROOT / f"reports/human_review_{i}.jpg"
            if not cv2.imwrite(str(path), panel):
                raise OSError(f"Could not save {path}")
    print(f"Extracted {len(records)} human layouts")


if __name__ == "__main__":
    main()
