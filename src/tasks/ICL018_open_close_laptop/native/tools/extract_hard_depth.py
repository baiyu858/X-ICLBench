"""Verify human Hard table geometry and clutter positions using aligned depth."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

from export_clean import write_json

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_TOOLS = ROOT.parent / "ICL007_dump_bin_bigbin" / "tools"
sys.path.insert(0, str(REFERENCE_TOOLS))
from extract_human_layouts import table_geometry, table_point


def measure(layout_file):
    source = json.loads(layout_file.read_text())["_icl018"]
    folder = Path(source["video"]).parents[1]
    intrinsics = json.loads((folder / "head/intrinsics.json").read_text())["color"]["k"]
    inverse_k = np.linalg.inv(intrinsics)
    with pq.ParquetFile(folder / "depth.parquet") as parquet:
        row = next(parquet.iter_batches(batch_size=1, row_groups=[0])).to_pylist()[0]
    if (row["cam_name"], row["frame_idx"], row["depth_dtype"], row["aligned_depth_to_color"]) != (
            "head", 0, "uint16", True):
        raise ValueError(f"Expected first-frame aligned head depth in {folder}")
    height, width = row["depth_height"], row["depth_width"]
    depth = np.frombuffer(row["depth_data"], dtype="<u2").reshape(height, width)
    scale = row["depth_scale_m"]
    excluded = np.zeros_like(depth, np.uint8)
    cv2.fillConvexPoly(excluded, np.rint(source["corners_px"]).astype(np.int32), 1)
    excluded = cv2.dilate(excluded, np.ones((29, 29), np.uint8))
    plane_excluded = excluded.copy()
    for anchor in source["clutter_observations"]:
        cv2.circle(plane_excluded, tuple(anchor["center_px"]), 44, 1, -1)
    table_depth = np.where(plane_excluded, 0, depth)
    normal, offset, right, away, support = table_geometry(table_depth, scale, inverse_k, ())
    ray = inverse_k.T @ normal
    above_table = (ray[1] * np.arange(height)[:, None] + ray[0] * np.arange(width) + ray[2]) * depth * scale - offset
    mask = ((above_table > .009) & (above_table < .145)
            & (depth * scale > .30) & (excluded == 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = [(uv, int(area)) for uv, area in zip(centers[1:], stats[1:, cv2.CC_STAT_AREA])
                  if 180 <= area <= 43000]
    anchors = source["clutter_observations"]
    origin = table_point((width / 2, height / 2), inverse_k, normal, offset)
    basis = np.stack((right, away))

    def metric(uv):
        return (basis @ (table_point(uv, inverse_k, normal, offset) - origin)).tolist()

    matches = []
    if candidates and anchors:
        targets = np.asarray([anchor["center_px"] for anchor in anchors])
        regions = np.asarray([uv for uv, _ in candidates])
        distances = np.linalg.norm(targets[:, None] - regions[None, :], axis=-1)
        costs = np.column_stack((distances, np.full((len(anchors), len(anchors)), 38.)))
        for a, b in zip(*linear_sum_assignment(costs)):
            if b < len(candidates) and distances[a, b] < 38.:
                uv, area = candidates[b]
                matches.append(dict(asset_id=anchors[a]["asset_id"], center_px=uv.tolist(),
                                    anchor_px=anchors[a]["center_px"], area_px=area,
                                    table_xy_m=metric(uv), pixel_distance=float(distances[a, b])))
    return dict(session=source["session"], preview_id=source["preview_id"], depth_frame=0,
                plane_inlier_fraction=support, normal=normal.tolist(), offset=offset,
                laptop_table_xy_m=metric(source["center_px"]), matched_clutter=matches,
                depth_components=[dict(center_px=uv.tolist(), area_px=area, table_xy_m=metric(uv))
                                  for uv, area in candidates])


def main():
    cv2.setNumThreads(1)
    def report(path):
        try:
            result = measure(path)
        except (OSError, ValueError) as error:
            result = dict(session=path.stem, error=str(error))
        print(path.stem, len(result.get("matched_clutter", [])), result.get("error", ""), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(report, sorted((ROOT / "layouts/hard").glob("session_*.json"))))
    write_json(ROOT / "reference/hard/depth_observations.json", rows)


if __name__ == "__main__":
    main()
