"""Independent verification of task events, five RGB-D streams and layout diversity."""
from collections import Counter
import json
from itertools import combinations
import math
from pathlib import Path
import subprocess

from layouts import COLORS, digest

def read(path):
    return json.loads(path.read_text())

def check_visual(path, layout, events):
    """Confirm the recorded head view actually shows and then hides the colors."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    profile = layout["profile"]["profile"]["camera"]
    width, height = profile["resolution"]
    cover = next(e["frame"] for e in events if e["event"] == "all_cups_covering") - 3
    final = events[-1]["frame"] - 3
    selected = f"select=eq(n\\,0)+eq(n\\,{cover})+eq(n\\,{final})"
    data = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path / "video.mp4"),
         "-vf", selected, "-vsync", "0", "-frames:v", "3",
         "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        timeout=90,
    )
    frames = np.frombuffer(data, dtype=np.uint8).reshape(3, height, width, 3)
    orientation = Rotation.from_quat(np.roll(profile["quaternion_wxyz"], -1))
    focal_x = width * profile["focal_length_mm"] / profile["horizontal_aperture_mm"]
    focal_y = height * profile["focal_length_mm"] / profile["vertical_aperture_mm"]
    counts = {}
    for index, color in enumerate(COLORS):
        xyz = np.asarray(layout["actual"][color]["position"])
        x, y, z = orientation.inv().apply(xyz - np.asarray(profile["position"]))
        if z >= 0:
            raise ValueError(f"{color} is behind the head camera")
        col, row = np.rint((width / 2 + focal_x * x / -z, height / 2 - focal_y * y / -z)).astype(int)
        if not (11 <= col < width - 11 and 11 <= row < height - 11):
            raise ValueError(f"{color} is partly outside the head frame")
        patch = frames[:, row-10:row+11, col-10:col+11, :].astype(np.int16)
        dominant = patch[...,index] - np.max(np.delete(patch,index,axis=-1), axis=-1)
        values = (dominant > (49 if color == "red" else 26)).sum(axis=(1,2)).tolist()
        if min(values[0],values[2]) < 25 or values[1] > .20 * values[0]:
            raise ValueError(f"{color} visibility failed before/covered/after: {values}")
        counts[color] = values
    return counts

def episode(path):
    from task_packages.T32_sort_blocks_size.tools.t32_dataset import validate_modalities
    layout = read(path / "layout.json")
    result = read(path / "result.json")
    status = read(path / "worker_status.json")
    seed = read(path / "seed.json")
    sha = layout.pop("sha256")
    if sha != digest(layout) or sha != result["layout_sha256"]:
        raise ValueError("Layout checksum mismatch")
    source = layout["source"]
    if seed["seed"] != source["seed"] or seed["slot"] != source["slot"]:
        raise ValueError("Seed/slot mismatch")
    if status["status"] != 0 or not result["success"] or result["reward"] != [1.0]:
        raise ValueError("Simulation did not pass")
    events = result["events"]
    if [e["color"] for e in events if e["event"] == "cover"] != source["color_order_left_to_right"]:
        raise ValueError("Cover sequence differs from the layout")
    if [e["color"] for e in events if e["event"] == "first_reveal"] != list(COLORS):
        raise ValueError("Wrong first-reveal sequence")
    covered = next(e["frame"] for e in events if e["event"] == "all_cups_covering")
    first_reveal = next(e["frame"] for e in events if e["event"] == "first_reveal")
    if first_reveal <= covered or events[-1]["event"] != "stable_final":
        raise ValueError("Missing complete cover/hold/reveal/final sequence")
    evidence = [json.loads(line) for line in (path / "trajectory.jsonl").open()]
    if len(evidence) != result["video_frames"]:
        raise ValueError("Missing physics pose evidence")
    full = [r for r in evidence if r["phase"] == "memory_hold"]
    if len(full) < 15 or any(set(r["covered"]) != set(COLORS) for r in full):
        raise ValueError("Fully covered state did not persist through observation hold")
    modalities = validate_modalities(path, result)
    hard = {}
    if "hard_scene" in result:
        from hard import validate_episode
        hard = validate_episode(path,result,source["slot"])
        visibility = hard["head_object_pixels"]
    else:
        visibility = check_visual(path, layout, events)
    if hard:
        from video_writer import load_pyav
        from hard import ROOT
        av=load_pyav(ROOT)
        videos=sorted(path.glob("video*.mp4"))
        if len(videos)!=5:
            raise ValueError("Hard must contain all five videos")
        for video in videos:
            with av.open(str(video)) as container:
                stream=container.streams.video[0]
                stream.codec_context.thread_count=1
                stream.codec_context.options={"err_detect":"explode"}
                if (stream.average_rate!=30 or stream.width!=640 or stream.height!=480 or
                        sum(1 for _ in container.decode(stream))!=result["video_frames"]):
                    raise ValueError(f"Hard RGB stream is incomplete: {video}")
    else:
        for video in path.glob("video*.mp4"):
            subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-xerror", "-i", str(video),
                            "-map", "0:v:0", "-f", "null", "-"], check=True)
    return {"slot": source["slot"], "seed": source["seed"], "family": source["family"],
            "layout_sha256": sha, "layout": layout["actual"],
            "color_order": source["color_order_left_to_right"], "head_color_pixels": visibility, **modalities, **hard}

def diversity(rows):
    if len(rows) != 75 or {r["slot"] for r in rows} != set(range(75)):
        raise ValueError("Expected exactly 75 unique validated slots")
    if len({r["seed"] for r in rows}) != 75 or len({r["layout_sha256"] for r in rows}) != 75:
        raise ValueError("Duplicate seed or layout")
    colors = Counter(tuple(r["color_order"]) for r in rows)
    families = Counter(r["family"] for r in rows)
    if min(families.values()) != 15 or len(families) != 5 or len(colors) != 6 or min(colors.values()) < 11:
        raise ValueError(f"Layout coverage incomplete: {families}, {colors}")
    angles, spacing, centers, offsets = [], [], [], []
    positions = []
    for row in rows:
        xyz = {name: item["position"] for name, item in row["layout"].items()}
        blocks = sorted((xyz[color][:2] for color in COLORS), key=lambda xy: xy[0])
        x, y = blocks[0]
        a, b = blocks[-1]
        angles.append(math.degrees(math.atan2(b - y, a - x)))
        spacing.append(math.dist(blocks[0], blocks[-1]))
        centers.append([sum(point[i] for point in blocks) / 3 for i in (0, 1)])
        offsets.append(sum(xyz[f"cup{i}"][1] for i in range(3)) / 3)
        positions.append(blocks + sorted(xyz[f"cup{i}"][:2] for i in range(3)))
    def span(values):
        return max(values) - min(values)
    minimum_rms = min(math.sqrt(sum(math.dist(a, b) ** 2 for a, b in zip(u, v)) / 6)
                      for u, v in combinations(positions, 2))
    metrics = {"angle_span_deg": span(angles), "row_width_span_m": span(spacing),
               "block_center_x_span_m": span([p[0] for p in centers]),
               "block_center_y_span_m": span([p[1] for p in centers]),
               "cup_center_y_span_m": span(offsets), "pairwise_minimum_rms_m": minimum_rms}
    for name, value in {"angle_span_deg": 40, "row_width_span_m": .065,
                        "block_center_x_span_m": .085, "block_center_y_span_m": .090,
                        "cup_center_y_span_m": .085, "pairwise_minimum_rms_m": .005}.items():
        if metrics[name] < value:
            raise ValueError(f"Layout diversity under {name}: {metrics[name]}")
    return {"families": dict(families), "color_orders": {"-".join(k):v for k,v in colors.items()}, **metrics}
