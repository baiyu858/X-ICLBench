"""Build a review sheet from the matching human and simulated head views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from laptop_replay import physical_result, read_trace
from register_clean import digest

ROOT = Path(__file__).resolve().parents[2]


def sample(path, frames):
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        images = []
        for frame in frames:
            video.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = video.read()
            if not ok:
                raise ValueError(f"Unreadable frame {frame} in {path}")
            height, width = image.shape[:2]
            scale = min(320 / width, 240 / height)
            scaled = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((240, 320, 3), dtype=np.uint8)
            top = (240 - scaled.shape[0]) // 2
            left = (320 - scaled.shape[1]) // 2
            canvas[top:top + scaled.shape[0], left:left + scaled.shape[1]] = scaled
            images.append(canvas)
        return images
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--human-frames", type=int, nargs=3, required=True,
                        metavar=("CLOSED", "OPEN", "RECLOSED"))
    args = parser.parse_args()
    source = args.episode.resolve()
    source.relative_to(ROOT)
    meta = json.loads((source / "layout.json").read_text())["_icl018"]
    report = json.loads((source / "diagnostic.json").read_text())
    rows = read_trace(source / "trajectory.jsonl", report["physics_dt_s"])
    physics = physical_result(rows, report["physics_dt_s"])
    peak = physics["peak_step"]
    with (source / "video_frames.jsonl").open() as stream:
        timeline = [json.loads(line) for line in stream]
    open_frame = min(timeline, key=lambda row: abs(row["step"] - peak))["frame"]
    sim_frames = 0, open_frame, timeline[-1]["frame"]
    reference = ROOT / "reference"
    if meta.get("profile") == "hard":
        reference /= "hard"
    observations = json.loads((reference / "observations.json").read_text())
    human, = (item for item in observations if item["session"] == meta["session"])
    cached = reference / "video_cache" / f"{meta['session']}.mp4"
    human_images = sample(cached if cached.is_file() else Path(human["video"]), args.human_frames)
    simulation_images = sample(source / "video.mp4", sim_frames)
    review_dir = source / "comparison"
    review_dir.mkdir(exist_ok=True)
    if not cv2.imwrite(str(review_dir / "head_views.jpg"),
                       np.vstack((np.hstack(human_images), np.hstack(simulation_images)))):
        raise ValueError("Could not write comparison sheet")
    candidate = {
        "human_preview_id": human["preview_id"], "human_frames": args.human_frames,
        "simulation_frames": sim_frames, "simulation_head_sha256": digest(source / "video.mp4"),
        "image": "head_views.jpg", "passed": None, "observations": "",
    }
    (review_dir / "candidate.json").write_text(json.dumps(candidate, indent=2) + "\n")


if __name__ == "__main__":
    main()
