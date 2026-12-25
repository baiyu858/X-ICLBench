"""Extract evidence from the preview site's frozen Clean session index."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/nas/ouziyi/datasets")


def main():
    cv2.setNumThreads(1)
    sources = json.loads((ROOT / "reference/catalog_clean.json").read_text())["sessions"]
    folder = ROOT / "reference/frames"
    folder.mkdir(exist_ok=True)
    panels = []
    records = []
    for source in sources:
        stream, = source["streams"]
        video = DATA / stream["files"][0]
        if video.stat().st_size != stream["bytes"]:
            raise ValueError(f"Preview source size changed: {video}")
        metadata = json.loads((DATA / source["instruction_source"]).read_text())
        capture = cv2.VideoCapture(str(video))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = [round((count - 1) * fraction) for fraction in (0, .25, .5, .75, 1)]
        tiles = []
        try:
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Could not decode {video} frame {index}")
                tiles.append(cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA))
                if index == indices[0] and not cv2.imwrite(str(folder / f"{source['session']}.jpg"), frame):
                    raise OSError(f"Could not save {source['session']}")
        finally:
            capture.release()
        row = np.hstack(tiles)
        cv2.putText(row, source["session"], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
        panels.append(row)
        records.append({
            "session": source["session"], "preview_id": source["id"],
            "video": str(video), "seed": 18000 + int(source["session"].split("_")[-1]),
            "reference_frames": indices, "capture_layout_id": metadata["collection"]["layout_id"],
            "object_set_id": metadata["collection"]["object_set_id"],
            "status": "frames_extracted",
        })
    for offset in range(0, len(panels), 10):
        path = ROOT / "reports" / f"reference_{offset:03d}.jpg"
        if not cv2.imwrite(str(path), np.vstack(panels[offset:offset + 10])):
            raise OSError(path)
    (ROOT / "reference/observations.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Extracted reference frames for {len(records)} sessions")


if __name__ == "__main__":
    main()
