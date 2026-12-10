"""Require task success and synchronized, finalized three-camera recordings."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path

def recorded_success(directory):
    directory = Path(directory)
    required = ('result.json', 'trajectory.jsonl', 'video_frames.jsonl', 'video.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4')
    if not all(((directory / name).is_file() and (directory / name).stat().st_size for name in required)):
        return False
    try:
        result = _public_loads((directory / 'result.json').read_text())
        cameras = result.get('camera_videos', {})
        counts = [cameras.get(name, {}).get('frames', 0) for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')]
        return bool(result.get('success') and min(counts) > 0 and (len(set(counts)) == 1))
    except (ValueError, TypeError, OSError):
        return False
