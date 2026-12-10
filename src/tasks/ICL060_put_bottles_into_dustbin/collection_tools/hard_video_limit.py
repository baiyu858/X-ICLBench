"""Enforce the same duration cap on all five finalized Hard camera streams."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
from pathlib import Path
import subprocess
VIDEO_FILES = ('video.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4', 'video_left_front.mp4', 'video_right_front.mp4')
MAX_VIDEO_SECONDS = 40.0
VIDEO_FPS = 30

def validate_video_limit(directory, frames, seconds=MAX_VIDEO_SECONDS):
    if not math.isfinite(seconds) or not 0 < seconds <= MAX_VIDEO_SECONDS:
        raise ValueError('Hard video limit must be finite and in (0, 40] seconds')
    if not isinstance(frames, int) or not 0 < frames <= int(seconds * VIDEO_FPS):
        raise ValueError('Hard video frame count exceeds duration limit or is empty')
    directory = Path(directory)
    durations = {}
    for name in VIDEO_FILES:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError('Missing or empty Hard camera video: ' + name)
        duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', str(path)], text=True, timeout=30))
        if not math.isfinite(duration) or not 0 < duration <= seconds:
            raise ValueError(f'{name}: encoded duration {duration} exceeds {seconds}s or is invalid')
        durations[name] = duration
    return dict(passed=True, limit_seconds=seconds, fps=VIDEO_FPS, frames=frames, camera_durations_seconds=durations)
