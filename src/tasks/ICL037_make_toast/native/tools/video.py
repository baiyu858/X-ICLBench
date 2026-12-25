"""Spool synchronized frames so codec failures cannot interrupt physics."""
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import time
from contextlib import contextmanager

from shared_runtime import multi_camera_capture
from shared_runtime.tiled_video_capture import RGBVideoRecorder


def completed_video(path, shape, fps, frames):
    height, width, _ = shape
    try:
        result = subprocess.check_output(['/usr/bin/ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-count_packets', '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_packets',
            '-of', 'csv=p=0', str(path)], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return False
    return result.strip() == f'{width},{height},{fps}/1,{frames}'


def validate_rgb(directory, result, expected_frames, fps=30, include_third_person=False):
    files = dict(multi_camera_capture.CAMERA_FILES)
    if include_third_person:
        files.update(multi_camera_capture.THIRD_PERSON_CAMERA_FILES)
    counts = {}
    for name, filename in files.items():
        metadata = result['camera_videos'].get(name, {})
        if metadata != {'file': filename, 'frames': expected_frames}:
            raise ValueError(f'{name}: inconsistent RGB metadata')
        path = directory / filename
        command = ['/usr/bin/ffprobe', '-v', 'error', '-threads', '1', '-select_streams', 'v:0',
                   '-count_frames', '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames',
                   '-of', 'csv=p=0', str(path)]
        for attempt in range(3):
            probe = subprocess.run(command, capture_output=True, text=True, start_new_session=True, timeout=120)
            if (probe.returncode == 0 and not probe.stderr
                    and probe.stdout.strip() == f'640,480,{fps}/1,{expected_frames}'):
                break
            if attempt < 2:
                time.sleep(1 + attempt)
        else:
            raise ValueError(f'{name}: encoded video count/FPS mismatch ({probe.stdout.strip()} {probe.stderr.strip()})')
        counts[name] = expected_frames
    return counts


@contextmanager
def use_frame_probe():
    original = multi_camera_capture.validate_camera_videos
    multi_camera_capture.validate_camera_videos = validate_rgb
    try:
        yield
    finally:
        multi_camera_capture.validate_camera_videos = original


def encode_rgb_chunks(raw, partial, shape, fps, frames, log):
    """Persist verified camera segments when a long encoder is interrupted."""
    height, width, channels = shape
    frame_bytes = height * width * channels
    segment_frames = fps * 4
    staging = partial.with_suffix('.segments')
    staging.mkdir(exist_ok=True)
    raw_segment = staging/'segment.rgb'
    names = []
    with gzip.open(raw, 'rb') as source, log.open('ab') as errors:
        for start in range(0, frames, segment_frames):
            count = min(segment_frames, frames-start)
            output = staging/f'part_{start:06d}.mp4'
            names.append(output.name)
            pixels = source.read(count * frame_bytes)
            if len(pixels) != count * frame_bytes:
                raise ValueError(f'Short RGB spool in {raw.name} at frame {start}')
            if completed_video(output, shape, fps, count):
                continue
            raw_segment.write_bytes(pixels)
            command = [os.environ['IMAGEIO_FFMPEG_EXE'], '-y', '-v', 'error', '-nostdin',
                       '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
                       '-framerate', str(fps), '-i', str(raw_segment), '-an', '-c:v', 'libx264',
                       '-pix_fmt', 'yuv420p', '-preset', 'ultrafast', '-tune', 'zerolatency', str(output)]
            for _ in range(4):
                subprocess.run(command, stdin=subprocess.DEVNULL, stderr=errors, start_new_session=True)
                if completed_video(output, shape, fps, count):
                    break
            else:
                raise RuntimeError(f'RGB segment failed for {raw.name} at frame {start}')
        if source.read(1):
            raise ValueError(f'RGB spool has additional frames in {raw.name}')
        manifest = staging/'segments.txt'
        manifest.write_text(''.join(f"file '{name}'\n" for name in names))
        merge = [os.environ['IMAGEIO_FFMPEG_EXE'], '-y', '-v', 'error', '-nostdin',
                 '-f', 'concat', '-safe', '1', '-i', str(manifest), '-an', '-c', 'copy', str(partial)]
        for _ in range(4):
            subprocess.run(merge, stdin=subprocess.DEVNULL, stderr=errors, start_new_session=True)
            if completed_video(partial, shape, fps, frames):
                break
        else:
            raise RuntimeError(f'Could not verify joined RGB segments for {raw.name}')
    shutil.rmtree(staging)


def encode_rgb(raw, output, shape, fps, frames):
    partial = output.with_suffix('.encoding.mp4')
    log = output.with_suffix('.ffmpeg.log')
    if not completed_video(partial, shape, fps, frames):
        height, width, _ = shape
        command = [os.environ['IMAGEIO_FFMPEG_EXE'], '-y', '-v', 'error', '-nostdin', '-f', 'rawvideo',
                   '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}', '-framerate', str(fps),
                   '-i', '-', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                   '-preset', 'ultrafast', '-tune', 'zerolatency', str(partial)]
        for attempt in range(4):
            with log.open('wb') as errors, gzip.open(raw, 'rb') as source:
                with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors,
                                      start_new_session=True) as encoder:
                    try:
                        with encoder.stdin:
                            shutil.copyfileobj(source, encoder.stdin, 1024**2)
                    except BrokenPipeError:
                        pass
                    code = encoder.wait()
            if code == 0 or completed_video(partial, shape, fps, frames):
                break
            if attempt < 3:
                time.sleep(2 ** attempt)
        else:
            if code not in (124, 137, 143, 255, -9, -15):
                raise RuntimeError(f'{output.name}: FFmpeg exited {code}: {log.read_text().strip()}')
            encode_rgb_chunks(raw, partial, shape, fps, frames, log)
    partial.replace(output)
    raw.unlink()
    log.unlink(missing_ok=True)


class RGBSpool:
    def __init__(self, output, fps):
        self.output = Path(output)
        self.raw = self.output.with_suffix('.rgb24.gz')
        self.fps = fps
        self.shape = None
        self.frames = 0
        self.stream = gzip.open(self.raw, 'xb', compresslevel=1)

    def append_data(self, frame):
        if self.shape is None:
            self.shape = frame.shape
        if frame.shape != self.shape or frame.dtype.name != 'uint8' or self.shape[2] != 3:
            raise ValueError(f'Unexpected RGB format for {self.output.name}: {frame.shape}, {frame.dtype}')
        self.stream.write(frame.tobytes())
        self.frames += 1

    def close(self):
        self.stream.close()
        if self.shape is None:
            self.raw.unlink(missing_ok=True)
            return
        if os.environ.get('ICL037_DEFER_ENCODING') == '1':
            return
        encode_rgb(self.raw, self.output, self.shape, self.fps, self.frames)


class SpoolWriters:
    @staticmethod
    def get_writer(path, *, fps, **_):
        return RGBSpool(path, fps)


class BufferedRGBRecorder(RGBVideoRecorder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._imageio = SpoolWriters
