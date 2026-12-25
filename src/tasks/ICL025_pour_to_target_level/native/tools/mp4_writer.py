"""In-process H.264 writer for the shared RoboDojo tiled camera recorder."""
from fractions import Fraction
import sys

import numpy as np

from scene import ROOT


def load_av():
    vendor = str(ROOT / 'vendor')
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import av

    return av


class MP4Writer:
    def __init__(self, path, fps, codec='libx264', **_options):
        if fps != 30 or codec != 'libx264':
            raise ValueError('Expected the shared 30 fps H.264 camera profile')
        self.av = load_av()
        self.path = str(path)
        self.fps = int(fps)
        self.file = self.stream = None
        self.index = 0

    def append_data(self, pixels):
        if pixels.shape != (480, 640, 3) or pixels.dtype != np.uint8:
            raise ValueError(f'Expected shared camera RGB24 at 640×480, got {pixels.shape} {pixels.dtype}')
        if self.file is None:
            self.file = self.av.open(self.path, 'w', format='mp4')
            self.stream = self.file.add_stream('libx264', rate=self.fps)
            self.stream.width = 640
            self.stream.height = 480
            self.stream.pix_fmt = 'yuv420p'
            self.stream.codec_context.thread_count = 2
            self.stream.options = {'preset': 'ultrafast', 'tune': 'zerolatency'}
        frame = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format='rgb24')
        frame.pts = self.index
        frame.time_base = Fraction(1, self.fps)
        for packet in self.stream.encode(frame):
            self.file.mux(packet)
        self.index += 1

    def close(self):
        if self.file is None:
            return
        try:
            for packet in self.stream.encode():
                self.file.mux(packet)
        finally:
            self.file.close()
            self.file = self.stream = None


class MP4Reader:
    def __init__(self, path):
        self.file = load_av().open(str(path), 'r')
        try:
            stream, = self.file.streams.video
            if (stream.width, stream.height) != (640, 480):
                raise ValueError(f'{path}: invalid camera resolution')
            stream.codec_context.thread_count = 2
            self.stream = stream
        except BaseException:
            self.file.close()
            raise

    def get_meta_data(self):
        return {'fps': float(self.stream.average_rate)}

    def __iter__(self):
        yield from self.file.decode(self.stream)

    def close(self):
        self.file.close()


def audit_motion(directory, videos, moving, *, red_frames=()):

    if sum(moving) < 8:
        raise ValueError('Too few camera intervals with measured robot motion')
    report = {}
    red_visibility = {}
    red_frames = set(red_frames)
    for camera, metadata in videos.items():
        reader = MP4Reader(directory / metadata['file'])
        previous = None
        changes = index = red_pixels = 0
        try:
            for n, frame in enumerate(reader):
                if n % 5:
                    continue
                if n in red_frames and camera in {'cam_head', 'cam_left_front', 'cam_right_front'}:
                    rgb = frame.reformat(width=160, height=120, format='rgb24').to_ndarray().astype(np.int16)
                    red, green, blue = np.moveaxis(rgb, -1, 0)
                    saturated = (red > 110) & (red-green > 45) & (red-blue > 35)
                    red_pixels = max(red_pixels, int(np.count_nonzero(saturated)))
                low = frame.reformat(width=160, height=120, format='gray')
                current = low.to_ndarray().astype(np.int16, copy=False)
                if previous is not None:
                    if index >= len(moving):
                        raise ValueError(f'{camera}: additional video frames')
                    if moving[index] and np.count_nonzero(np.abs(current - previous) >= 16) >= current.size * .005:
                        changes += 1
                    index += 1
                previous = current
        finally:
            reader.close()
        if index != len(moving) or changes < 5:
            raise ValueError(f'{camera}: decoded intervals {index}, moving intervals with changes {changes}')
        report[camera] = changes
        if camera in {'cam_head', 'cam_left_front', 'cam_right_front'}:
            red_visibility[camera] = red_pixels
    if red_frames and max(red_visibility.values(), default=0) < 8:
        raise ValueError(f'Opaque red liquid was not visible during transfer: {red_visibility}')
    return {'moving_intervals': sum(moving), 'changed_intervals_by_camera': report,
            'peak_saturated_red_pixels_at_160x120': red_visibility}
