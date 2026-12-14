"""Store lossless RGB frames and encode each camera after Isaac Sim exits."""
from fractions import Fraction
from pathlib import Path
import subprocess

import cv2
import numpy as np

cv2.setNumThreads(1)


def spool_path(path):
    return Path(path).with_suffix(".frames.pngstream")


class DirectVideoWriter:
    """Encode the shared camera profile without writing intermediate RGB frames."""

    def __init__(self, path, fps, codec="libx264", **options):
        import av

        if fps != 30 or codec != "libx264":
            raise ValueError("Expected the shared 30 fps H.264 camera profile")
        self.av = av
        self.path = Path(path)
        self.partial = self.path.with_suffix(".recording.mp4")
        self.time_base = Fraction(1, fps)
        self.container = av.open(str(self.partial), mode="w", format="mp4")
        self.video = self.container.add_stream(codec, rate=fps, options={
            "preset":"ultrafast", "tune":"zerolatency",
        })
        self.video.width, self.video.height = 640, 480
        self.video.pix_fmt = "yuv420p"
        self.video.codec_context.thread_count = 1
        self.frames = 0

    def append_data(self, rgb):
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid RGB frame for {self.path.name}")
        frame = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        frame.pts = self.frames
        frame.time_base = self.time_base
        for packet in self.video.encode(frame):
            self.container.mux(packet)
        self.frames += 1

    def close(self):
        if self.container is None:
            return
        try:
            for packet in self.video.encode():
                self.container.mux(packet)
        finally:
            self.container.close()
            self.container = None
        if not self.frames:
            raise RuntimeError(f"Camera {self.path.name} produced no frames")
        self.partial.replace(self.path)


def encode_with_av(source, encoded, fps):
    import av

    with av.open(str(source),format="png_pipe",options={"framerate":str(fps)}) as pictures:
        pictures.streams.video[0].codec_context.thread_count = 1
        with av.open(str(encoded),mode="w",format="mp4") as movie:
            video = movie.add_stream("libx264",rate=fps,options={
                "preset":"ultrafast","tune":"zerolatency",
            })
            video.width,video.height = 640,480
            video.pix_fmt = "yuv420p"
            video.codec_context.thread_count = 1
            for index, image in enumerate(pictures.decode(video=0)):
                frame = image.reformat(format="yuv420p")
                frame.pts = index
                frame.time_base = Fraction(1,fps)
                for packet in video.encode(frame):
                    movie.mux(packet)
            for packet in video.encode():
                movie.mux(packet)


def encode_camera(path, fps=30):
    path = Path(path)
    source = spool_path(path)
    if path.is_file() and path.stat().st_size:
        return
    encoded = path.with_name(path.stem+".partial.mp4")
    try:
        encode_with_av(source,encoded,fps)
    except ModuleNotFoundError:
        args = ["/usr/bin/ffmpeg","-nostdin","-y","-loglevel","error","-filter_threads","1",
                "-threads","1","-f","image2pipe","-framerate",str(fps),"-vcodec","png",
                "-i",str(source),"-an","-c:v","libx264","-pix_fmt","yuv420p",
                "-preset","ultrafast","-tune","zerolatency","-threads","1",str(encoded)]
        completed = subprocess.run(args,capture_output=True,text=True)
        if completed.returncode:
            raise RuntimeError(f"Encoding {path.name} exited {completed.returncode}: {completed.stderr}")
    if not encoded.is_file() or not encoded.stat().st_size:
        raise RuntimeError(f"Encoder produced no video for {path.name}")
    encoded.replace(path)


class VideoSpool:
    def __init__(self, path, **options):
        self.path = Path(path)
        self.stream = spool_path(path).open("wb")
        self.frames = 0

    def append_data(self, rgb):
        bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png",bgr,[cv2.IMWRITE_PNG_COMPRESSION,1])
        if not ok:
            raise RuntimeError(f"Could not spool {self.path.name} frame {self.frames}")
        self.stream.write(encoded.tobytes())
        self.frames += 1

    def close(self):
        if self.stream.closed:
            return
        self.stream.close()
        if not self.frames:
            raise RuntimeError(f"Camera {self.path.name} produced no frames")
