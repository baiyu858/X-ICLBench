"""Bounded H.264 encoding for the shared RGBVideoRecorder interface."""
from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace


class PyAVWriter:
    def __init__(self, av, path, fps):
        self.av = av
        self.path = str(path)
        self.fps = int(fps)
        self.container = self.stream = None
        self.frames = 0

    def append_data(self, array):
        if self.stream is None:
            self.container = self.av.open(self.path, mode='w', format='mp4')
            self.stream = self.container.add_stream('libx264', rate=self.fps)
            self.stream.height,self.stream.width = array.shape[:2]
            self.stream.pix_fmt = 'yuv420p'
            self.stream.codec_context.thread_count = 1
            self.stream.options = {'preset':'ultrafast','tune':'zerolatency'}
        frame = self.av.VideoFrame.from_ndarray(array,format='rgb24')
        frame.time_base = Fraction(1,self.fps)
        frame.pts = self.frames
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames += 1

    def close(self):
        if self.container is None:
            return
        try:
            for packet in self.stream.encode(None):
                self.container.mux(packet)
        finally:
            self.container.close()
            self.container = self.stream = None


def load_pyav(root):
    bundle = Path(root)/'cache/vendor_pyav'
    if (bundle/'av').is_dir():
        if str(bundle) not in sys.path:
            sys.path.insert(0,str(bundle))
        import av
        return av
    return None


def encoder_for(root):
    av = load_pyav(root)
    if av is not None:
        return SimpleNamespace(get_writer=lambda path,fps,**_: PyAVWriter(av,path,fps)),f'pyav_{av.__version__}_x264_1_thread'
    import imageio.v2 as imageio

    def bounded_writer(path, *, output_params=(), **kwargs):
        params = [*output_params,'-threads','1']
        return imageio.get_writer(path,input_params=['-threads','1'],output_params=params,**kwargs)

    return SimpleNamespace(get_writer=bounded_writer),'imageio_x264_1_thread'
