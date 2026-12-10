"""T1 episode writers sharing one lifetime of third-person render products."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from core.common.tiled_video_capture import RGBVideoRecorder
from types import SimpleNamespace
import os

class T1VideoRecorder(RGBVideoRecorder):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        threads = os.environ.get('T1_FFMPEG_THREADS')
        if threads is not None:
            count = int(threads)
            if count < 1:
                raise ValueError('T1_FFMPEG_THREADS must be positive')
            get_writer = self._imageio.get_writer

            def bounded_writer(*writer_args, **writer_kwargs):
                params = list(writer_kwargs.get('output_params', []))
                writer_kwargs['output_params'] = params + ['-threads', str(count), '-filter_threads', '1']
                return get_writer(*writer_args, **writer_kwargs)
            self._imageio = SimpleNamespace(get_writer=bounded_writer)

    def _setup_third_person_cameras(self):
        cached = getattr(self._task_env, '_t1_third_person_owner', None)
        if cached is not None:
            self._third_person = cached._third_person
            self._keep_camera_products = True
            print('[T1 CAMERA REUSE] keeping both third-person render products', flush=True)
            return
        super()._setup_third_person_cameras()
        self._keep_camera_products = True
        self._task_env._t1_third_person_owner = self

    def _cleanup_third_person(self):
        if not getattr(self, '_keep_camera_products', False):
            super()._cleanup_third_person()

def close_persistent_cameras(task_env):
    owner = getattr(task_env, '_t1_third_person_owner', None)
    if owner is not None:
        RGBVideoRecorder._cleanup_third_person(owner)
        task_env._t1_third_person_owner = None
