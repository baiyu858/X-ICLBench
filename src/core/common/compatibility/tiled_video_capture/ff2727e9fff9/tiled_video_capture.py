"""Synchronized RGB recording for tasks using RoboDojo TiledCaptureManager."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
from typing import Any
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES
TILED_CAPTURE_RETRIES = 10

def _ensure_rtx_data_window_defaults() -> None:
    """Prevent Isaac Replicator 1.12 from subtracting unset overscan values.

    That release's annotator helper reads ``/rtx/dataWindowNDC`` even when
    overscan is disabled.  A native T02 launch can leave those settings as
    ``None``; the first RGB/depth read then crashes with ``None - None``.
    Explicitly author the identity data window before any annotator is read.
    """
    try:
        import carb
        settings = carb.settings.get_settings()
        defaults = (('/rtx/dataWindowNDC/0', 0.0), ('/rtx/dataWindowNDC/1', 0.0), ('/rtx/dataWindowNDC/2', 1.0), ('/rtx/dataWindowNDC/3', 1.0))
        for (path, value) in defaults:
            if settings.get(path) is None:
                settings.set_float(path, value)
    except Exception:
        pass

class RGBVideoRecorder:
    """Write synchronized RoboDojo tiled-camera RGB streams to MP4 files."""

    def __init__(self, task_env: Any, output_path: Path, *, camera_name: str, fps: int, every_steps: int, episode_writer=None, all_cameras: bool=False, include_third_person: bool=False) -> None:
        if fps < 1 or every_steps < 1:
            raise ValueError('record fps and record-every must be positive')
        try:
            import imageio.v2 as imageio
            import numpy as np
        except ImportError as exc:
            raise RuntimeError('Recording requires imageio and numpy in the RoboDojo conda environment') from exc
        names = list(task_env.camera_manager.camera_names[0])
        if camera_name not in names:
            raise RuntimeError(f'Camera {camera_name!r} is unavailable; found {names}')
        self._capture_manager = task_env.capture_manager
        self._task_env = task_env
        self._camera_id = names.index(camera_name)
        camera_file_map = dict(CAMERA_FILES)
        if include_third_person:
            camera_file_map.update(THIRD_PERSON_CAMERA_FILES)
        native_names = [camera_name] + [name for name in CAMERA_FILES if name != camera_name] if all_cameras else [camera_name]
        extra_names = list(THIRD_PERSON_CAMERA_FILES) if include_third_person else []
        self._camera_names = native_names + extra_names
        missing = [name for name in native_names if name not in names]
        if missing:
            raise RuntimeError(f'Required recording cameras unavailable: {missing}; found {names}')
        if all_cameras and include_third_person:
            from core.common.camera_profile import DEFAULT_CAMERA_PROFILE
            DEFAULT_CAMERA_PROFILE.validate_five_camera_recording(task_env, camera_name, fps)
        self._native_camera_names = native_names
        self._camera_ids = [names.index(name) for name in native_names]
        self._imageio = imageio
        self._np = np
        self._fps = int(fps)
        self._every_steps = int(every_steps)
        self._step_count = 0
        self._frame_count = 0
        self._changed_frame_count = 0
        self._identical_frame_count = 0
        self._previous_frame = None
        self._first_capture_started = False
        self.output_path = output_path.expanduser().resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._episode_writer = episode_writer
        self._extra_writers = {}
        self._third_person = {}
        _ensure_rtx_data_window_defaults()
        if include_third_person:
            self._setup_third_person_cameras()
        self.camera_videos = {name: {'file': self.output_path.name if i == 0 else camera_file_map[name], 'frames': 0} for (i, name) in enumerate(self._camera_names)}
        if episode_writer is not None:
            episode_writer.camera_videos = self.camera_videos

    def _setup_third_person_cameras(self):
        """Create the two fixed world cameras on the RTX replicator path.

        They are intentionally independent of the native three-camera manager:
        this keeps the official wrist/head mounts untouched while allowing the
        collector to add the shared five-camera views.
        """
        try:
            import omni.replicator.core as rep
            from pxr import Gf, UsdGeom
            from core.common.camera_profile import THIRD_PERSON_CAMERAS
            stage = getattr(getattr(self._task_env, 'scene_manager', None), 'stage', None)
            if stage is None:
                stage = getattr(self._task_env, 'stage', None)
            if stage is None:
                raise RuntimeError('Task environment has no USD stage for third-person cameras')
            for (name, spec) in THIRD_PERSON_CAMERAS.items():
                path = f'/World/{name}'
                camera = UsdGeom.Camera.Define(stage, path)
                xf = UsdGeom.Xformable(camera.GetPrim())
                ops = xf.GetOrderedXformOps()
                translate_op = next((op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
                if translate_op is None:
                    translate_op = xf.AddTranslateOp()
                translate_op.Set(Gf.Vec3d(*spec['position_xyz_m']))
                import numpy as _np
                eye = _np.asarray(spec['position_xyz_m'], dtype=float)
                target = _np.asarray(spec.get('target_xyz_m', (0.0, -0.05, 0.84)), dtype=float)
                forward = target - eye
                forward /= _np.linalg.norm(forward)
                up = _np.array([0.0, 0.0, 1.0])
                right = _np.cross(forward, up)
                right /= _np.linalg.norm(right)
                up = _np.cross(right, forward)
                up /= _np.linalg.norm(up)
                rot = _np.column_stack((right, up, -forward))
                from scipy.spatial.transform import Rotation as _Rotation
                q_xyzw = _Rotation.from_matrix(rot).as_quat()
                orient_op = next((op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeOrient), None)
                if orient_op is None:
                    orient_op = xf.AddOrientOp()
                orient_op.Set(Gf.Quatf(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])))
                camera.CreateFocalLengthAttr(float(spec['focal_length_mm']))
                camera.CreateHorizontalApertureAttr(20.955)
                camera.CreateVerticalApertureAttr(15.71625)
                camera.CreateClippingRangeAttr(Gf.Vec2f(0.03, 10.0))
                product = rep.create.render_product(path, tuple(spec['resolution']))
                record = {'product': product, 'rgb': None, 'depth': None, 'resolution': tuple(spec['resolution'])}
                self._third_person[name] = record
                rgb = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu', do_array_copy=True)
                record['rgb'] = rgb
                rgb.attach(product)
                depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane', device='cpu', do_array_copy=True)
                record['depth'] = depth
                depth.attach(product)
        except Exception as exc:
            self._cleanup_third_person()
            raise RuntimeError(f'Unable to create shared third-person cameras: {exc}') from exc

    def _cleanup_third_person(self) -> None:
        """Detach and destroy all third-person products, including partial setup."""
        for record in list(getattr(self, '_third_person', {}).values()):
            for cleanup in (lambda r=record: r['rgb'].detach(r['product']), lambda r=record: r['depth'].detach(r['product']), lambda r=record: r['product'].destroy()):
                try:
                    cleanup()
                except Exception:
                    pass
        if hasattr(self, '_third_person'):
            self._third_person.clear()

    def warmup(self, *, render_frames: int=10, advance_physics=None) -> None:
        """Prime RoboDojo's tiled Replicator annotator before its first read.

        RoboDojo's official EvalEnv renders ten frames during scene setup before
        calling ``ObsManager.get_obs``.  A standalone Oracle does not run that
        EvalEnv warmup, so reading the tiled annotator immediately can wait
        forever for its first render product.  Mirror the official ordering
        here and then verify the path by capturing one frame before motion.
        Callers maintaining a physics/state timeline can supply advance_physics
        (accepting render=True) to count and sample this step before capture.
        """
        if render_frames < 1:
            raise ValueError('render_frames must be positive')
        print(f'[ORACLE VIDEO STAGE] warming renderer frames={render_frames}', flush=True)
        for _ in range(render_frames):
            self._task_env.render()
        advance = self._task_env.sim_step if advance_physics is None else advance_physics
        advance(render=True)
        self._task_env.render()
        self.capture(force=True)

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def changed_frame_count(self) -> int:
        return self._changed_frame_count

    @property
    def identical_frame_count(self) -> int:
        return self._identical_frame_count

    def capture(self, *, force: bool=False) -> None:
        self._step_count += 1
        if not force and self._step_count % self._every_steps:
            return
        if not self._first_capture_started:
            self._first_capture_started = True
            print('[ORACLE VIDEO STAGE] requesting first RoboDojo tiled RGB frame', flush=True)
        self._task_env.render()
        result = None
        last_error = None
        for _ in range(TILED_CAPTURE_RETRIES):
            try:
                result = self._capture_manager.step(env_ids=[0], cam_ids=self._camera_ids)
                if result and all((result[i].get('rgb') for i in range(len(self._camera_ids)))):
                    break
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                last_error = exc
            self._task_env.render()
        if result is None or not result:
            raise RuntimeError(f'Empty tiled camera payload after {TILED_CAPTURE_RETRIES} retries: {last_error}')
        frames = []
        depth_metadata = {}
        for (index, name) in enumerate(self._native_camera_names):
            try:
                frame = self._np.asarray(result[index]['rgb'][0]['data'])
            except (IndexError, KeyError, TypeError) as exc:
                raise RuntimeError(f'Unexpected tiled RGB payload for {name}') from exc
            if frame.ndim != 3 or frame.shape[2] < 3 or min(frame.shape[:2]) == 0:
                raise RuntimeError(f'Expected HxWxC RGB frame for {name}, got {frame.shape}')
            frame = frame[..., :3]
            if frame.dtype != self._np.uint8:
                frame = self._np.clip(frame * 255.0, 0, 255).astype(self._np.uint8)
            frames.append(self._np.ascontiguousarray(frame).copy())
            if self._episode_writer is not None:
                try:
                    depth = result[index]['distance_to_image_plane'][0]['data']
                except (IndexError, KeyError, TypeError) as exc:
                    raise RuntimeError(f'Depth annotator output missing for {name}; enable camera.annotator.<camera>.distance_to_image_plane_capture') from exc
                depth_metadata[name] = self._episode_writer.record_depth(name, depth)
        for (name, record) in self._third_person.items():
            data = self._np.asarray(record['rgb'].get_data())
            if data.ndim != 3 or data.shape[0] == 0:
                raise RuntimeError(f'Empty RTX frame for {name}: {data.shape}')
            frame = data[..., :3]
            if frame.dtype != self._np.uint8:
                frame = self._np.clip(frame * 255.0, 0, 255).astype(self._np.uint8)
            if name not in self._extra_writers:
                self._extra_writers[name] = self._imageio.get_writer(self.output_path.parent / self.camera_videos[name]['file'], fps=self._fps, codec='libx264', macro_block_size=1, output_params=['-preset', 'ultrafast', '-tune', 'zerolatency'])
            self._extra_writers[name].append_data(self._np.ascontiguousarray(frame))
            if self._episode_writer is not None:
                depth_metadata[name] = self._episode_writer.record_depth(name, record['depth'].get_data())
        self._append_primary_frame(frames[0])
        for (name, frame) in zip(self._native_camera_names[1:], frames[1:]):
            if name not in self._extra_writers:
                self._extra_writers[name] = self._imageio.get_writer(self.output_path.parent / self.camera_videos[name]['file'], fps=self._fps, codec='libx264', macro_block_size=1, output_params=['-preset', 'ultrafast', '-tune', 'zerolatency'])
            self._extra_writers[name].append_data(frame)
        for name in self._camera_names:
            self.camera_videos[name]['frames'] += 1
        self._frame_count += 1
        if getattr(self, '_episode_writer', None) is not None:
            self._episode_writer.record_frame(self._frame_count - 1, depth_metadata)

    def _append_primary_frame(self, frame) -> None:
        if self._previous_frame is not None:
            if self._np.array_equal(frame, self._previous_frame):
                self._identical_frame_count += 1
            else:
                self._changed_frame_count += 1
        self._previous_frame = frame
        if self._writer is None:
            print(f'[ORACLE VIDEO STAGE] first frame ready shape={frame.shape}', flush=True)
            self._writer = self._imageio.get_writer(self.output_path, fps=self._fps, codec='libx264', macro_block_size=1, output_params=['-preset', 'ultrafast', '-tune', 'zerolatency'])
        self._writer.append_data(frame)

    def close(self) -> None:
        errors = []
        for writer in [self._writer, *self._extra_writers.values()]:
            if writer is not None:
                try:
                    writer.close()
                except Exception as exc:
                    errors.append(str(exc))
        self._cleanup_third_person()
        if errors:
            raise RuntimeError('; '.join(errors))
