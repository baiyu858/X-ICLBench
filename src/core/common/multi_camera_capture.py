"""Reusable synchronized main and wrist RGB recording for standalone dual X5 tasks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import runpy
import numpy as np
from core.common.camera_profile import RESOLUTION
from core.common.x5_execution import CapturedEpisode
CAMERA_FILES = {'cam_head': 'video.mp4', 'cam_left_wrist': 'video_left_wrist.mp4', 'cam_right_wrist': 'video_right_wrist.mp4'}
THIRD_PERSON_CAMERA_FILES = {'cam_left_front': 'video_left_front.mp4', 'cam_right_front': 'video_right_front.mp4'}

def third_person_camera_specs():
    """Return immutable recorder specs for the shared left/right front views."""
    from core.common.camera_profile import THIRD_PERSON_CAMERAS
    return {name: {**spec, 'file': THIRD_PERSON_CAMERA_FILES[name]} for (name, spec) in THIRD_PERSON_CAMERAS.items()}

def validate_camera_videos(directory, result, expected_frames, fps=30, include_third_person=False):
    """Decode all required videos and require one shared nonempty frame timeline."""
    import imageio.v2 as imageio
    if expected_frames <= 0:
        raise ValueError('Three-camera recording requires a nonempty frame index')
    cameras = result.get('camera_videos', {})
    counts = {}
    files = dict(CAMERA_FILES)
    if include_third_person:
        files.update(THIRD_PERSON_CAMERA_FILES)
    for (name, filename) in files.items():
        camera = cameras.get(name, {})
        if camera.get('file') != filename or camera.get('frames') != expected_frames:
            raise ValueError(f'{name}: missing or mismatched recording metadata')
        path = directory / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'{name}: missing or empty video: {path}')
        reader = imageio.get_reader(str(path))
        try:
            metadata = reader.get_meta_data()
            count = sum((1 for _ in reader))
        finally:
            reader.close()
        if count != expected_frames or abs(metadata['fps'] - fps) > 1e-06:
            raise ValueError(f'{name}: encoded video count/FPS mismatch')
        counts[name] = count
    return counts

class ThreeCameraEpisode(CapturedEpisode):
    """Use instead of CapturedEpisode when recording standalone task datasets.

    Requires repo, world, args.output_dir, result and the base episode counters.
    Retains the head semantic annotator for task-specific framing checks.
    """

    def setup_video(self):
        from core.common.asset_paths import asset_root
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        import yaml
        from pxr import Gf, UsdGeom
        self.wrist_captures = []
        super().setup_video()
        camera = yaml.safe_load((asset_root(self.repo) / 'Robots/x5/robot_config.yml').read_text())['camera']
        cfg = next((c for c in camera if c['name'] == 'cam_wrist'))
        optics = runpy.run_path(str(self.repo / 'env_cfg/camera/template.py'))['D435']
        self.result['camera_videos'] = {'cam_head': {'file': CAMERA_FILES['cam_head'], 'prim_path': '/World/D435iPreview', 'resolution': list(RESOLUTION), 'frames': 0}}
        for (index, side) in enumerate(('left', 'right')):
            name = f'cam_{side}_wrist'
            mount = f"/World/Robot_{index}/{cfg['link']}"
            if not self.world.stage.GetPrimAtPath(mount).IsValid():
                raise RuntimeError(f'Missing wrist camera mount: {mount}')
            path = mount + '/' + name
            sensor = UsdGeom.Camera.Define(self.world.stage, path)
            xform = UsdGeom.Xformable(sensor.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*cfg['pos']))
            xform.AddRotateXYZOp().Set(Gf.Vec3f(*cfg['ori']))
            sensor.CreateFocalLengthAttr(float(optics['focal_length']))
            sensor.CreateHorizontalApertureAttr(float(optics['horizontal_aperture']))
            sensor.CreateVerticalApertureAttr(float(optics['vertical_aperture']))
            sensor.CreateClippingRangeAttr(Gf.Vec2f(*optics['clipping_range']))
            record = {'name': name, 'product': rep.create.render_product(path, tuple(optics['resolution'])), 'rgb': None, 'writer': None, 'resolution': tuple(optics['resolution'])}
            self.wrist_captures.append(record)
            record['rgb'] = rep.AnnotatorRegistry.get_annotator('rgb')
            record['rgb'].attach(record['product'])
            filename = CAMERA_FILES[name]
            record['writer'] = imageio.get_writer(str(self.args.output_dir / filename), fps=30, codec='libx264', macro_block_size=1)
            self.result['camera_videos'][name] = {'file': filename, 'prim_path': path, 'resolution': list(record['resolution']), 'frames': 0}
        for _ in range(32):
            self.world.render()
        for record in self.wrist_captures:
            self.wrist_rgb(record)
        self.result['camera_frame_index'] = 'video_frames.jsonl'

    @staticmethod
    def wrist_rgb(record):
        data = np.asarray(record['rgb'].get_data())
        (width, height) = record['resolution']
        if data.shape not in ((height, width, 3), (height, width, 4)) or not data[:, :, :3].any():
            raise RuntimeError(f"Empty RTX frame: {record['name']}")
        return data[:, :, :3].copy()

    def capture_frame(self):
        head = self.get_rgb()
        wrists = [(record, self.wrist_rgb(record)) for record in self.wrist_captures]
        self.video.append_data(head)
        self.result['camera_videos']['cam_head']['frames'] += 1
        for (record, rgb) in wrists:
            record['writer'].append_data(rgb)
            self.result['camera_videos'][record['name']]['frames'] += 1

    def close(self):
        errors = []
        for record in getattr(self, 'wrist_captures', []):
            for cleanup in (lambda : record['writer'].close() if record['writer'] is not None else None, lambda : record['rgb'].detach(record['product']) if record['rgb'] is not None else None, lambda : record['product'].destroy()):
                try:
                    cleanup()
                except Exception as exc:
                    errors.append(str(exc))
        try:
            super().close()
        except Exception as exc:
            errors.append(str(exc))
        if errors:
            raise RuntimeError('; '.join(errors))
