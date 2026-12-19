"""Canonical T14 head-camera profile and legacy-name aliases."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from types import MappingProxyType

OFFICIAL_TABLETOP_HEIGHT_M = 0.765
OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M = 0.75
OFFICIAL_CAMERA_BACK_M = 0.34
OFFICIAL_CAMERA_POSITION = (0.0, -OFFICIAL_CAMERA_BACK_M, OFFICIAL_TABLETOP_HEIGHT_M + OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M)
OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG = 25.0
OFFICIAL_CAMERA_QUATERNION = (0.9762960071, 0.2164396139, 0.0, 0.0)
OFFICIAL_RESOLUTION = (640, 480)
OFFICIAL_FOCAL_LENGTH = 16.0
OFFICIAL_HORIZONTAL_APERTURE = 20.955
OFFICIAL_VERTICAL_APERTURE = 15.71625
OFFICIAL_SENSOR_FPS = None
RECORDING_FPS = 30
THIRD_PERSON_CAMERAS = MappingProxyType({
    name: MappingProxyType({
        'position_xyz_m': (x, 0.58, 1.2),
        'target_xyz_m': (0.0, -0.05, 0.84),
        'resolution': OFFICIAL_RESOLUTION,
        'focal_length_mm': OFFICIAL_FOCAL_LENGTH,
    })
    for name, x in (('cam_left_front', -0.72), ('cam_right_front', 0.72))
})
RESOLUTION = OFFICIAL_RESOLUTION
CAMERA_POSITION = OFFICIAL_CAMERA_POSITION
CAMERA_QUATERNION = OFFICIAL_CAMERA_QUATERNION
FOCAL_LENGTH = OFFICIAL_FOCAL_LENGTH
HORIZONTAL_APERTURE = OFFICIAL_HORIZONTAL_APERTURE
VERTICAL_APERTURE = OFFICIAL_VERTICAL_APERTURE

CAMERA_TYPE = 'ego2sim_official_visual_only'


@dataclass(frozen=True)
class CameraProfile:
    position: tuple = OFFICIAL_CAMERA_POSITION
    quaternion_wxyz: tuple = OFFICIAL_CAMERA_QUATERNION
    resolution: tuple = OFFICIAL_RESOLUTION
    focal_length_mm: float = OFFICIAL_FOCAL_LENGTH
    horizontal_aperture_mm: float = OFFICIAL_HORIZONTAL_APERTURE
    vertical_aperture_mm: float = OFFICIAL_VERTICAL_APERTURE
    clipping_range_m: tuple = (0.03, 10.0)
    fps: int | None = OFFICIAL_SENSOR_FPS
    camera_name: str = 'cam_head'
    native_camera: bool = False

    def __post_init__(self):
        for name in ('position', 'quaternion_wxyz', 'resolution', 'clipping_range_m'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for (value, size) in ((self.position, 3), (self.quaternion_wxyz, 4), (self.clipping_range_m, 2)):
            if len(value) != size or not all((math.isfinite(x) for x in value)):
                raise ValueError('Invalid camera pose or clipping range')
        if sum((x * x for x in self.quaternion_wxyz)) < 1e-12:
            raise ValueError('Camera quaternion must be nonzero')
        if len(self.resolution) != 2 or any((not isinstance(x, int) or x <= 0 for x in self.resolution)):
            raise ValueError('Camera resolution must contain two positive integers')
        if self.fps is not None and (not isinstance(self.fps, int) or self.fps <= 0):
            raise ValueError('Camera FPS must be a positive integer')
        if not 0 < self.clipping_range_m[0] < self.clipping_range_m[1]:
            raise ValueError('Invalid camera clipping range')
        if any((not math.isfinite(x) or x <= 0 for x in (self.focal_length_mm, self.horizontal_aperture_mm, self.vertical_aperture_mm))):
            raise ValueError('Camera optics must be positive finite lengths')
        if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', self.camera_name):
            raise ValueError('Invalid camera name')

    def require_official(self):
        if self != DEFAULT_CAMERA_PROFILE:
            raise ValueError('Collection camera parameters must use the shared CameraProfile')
        return self

    def validate_five_camera_recording(self, env, camera_name, fps):
        if camera_name != self.camera_name or fps != RECORDING_FPS:
            raise ValueError(f'Five-camera collection requires {self.camera_name} at {RECORDING_FPS} fps')
        from pxr import UsdGeom

        manager = env.camera_manager
        index = list(manager.camera_names[0]).index(self.camera_name)
        sensor = manager.cameras[0][index]
        stage = env.scene_manager.stage
        camera = UsdGeom.Camera(stage.GetPrimAtPath(sensor.prim_path))
        self.validate_live_head(camera, sensor.get_resolution())

    def validate_live_head(self, camera, resolution):
        """Check the authored USD camera before saving any observations."""
        from pxr import Usd

        self.require_official()
        transform = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        rotation = transform.ExtractRotationQuat()
        expected = {
            'position': self.position,
            'focal length': (self.focal_length_mm,),
            'aperture': (self.horizontal_aperture_mm, self.vertical_aperture_mm),
            'clipping range': self.clipping_range_m,
        }
        actual = {
            'position': transform.ExtractTranslation(),
            'focal length': (camera.GetFocalLengthAttr().Get(),),
            'aperture': (camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get()),
            'clipping range': camera.GetClippingRangeAttr().Get(),
        }
        dot = sum(a * b for a, b in zip(
            (rotation.GetReal(), *rotation.GetImaginary()), self.quaternion_wxyz
        ))
        if not math.isclose(abs(dot), 1.0, abs_tol=1e-7):
            raise ValueError('Recorded head camera orientation differs from the shared profile')
        if tuple(resolution) != self.resolution:
            raise ValueError('Recorded head camera resolution differs from the shared profile')
        for field, values in expected.items():
            if not all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(actual[field], values)):
                raise ValueError(f'Recorded head camera {field} differs from the shared profile')

    @property
    def camera_type(self):
        if self == DEFAULT_CAMERA_PROFILE:
            return CAMERA_TYPE
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]
        return CAMERA_TYPE + '_' + digest
DEFAULT_CAMERA_PROFILE = CameraProfile()


def configure_cameras(config, profile=DEFAULT_CAMERA_PROFILE):
    """Apply the shared head camera while keeping the native wrist mounts."""
    profile.require_official()
    if profile.camera_name not in config.camera:
        raise ValueError(f'Official config has no camera {profile.camera_name}')
    head = config.camera[profile.camera_name].camera
    head.type = CAMERA_TYPE
    head.pos = list(profile.position)
    norm = math.sqrt(sum(x * x for x in profile.quaternion_wxyz))
    head.ori = [x / norm for x in profile.quaternion_wxyz]
    config.camera.default_frequency = profile.fps
    return config


def register_camera_type(profile=DEFAULT_CAMERA_PROFILE):
    profile.require_official()
    from env.camera_manager.camera_manager import REAL_MAP
    REAL_MAP[CAMERA_TYPE] = {
        'resolution': profile.resolution,
        'focal_length': profile.focal_length_mm / 10,
        'horizontal_aperture': profile.horizontal_aperture_mm / 10,
        'vertical_aperture': profile.vertical_aperture_mm / 10,
        'clipping_range': profile.clipping_range_m,
    }
    return CAMERA_TYPE
