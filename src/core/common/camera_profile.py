"""Canonical T14 head-camera profile and legacy-name aliases."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def configure_perimeter_lighting(stage):
    from pxr import Gf, UsdLux
    for (name, intensity, angle) in [('KeyLight', 2200.0, 12.0), ('FillLight', 500.0, 18.0)]:
        prim = stage.GetPrimAtPath('/World/' + name)
        light = UsdLux.DistantLight(prim)
        if not light:
            raise RuntimeError(f'{name} must be a USD DistantLight')
        prim.GetAttribute('xformOp:rotateXYZ').Set(Gf.Vec3d(0, 0, 0))
        UsdLux.LightAPI(prim).CreateIntensityAttr(intensity)
        light.CreateAngleAttr(angle)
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
THIRD_PERSON_CAMERAS = {'cam_left_front': {'position_xyz_m': (-0.72, 0.58, 1.2), 'target_xyz_m': (0.0, -0.05, 0.84), 'resolution': OFFICIAL_RESOLUTION, 'focal_length_mm': OFFICIAL_FOCAL_LENGTH}, 'cam_right_front': {'position_xyz_m': (0.72, 0.58, 1.2), 'target_xyz_m': (0.0, -0.05, 0.84), 'resolution': OFFICIAL_RESOLUTION, 'focal_length_mm': OFFICIAL_FOCAL_LENGTH}}
RESOLUTION = OFFICIAL_RESOLUTION
CAMERA_POSITION = OFFICIAL_CAMERA_POSITION
CAMERA_QUATERNION = OFFICIAL_CAMERA_QUATERNION
FOCAL_LENGTH = OFFICIAL_FOCAL_LENGTH
HORIZONTAL_APERTURE = OFFICIAL_HORIZONTAL_APERTURE
VERTICAL_APERTURE = OFFICIAL_VERTICAL_APERTURE
