"""Render a diagnostic eye-level view of the settled target, outside the dataset."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from scene import TARGET_LEVEL, write_json


def save_level_side_view(env, position, output: Path):
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom
    from shared_runtime.tiled_video_capture import _ensure_rtx_data_window_defaults

    stage = env.scene_manager.stage
    item = next(obj for obj in env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()
                if obj.instance_config['label'] == 'cup')
    mark = UsdGeom.Imageable(stage.GetPrimAtPath(item.prim_path).GetChild('LevelMark'))
    path = '/World/ICL025LevelSideQA'
    camera = UsdGeom.Camera.Define(stage, path)
    look = np.asarray(position) + [0., 0., TARGET_LEVEL]
    eye = look + [.09, .24, 0.]
    forward = (look-eye) / np.linalg.norm(look-eye)
    up = np.asarray([0., 0., 1.])
    right = np.cross(forward, up)
    rotation = Rotation.from_matrix(np.column_stack((right, up, -forward))).as_quat()
    camera.AddTranslateOp().Set(Gf.Vec3d(*eye))
    camera.AddOrientOp().Set(Gf.Quatf(float(rotation[3]), *map(float, rotation[:3])))
    camera.CreateFocalLengthAttr(35.)
    camera.CreateHorizontalApertureAttr(20.955)
    camera.CreateVerticalApertureAttr(15.71625)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 5.))
    _ensure_rtx_data_window_defaults()
    product = rep.create.render_product(path, (640, 480))
    rgb = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu', do_array_copy=True)
    rgb.attach(product)

    def still(filename):
        for _ in range(8):
            env.render()
        frame = np.asarray(rgb.get_data())[..., :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame * 255., 0, 255).astype(np.uint8)
        Image.fromarray(frame).save(output / filename)
        return frame

    try:
        still('level_side.png')
        mark.MakeInvisible()
        clear = still('level_side_mark_hidden.png')
    finally:
        mark.MakeVisible()
        rgb.detach(product)
        product.destroy()
        stage.RemovePrim(path)

    visible = clear[:, 248:392, :].astype(float)
    r, g, b = np.moveaxis(visible, -1, 0)
    red = (r > 125) & (r > 1.55 * g + 22) & (r > 1.55 * b + 22)
    top_rows = [int(column.nonzero()[0][0]) for column in red.T if column.any()]
    write_json(output / 'level_side_render_check.json',
               {'reference_black_band_center_row': 239.5,
                'red_top_median_row': float(np.median(top_rows)) if top_rows else None,
                'red_columns_sampled': len(top_rows), 'camera_height_m': float(eye[2]),
                'purpose': 'diagnostic after the normal five-camera recording'})


def save_native_empty_view(env, output):
    """Read the head view from the very same native tiled capture manager."""
    from unittest.mock import patch

    import imageio.v2 as imageio
    from shared_runtime.tiled_video_capture import RGBVideoRecorder
    from mp4_writer import MP4Writer

    with patch.object(imageio, 'get_writer', MP4Writer):
        camera = RGBVideoRecorder(env, output / 'preview_head.mp4', camera_name='cam_head',
                                  fps=30, every_steps=1)
        try:
            camera.warmup(render_frames=10)
            for _ in range(6):
                env.render()
            row = camera._capture_manager.step(env_ids=[0], cam_ids=camera._camera_ids)
            frame = np.asarray(row[0]['rgb'][0]['data'])[..., :3]
            if frame.dtype != np.uint8:
                frame = np.clip(frame * 255., 0, 255).astype(np.uint8)
            Image.fromarray(frame).save(output / 'empty_cup_head.png')
        finally:
            camera.close()
