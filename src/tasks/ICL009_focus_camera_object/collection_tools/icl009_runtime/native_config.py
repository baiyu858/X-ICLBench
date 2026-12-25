"""Build the official native config with a task-local object YAML."""

import sys
from pathlib import Path

from omegaconf import OmegaConf

from core.common.asset_paths import asset_root, curobo_config_path
from core.common.official_environment import (
    DEFAULT_CAMERA_PROFILE,
    configure_cameras,
    native_scene_query_support,
    register_camera_type,
)
from core.common.render_sync import configure_render_sync


def load_config(
    repo,
    task_config_path,
    gpu,
    seed,
    *,
    embodiment="arx_x5",
    camera_profile=DEFAULT_CAMERA_PROFILE,
    enable_scene_query_support=False,
    capture_depth=False,
):
    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import env.global_configs as paths

    root = asset_root(repo)
    paths.ASSETS_PATH = str(root)
    paths.OBJECTS_PATH = str(root / "Object" / paths.BENCHMARK)
    paths.ROBOTS_PATH = str(root / "Robots")
    from utils.pipeline_utils import process_config

    def read(path):
        import yaml

        return yaml.safe_load((repo / path).read_text())

    preset = read(Path("env_cfg") / f"{embodiment}.yml")
    cfg = {
        section: read(Path("env_cfg") / section / f"{name}.yml")
        for section, name in preset["config"].items()
    }
    cfg.update(task_env=read(task_config_path), eval_cfg=preset)
    cfg, _ = process_config(OmegaConf.create(cfg), "focus_camera_object")
    # RoboDojo defaults this transport off.  Without PhysX Fabric,
    # SimulationContext.forward() is a no-op and RTX cameras retain the initial
    # robot link poses while physics and action data continue changing.
    configure_render_sync(cfg)
    cfg.sim.scene.num_envs = 1
    cfg.sim.seed = [seed]
    cfg.sim.enable_scene_query_support = bool(enable_scene_query_support)
    cfg.robot.planner_device = f"cuda:{gpu}"
    cfg.robot.planner_override_path = str(curobo_config_path(repo))
    cfg.camera.annotator.capture_device = f"cuda:{gpu}"
    if capture_depth:
        for camera_name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            OmegaConf.update(
                cfg,
                f"camera.annotator.{camera_name}.distance_to_image_plane_capture.type",
                "distance_to_image_plane",
                force_add=True,
            )
            OmegaConf.update(
                cfg,
                f"camera.annotator.{camera_name}.distance_to_image_plane_capture.device",
                "cpu",
                force_add=True,
            )
    configure_cameras(cfg, camera_profile)
    register_camera_type(camera_profile)
    return cfg, native_scene_query_support


def create_scene(
    repo,
    task_config_path,
    gpu,
    seed,
    app,
    layout,
    *,
    profile,
    capture_depth=True,
):
    config, query_context = load_config(
        repo,
        task_config_path,
        gpu,
        seed,
        capture_depth=capture_depth,
    )
    from core.common.official_scene import create_official_scene
    from .task import ICL009ToyCameraTask
    import env.global_configs as paths
    import env.scene_manager.layout_manager as layout_manager

    # LayoutManager binds the path by value at module import time. Set it after
    # the task module is imported so the task-local asset root is authoritative.
    layout_manager.OBJECTS_PATH = paths.OBJECTS_PATH
    original_load_metadata = layout_manager.load_object_metadata

    def checked_load_metadata(modeldir, model_index):
        data = original_load_metadata(modeldir, model_index)
        if data is None:
            raise RuntimeError(
                "Missing or invalid object metadata: "
                f"{modeldir}/{model_index:05d}/metadata.json"
            )
        return data

    layout_manager.load_object_metadata = checked_load_metadata
    with query_context(False, task_class=ICL009ToyCameraTask):
        return create_official_scene(
            repo,
            "focus_camera_object",
            gpu,
            seed,
            app,
            layout,
            profile=profile,
            native_config=config,
            task_factory=ICL009ToyCameraTask,
            capture_depth=capture_depth,
        )
