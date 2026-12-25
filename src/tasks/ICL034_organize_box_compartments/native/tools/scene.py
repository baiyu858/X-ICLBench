"""Create the standard scene and run one physical smoke, expert or replay episode."""
import argparse
import hashlib
import json
from pathlib import Path
import site
import sys
import traceback

import numpy as np

from spec import OPEN_DEG, ROOT, TARGETS, TASK, digest, layout_for, save

REPO = ROOT / "runtime/RoboDojo"


def arr(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=["smoke", "expert", "replay"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-source", type=Path)
    parser.add_argument("--dry-expert", action="store_true")
    parser.add_argument("--lid-probe", action="store_true")
    args = parser.parse_args()
    if args.lid_probe and not (args.mode == "expert" and args.dry_expert and not args.replay_source):
        parser.error("--lid-probe requires dry expert mode")
    out = args.output.resolve()
    out.relative_to(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    result = {"task": TASK, "mode": args.mode, "success": False}
    app = env = None
    try:
        layout = layout_for(args.seed)
        if args.replay_source:
            source = args.replay_source.resolve()
            source.relative_to(ROOT)
            layout = json.loads((source / "source_layout.json").read_text())
            args.seed = json.loads((source / "seed.json").read_text())["seed"]
        from shared_runtime.gpu_identity import resolve_gpu_selection
        from shared_runtime.official_launch import launch_official_app
        selection = resolve_gpu_selection(args.gpu, graphics_order="kit_pci")
        save(out / "gpu.json", selection)
        print("Launching official app", flush=True)
        app = launch_official_app(REPO, args.gpu, isolate_cuda=True, gpu_selection=selection,
            extra_kit_args=f"--/log/file={out / 'kit.log'} --/app/settings/persistent=false --/app/extensions/registryEnabled=false --/app/extensions/fsWatcherEnabled=false")
        import isaacsim
        for base in site.getsitepackages():
            for extension in Path(base).glob("isaacsim/exts/isaacsim.core.*"):
                namespace = str(extension / "isaacsim")
                if Path(namespace).is_dir() and namespace not in list(isaacsim.__path__):
                    isaacsim.__path__.append(namespace)
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import complete_native_fixture_layout, load_official_config
        from shared_runtime.official_scene import create_official_scene
        import carb
        from shared_runtime.camera_stand import ensure_camera_stand
        from articulation_compat import native_fixed_root_compatibility
        from task_env import icl034_organize_box_compartments

        config = load_official_config(REPO, "store_tools_in_toolbox", 0, args.seed, capture_depth=True)
        config.task_env = OmegaConf.create({})
        if args.mode != "expert":
            for robot in config.robot.robots:
                robot.need_planner = False
        # The official CPU scene manager skips articulations with Fabric on.
        # Match the laptop task's CPU/USD pose transport.
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/updateToUsd", True)
        settings.set_bool("/physics/disableContactProcessing", False)
        layout = ensure_camera_stand(complete_native_fixture_layout(layout, config.scene))
        background = layout.get("Background")
        if isinstance(background, dict) and "default" in background:
            background.setdefault("category_name", background["default"])
        save(out / "source_layout.json", layout)
        save(out / "seed.json", {
            "seed": args.seed, "profile": "clean", "layout_family": args.seed % 4,
            "initial_hinge_deg": -OPEN_DEG, "source_layout_sha256": digest(layout),
        })
        assets = {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for pattern in ("object.usd", "metadata.json")
            for p in (ROOT / "assets").glob(f"Object/RoboDojo/*/*/00000/{pattern}")
        }
        if args.replay_source:
            expected_layout = json.loads((source / "seed.json").read_text())["source_layout_sha256"]
            if digest(layout) != expected_layout or assets != json.loads((source / "asset_hashes.json").read_text()):
                raise RuntimeError("Replay layout or asset fingerprint differs from collection")
        save(out / "asset_hashes.json", assets)
        code = [ROOT / "tools/scene.py", ROOT / "tools/run.sh", *sorted((ROOT / "src").glob("*.py"))]
        save(out / "source_hashes.json", {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code
        })
        print("Creating native scene", flush=True)
        with native_fixed_root_compatibility():
            env, config, visuals = create_official_scene(REPO, TASK, 0, args.seed, app, layout,
                native_config=config, task_factory=icl034_organize_box_compartments, capture_depth=True)
        settings.set_bool("/physics/updateToUsd", True)
        save(out / "scene_profile.json", visuals)
        toolbox, = [obj for obj in env.scene_manager.get_objects(env_ids=[0], object_type="articulation").values()
                     if obj.instance_config.get("label") == "toolbox"]
        props = {obj.instance_config["label"]: obj
                 for obj in env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values()
                 if obj.instance_config.get("label") in TARGETS}
        if props.keys() != TARGETS.keys():
            raise RuntimeError(f"Missing rigid props, found {list(props)}")
        dt = float(config.sim.dt)
        import torch
        initial_angle = float(np.degrees(arr(toolbox.get_joint_positions())[0]))
        print("Hinge before reset:", initial_angle, flush=True)
        toolbox.set_current_joint_positions([-np.radians(OPEN_DEG)])
        toolbox.set_joint_velocities(torch.zeros(1, dtype=torch.float32))
        for _ in range(round(.6 / dt)):
            env.sim_step(render=False)
        angle = float(np.degrees(arr(toolbox.get_joint_positions())[0]))
        inventory = {label: arr(obj.get_world_pose()[0]).reshape(3).tolist() for label, obj in props.items()}
        inventory.update(toolbox=arr(toolbox.get_world_pose()[0]).reshape(3).tolist(), hinge_deg=angle)
        save(out / "initial_inventory.json", inventory)
        print("Settled inventory", inventory, flush=True)
        if not -OPEN_DEG - 2 < angle < -OPEN_DEG + 5:
            raise RuntimeError(f"Open lid does not remain stable, observed {angle:.2f} degrees")
        if args.mode == "smoke":
            from core.common.episode_recorder import EpisodeRecorder
            recorder = EpisodeRecorder(env, config, out, dt, bounded_video_encoder=True)
            try:
                for step in range(round(.5 / dt)):
                    env.sim_step(render=False)
                    recorder.tick(step + 1)
            finally:
                recorder.close()
            from validate_episode import validate_modalities
            result["modalities"] = validate_modalities(out, require_dynamic=False)
            result["success"] = result["modalities"]["passed"]
        else:
            from expert import run_expert
            result.update(run_expert(env, config, props, toolbox, out, dt, args.replay_source, args.dry_expert, args.lid_probe))
    except Exception as error:
        result.update(success=False, error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
    finally:
        save(out / "result.json", result)
        if env is not None:
            env.close()
        if app is not None:
            app.close(wait_for_replicator=False)
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
