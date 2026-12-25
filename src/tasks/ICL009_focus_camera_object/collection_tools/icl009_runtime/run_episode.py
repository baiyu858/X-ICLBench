#!/usr/bin/env python3
"""Run one ICL009 physical toy-camera episode."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(os.environ.get("ICL009_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
RUNTIME_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from icl009_runtime.capture import CAMERA_NAMES, DATASET_SCHEMA
from icl009_runtime.catalog import EPISODES_PER_SPLIT


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robodojo-root", type=Path, default=ROOT / "work" / "RoboDojo")
    parser.add_argument("--task-config", type=Path, default=RUNTIME_DIR / "config.yml")
    parser.add_argument("--render-gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--layout-metadata", type=Path, required=True)
    parser.add_argument("--layout-index", type=int, required=True)
    parser.add_argument("--split", choices=("clean", "hard"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hard-batch-seed", type=int, default=42)
    parser.add_argument("--table-color", type=float, nargs=3, default=(0.352332, 0.250585, 0.149786))
    parser.add_argument("--isolate-gpu", action="store_true")
    parser.add_argument("--keep-debug", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.layout_index < EPISODES_PER_SPLIT:
        parser.error("--layout-index must be in [0,74]")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    metadata = json.loads(args.layout_metadata.read_text(encoding="utf-8"))
    if metadata.get("split") != args.split:
        parser.error("Layout metadata split does not match --split")
    if metadata.get("episode_index") != args.layout_index:
        parser.error("Layout metadata episode index does not match --layout-index")
    args.hard = args.split == "hard"
    return args


def initial_result(args):
    return {
        "success": False,
        "score": 0.0,
        "seed": args.seed,
        "events": [],
        "failure_reasons": [],
        "environment": "official",
        "planner_backend": "curobo",
        "dataset_split": args.split,
        "layout_index": args.layout_index,
        "hard_episode_index": args.layout_index if args.hard else None,
        "hard_batch_seed": args.hard_batch_seed if args.hard else None,
        "physical_gpu": args.render_gpu,
        "physics_dt_s": 0.004,
        "video_fps": 30,
        "recording_camera_names": list(CAMERA_NAMES),
        "task_id": "ICL009",
        "task_name": "focus_camera_object",
        "dataset_schema_version": DATASET_SCHEMA,
        "layout_resampled": False,
        "object_pose_commands_after_reset": 0,
        "grasp_attachment_constraints": 0,
    }


def export_previews(output_dir):
    import imageio.v2 as imageio

    video = output_dir / "video.mp4"
    if not video.is_file():
        return []
    reader = imageio.get_reader(video)
    try:
        first = reader.get_data(0)
        frame_count = reader.count_frames()
        last = reader.get_data(max(0, frame_count - 1))
    finally:
        reader.close()
    imageio.imwrite(output_dir / "start.png", first)
    imageio.imwrite(output_dir / "end.png", last)
    return ["start.png", "end.png"]


def main():
    total_started = time.monotonic()
    os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "0.0.0")
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    args = parse_args()
    result = initial_result(args)
    app = None
    episode = None
    try:
        from core.common.official_launch import launch_official_app, prepare_cuda_launch

        selection = prepare_cuda_launch(args.render_gpu, isolate_cuda=args.isolate_gpu)
        result["gpu_selection"] = selection
        launch_gpu = args.render_gpu
        simulation_args = copy_args(args, render_gpu=selection["cuda_gpu"])
        app = launch_official_app(
            args.robodojo_root,
            launch_gpu,
            isolate_cuda=args.isolate_gpu,
            isaaclab_root=os.environ.get("ROBODOJO_ISAACLAB_ROOT"),
            extra_kit_args=os.environ.get("ROBODOJO_EXTRA_KIT_ARGS", ""),
        )
        robodojo_root = args.robodojo_root.resolve()
        utils_shim_root = ROOT / "python_shims"
        if str(utils_shim_root) in sys.path:
            sys.path.remove(str(utils_shim_root))
        sys.path.insert(0, str(utils_shim_root))
        sys.path[:] = [
            path for path in sys.path
            if not path.rstrip("/").endswith("/cv2/utils")
        ]
        if str(robodojo_root) not in sys.path:
            sys.path.insert(0, str(robodojo_root))
        elif sys.path[0] != str(robodojo_root):
            sys.path.remove(str(robodojo_root))
            sys.path.insert(0, str(robodojo_root))
        utils_path = robodojo_root / "utils"
        utils_module = sys.modules.get("utils")
        shim_utils_path = utils_shim_root / "utils"
        for module_name in [
            name for name in sys.modules
            if name == "utils" or name.startswith("utils.")
        ]:
            del sys.modules[module_name]
        spec = importlib.util.spec_from_file_location(
            "utils",
            shim_utils_path / "__init__.py",
            submodule_search_locations=[str(shim_utils_path)],
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot create RoboDojo utils shim")
        utils_module = importlib.util.module_from_spec(spec)
        sys.modules["utils"] = utils_module
        spec.loader.exec_module(utils_module)
        importlib.invalidate_caches()
        try:
            importlib.import_module("utils.cluttered_generator")
        except BaseException:
            result["utils_package"] = {
                "path": getattr(utils_module, "__path__", None),
                "module": getattr(utils_module, "__file__", None),
            }
            raise
        from icl009_runtime.expert import ToyCameraEpisode

        episode = ToyCameraEpisode(simulation_args, app, result)
        episode.run()
    except BaseException as exc:
        result["success"] = False
        result["failure_reasons"].append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        if episode is not None:
            result["steps_completed"] = int(getattr(episode, "step_count", 0))
            result["video_frames"] = int(getattr(episode, "frame_count", 0))
            result["simulation_elapsed_s"] = (
                result["steps_completed"] * episode.physics_dt
            )
            try:
                episode.close()
            except BaseException as exc:
                result["success"] = False
                result["failure_reasons"].append(f"Capture cleanup failed: {exc}")
                traceback.print_exc()
            if result["video_frames"] > 0:
                try:
                    from icl009_runtime.capture import validate_recorded_cameras

                    result["camera_validation"] = validate_recorded_cameras(
                        args.output_dir, result
                    )
                except BaseException as exc:
                    result["success"] = False
                    result["failure_reasons"].append(
                        f"Five-camera recording validation failed: {exc}"
                    )
                    traceback.print_exc()
                try:
                    result.setdefault("dataset_files", []).extend(
                        export_previews(args.output_dir)
                    )
                except BaseException as exc:
                    result["success"] = False
                    result["failure_reasons"].append(
                        f"Start/end preview export failed: {exc}"
                    )
        result["wall_elapsed_s"] = time.monotonic() - total_started
        result["dataset_files"] = list(
            dict.fromkeys(
                result.get("dataset_files", [])
                + [
                    "result.json",
                    "instruction.txt",
                    "source_layout.json",
                    "layout_metadata.json",
                    "trajectory.jsonl",
                    "joint_trajectory.jsonl",
                    "ee_pose_world.jsonl",
                    "ee_delta_world.jsonl",
                    "video_frames.jsonl",
                    "depth.parquet",
                    "video.mp4",
                    "video_left_wrist.mp4",
                    "video_right_wrist.mp4",
                    "video_left_front.mp4",
                    "video_right_front.mp4",
                ]
            )
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "instruction.txt").write_text(
            result.get(
                "instruction",
                "Hold the child toy camera so its lens points at the target toy.",
            )
            + "\n",
            encoding="utf-8",
        )
        (args.output_dir / "result.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        # Persist a complete result before Kit shutdown. Some Isaac Sim
        # versions terminate the Python process directly from app.close(),
        # which otherwise loses an already-validated successful episode.
        if app is not None:
            try:
                app.close(wait_for_replicator=False)
            except SystemExit:
                pass
            except BaseException as exc:
                result["failure_reasons"].append(f"App shutdown failed: {exc}")
                (args.output_dir / "result.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
        print(
            "[ICL009 RESULT] "
            + json.dumps(
                {
                    "success": result["success"],
                    "output": str(args.output_dir),
                    "failure_reasons": result["failure_reasons"],
                }
            ),
            flush=True,
        )
    return 0 if result["success"] else 1


def copy_args(args, **updates):
    from types import SimpleNamespace

    values = vars(args).copy()
    values.update(updates)
    return SimpleNamespace(**values)


if __name__ == "__main__":
    raise SystemExit(main())
