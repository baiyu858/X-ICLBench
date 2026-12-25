"""Native ICL041 worker. Reuse one Kit process, with deterministic episode inputs."""
import argparse
import hashlib
from collections import deque
import json
from pathlib import Path
import site
from types import SimpleNamespace
import traceback

from layouts import digest, layout_for, native_layout

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "runtime/RoboDojo"

def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temp.replace(path)

def collect(env, cfg, source, visual_layout, visuals, output, args):
    import copy
    import numpy as np
    from omegaconf import OmegaConf
    from env.robot_manager.control_manager import MetaControl
    from shared_runtime.native_x5 import NativeJointView, NativeX5Arm, numpy_value
    from shared_runtime.tiled_video_capture import RGBVideoRecorder
    from video_writer import encoder_for
    from task_packages.T32_sort_blocks_size.tools.t32_dataset import T32Modalities, capture_due
    from expert import CupExpert, CupPlanner, OPEN, pose

    asset_provenance = ROOT / "reports/assets.json"
    assets_sha = hashlib.sha256(asset_provenance.read_bytes()).hexdigest()
    source_sha = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (ROOT/"tools/layouts.py", ROOT/"tools/expert.py", Path(__file__),
                            REPO/"task/RoboDojo/tasks/cover_blocks_memory.py",
                            REPO/"task/RoboDojo/tasks/cover_blocks.py")}
    result = {"assets_manifest_sha256": assets_sha, "source_sha256": source_sha, "success": False, "task": "ICL041_cover_blocks_memory", "seed": source["seed"],
              "slot": source["slot"], "family": source["family"], "visual_overrides": visuals,
              "physics_dt_s": float(cfg.sim.dt), "physical_gpu": args.gpu}
    manager = env.robot_manager
    manager.set_origin_endpose()
    manager.set_robot_init_state()
    env.reward_manager.init_state()
    env.run_reward()
    objects = {str(obj.instance_config["label"]): obj for obj in
               env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values()}
    if set(objects) != {"red", "green", "blue", "cup0", "cup1", "cup2"}:
        raise RuntimeError(f"Unexpected task inventory {sorted(objects)}")
    ep = SimpleNamespace(native_env=env, manager=manager, repo=REPO, physics_dt=float(cfg.sim.dt),
                         result=result, args=SimpleNamespace(output_dir=output), pending_controls={},
                         stage=env.scene_manager.stage, step_count=0, frame_count=0,
                         native_objects=objects, stability_samples=deque(maxlen=31),
                         configs=OmegaConf.to_container(cfg.robot.robots, resolve=True))
    ep.robots = [NativeJointView(key) for key in manager.robot_key]
    ep.arms = [NativeX5Arm(ep, index) for index in range(len(ep.robots))]
    for arm in ep.arms:
        q = arm.robot.get_joint_positions()
        arm.command(q[arm.arm], OPEN)
    recorder = None
    writer = None
    expert = None
    hard_evidence = None
    def step(record=True):
        env.step([MetaControl(copy.deepcopy(ep.pending_controls))])
        env.sim_step(render=False)
        if not record:
            return
        ep.step_count += 1
        if capture_due(ep.step_count, recorder.frame_count if recorder else ep.frame_count + 1, ep.physics_dt):
            env.reward_manager.step()
            if recorder is None:
                expert.sample()
                ep.frame_count += 1
            else:
                recorder.capture(force=True)

    try:
        for _ in range(round(.30 / ep.physics_dt)):
            step(record=False)
        initial_layout = {"source": source, "native": visual_layout,
                          "actual": {name: {"position": pose(obj)[0].tolist(),
                                            "quaternion_wxyz": pose(obj)[1].tolist()}
                                     for name, obj in objects.items()},
                          "profile": visuals["scene_interface"]}
        if args.replay:
            replay = json.loads(args.replay.read_text())
            error = max(np.linalg.norm(np.array(obj["position"]) -
                                       np.array(replay["actual"][name]["position"]))
                        for name, obj in initial_layout["actual"].items())
            result["replay_start_max_position_error_m"] = float(error)
            if error > .002 or digest(replay["profile"]) != digest(initial_layout["profile"]):
                raise RuntimeError("Replay initial physics poses or scene profile differ from the source")
        initial_layout["sha256"] = digest(initial_layout)
        result["layout_sha256"] = initial_layout["sha256"]
        write_json(output / "layout.json", initial_layout)
        write_json(output / "seed.json", {"seed": source["seed"], "slot": source["slot"]})
        if args.hard:
            from hard import apply as apply_hard, HeadEvidence
            plan = apply_hard(env,objects,source,args,output)
            result["hard_attempt"] = args.attempt
            result["hard_scene"] = {"plan_sha256":plan["plan_sha256"],"seed":plan["seed"]}
            ep.hard_distractors = plan["distractors"]
            baseline_result = (args.hard_replay.parent / "result.json" if args.hard_replay else None)
            if baseline_result is None or not baseline_result.is_file():
                baseline_result = ROOT / "datasets/clean" / f"episode_{source['slot']:03d}" / "result.json"
            baseline = json.loads(baseline_result.read_text())
            picks = [event for event in baseline["events"] if event["event"] == "grasp_selected"]
            ep.hard_grasp_hints = {(index < 3, event["cup"]): event for index, event in enumerate(picks)}
            clutter_proxies = [proxy for arm in baseline.get("native_collision_proxies", {}).values()
                               for key, proxy in arm.items() if key.startswith("hard_clutter_")]
            ep.hard_clutter_axis_aligned = bool(clutter_proxies) and all(
                "axes" not in proxy for proxy in clutter_proxies)
            result["hard_clutter_proxy_policy"] = (
                "measured_axis_aligned" if ep.hard_clutter_axis_aligned else "oriented")
            if not args.no_video:
                hard_evidence=HeadEvidence(ep,plan,output)
        if not args.no_video:
            print("Starting five-camera capture", flush=True)
            writer = T32Modalities(ep)
            # Older shared T32 adapters omit the result reference required by
            # the current shared RGBVideoRecorder integration.
            writer.result = result
            recorder = RGBVideoRecorder(env, output / "video.mp4", camera_name="cam_head", fps=30,
                                        every_steps=1, all_cameras=True, include_third_person=True,
                                        episode_writer=writer)
            recorder._imageio, result["video_encoder"] = encoder_for(ROOT)
        expert = CupExpert(ep, step, fast=args.fast)
        result["speed_profile"] = "fast_clean_v1" if args.fast else "original"
        def snapshot():
            state = expert.sample()
            if hard_evidence is not None:
                hard_evidence.observe(expert.phase)
            return state
        ep.snapshot = snapshot
        if args.scene_only:
            from pxr import Usd, UsdPhysics
            obj = objects["cup0"]
            result["cup_colliders"] = [str(prim.GetPath()) + ":" + str(
                UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
                for prim in Usd.PrimRange(ep.stage.GetPrimAtPath(obj.prim_path))
                if prim.HasAPI(UsdPhysics.CollisionAPI)]
        else:
            ep.curobo_backend = CupPlanner(ep)
        with (output / "video_frames.jsonl").open("w") as ep.video_index, (output / "trajectory.jsonl").open("w") as ep.trajectory:
            if recorder is not None:
                writer.configure()
                recorder.warmup(render_frames=10)
            if not args.scene_only:
                expert.run()
                result["motion_duration_s"] = ep.step_count * ep.physics_dt
                if args.fast and result["motion_duration_s"] > 47.:
                    raise RuntimeError(f"Fast profile exceeded 47 s: {result['motion_duration_s']:.2f}")
                result["reward"] = env.reward_manager.get_reward()
                if result["reward"] != [1.0]:
                    raise RuntimeError(f"Native staged reward failed: {result['reward']}")
            if hard_evidence is not None and not args.scene_only:
                result["hard_head_visibility"]=hard_evidence.finish()
            if recorder is not None:
                result["video_frames"] = recorder.frame_count
                writer.close()
                recorder.close()
                recorder = None
            result["success"] = not (args.no_video or args.scene_only)
            result["diagnostic_passed"] = True
    except BaseException as error:
        result.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        print(result["traceback"], flush=True)
    finally:
        write_json(output / "result.json", result)
        if writer is not None and not writer.closed:
            writer.close()
        if recorder is not None:
            recorder.close()
        if hard_evidence is not None:
            hard_evidence.close()
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--scene-only", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--hard-replay", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.hard_replay and not args.hard:
        parser.error("--hard-replay requires --hard")
    if args.hard and (not args.fast or not args.replay):
        parser.error("Hard requires --fast with a saved Clean task layout")
    out = args.output.resolve()
    out.relative_to(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    if args.replay:
        replay = json.loads(args.replay.read_text())
        if replay.pop("sha256") != digest(replay):
            raise ValueError("Replay layout checksum mismatch")
        source = replay["source"]
        visual_layout = replay["native"]
    else:
        source = layout_for(args.slot, args.attempt)
        visual_layout = native_layout(source)
    import isaacsim
    for base in site.getsitepackages():
        for ext in Path(base).glob("isaacsim/exts/isaacsim.core.*"):
            package = ext / "isaacsim"
            if package.is_dir() and str(package) not in isaacsim.__path__:
                isaacsim.__path__.append(str(package))
    from shared_runtime.gpu_identity import resolve_gpu_selection
    from shared_runtime.official_launch import launch_official_app
    selection = resolve_gpu_selection(args.gpu, graphics_order="kit_pci")
    print("GPU selection", selection, flush=True)
    app = env = None
    status = 1
    try:
        app = launch_official_app(REPO, args.gpu, isolate_cuda=True, gpu_selection=selection,
                                  isaaclab_root=REPO / "third_party/IsaacLab",
                                  extra_kit_args="--/app/settings/persistent=false --/app/extensions/registryEnabled=false")
        print("Kit ready", flush=True)
        from shared_runtime.official_environment import load_official_config
        from shared_runtime.official_scene import create_official_scene
        from shared_runtime.render_sync import configure_render_sync
        from task.RoboDojo.tasks.cover_blocks_memory import cover_blocks_memory
        cfg = load_official_config(REPO, "cover_blocks_memory", 0, source["seed"], capture_depth=True)
        configure_render_sync(cfg)
        env, cfg, visuals = create_official_scene(REPO, "cover_blocks_memory", 0, source["seed"], app,
                                                 visual_layout, native_config=cfg,
                                                 task_factory=cover_blocks_memory, capture_depth=True)
        print("Scene ready", flush=True)
        result = collect(env, cfg, source, visual_layout, visuals, out, args)
        if result.get("success"):
            from task_packages.T32_sort_blocks_size.tools.t32_dataset import validate_modalities
            result["modalities_verified"] = validate_modalities(out, result)
            write_json(out / "result.json", result)
        status = 0 if result.get("diagnostic_passed") else 1
    except BaseException as error:
        print(traceback.format_exc(), flush=True)
        write_json(out / "fatal.json", {"error": str(error), "traceback": traceback.format_exc()})
    finally:
        if env is not None:
            env.close()
        write_json(out / "worker_status.json", {"status":status})
        if app is not None:
            app.close(wait_for_replicator=False)
    return status

if __name__ == "__main__":
    raise SystemExit(main())
