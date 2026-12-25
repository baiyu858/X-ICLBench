"""Inspect the official laptop articulation and record a Clean diagnostic."""
import argparse
import copy
import faulthandler
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("ICL018_ROBODOJO_REPO", "/data0/ouziyi/workspace/RoboDojo"))
ASSET_VARIANTS = (
    "standard", "dark_rubber_feet", "matte_lid_grip", "closed_lid", "closed_lid_grip",
    "closed_lid_weighted", "closed_lid_supported", "closed_lid_antislip",
)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session", type=int, default=0, choices=range(75))
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--hard-clutter-retry", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--motion", action="store_true")
    modes.add_argument("--expert", action="store_true")
    modes.add_argument("--replay-source", type=Path)
    parser.add_argument("--replay-diagnostic", action="store_true")
    parser.add_argument("--planned-capture", action="store_true")
    parser.add_argument("--revise-hard-scene-from", type=Path)
    parser.add_argument("--skip-warmup-step", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--faster-motion", action="store_true")
    parser.add_argument("--asset-variant", choices=ASSET_VARIANTS, default="closed_lid")
    parser.add_argument("--contact-edge", choices=("front", "left", "right"), default="front")
    parser.add_argument("--edge-calibrated", action="store_true")
    parser.add_argument("--screen-open-route", action="store_true")
    parser.add_argument("--lookahead-open-wrist", action="store_true")
    parser.add_argument("--edge-station", type=float)
    parser.add_argument("--grasp-roll-pitch", type=float, nargs=2, metavar=("ROLL", "PITCH"))
    parser.add_argument("--open-step-deg", type=float, choices=(4., 6.), default=6.)
    parser.add_argument("--lip-lift-mm", type=float, choices=(0., 5., 8.), default=0.)
    parser.add_argument("--grasp-backoff-mm", type=float, choices=(8., 10., 12., 14., 16.), default=12.)
    parser.add_argument("--search-grasp-yaw", action="store_true")
    parser.add_argument("--front-wrist-range", type=float, choices=(65., 80., 90.), default=65.)
    parser.add_argument("--layout-offset", type=float, nargs=2, metavar=("DX", "DY"), default=(0., 0.))
    parser.add_argument("--layout-yaw-deg", type=float, default=0.)
    parser.add_argument("--adaptive-wrist", action="store_true")
    parser.add_argument("--regrasp-at", type=float)
    parser.add_argument("--open-angle", type=float, choices=(92.5, 94., 96., 100.), default=96.)
    parser.add_argument("--press-close-at", type=float, choices=(55., 65., 75., 85.))
    parser.add_argument("--press-from-peak", action="store_true")
    parser.add_argument("--press-other-arm", action="store_true")
    parser.add_argument("--oblique-press", action="store_true")
    parser.add_argument("--side-entry-press", action="store_true")
    parser.add_argument("--press-top-edge", action="store_true")
    parser.add_argument("--press-centering", action="store_true")
    parser.add_argument("--overhead-seating", action="store_true")
    parser.add_argument("--finish-open-with-press", action="store_true")
    parser.add_argument("--press-on-close-stall", action="store_true")
    parser.add_argument("--press-after-reverse", action="store_true")
    parser.add_argument("--regrasp-after-reverse", action="store_true")
    parser.add_argument("--close-centering-mm", type=float, default=0.)
    parser.add_argument("--open-centering-mm", type=float, choices=(0., 4., 8.), default=0.)
    parser.add_argument("--open-vertical-feedback", action="store_true")
    parser.add_argument("--brace-at-deg", type=float, choices=(18., 25., 40., 55.))
    parser.add_argument("--close-step-deg", type=float, choices=(3., 4., 6.), default=6.)
    parser.add_argument("--staged-release", action="store_true")
    parser.add_argument("--release-gap-mm", type=float, choices=(10., 14., 18.), default=14.)
    parser.add_argument("--seating-retry", action="store_true")
    parser.add_argument("--seat-after-release", action="store_true")
    parser.add_argument("--closing-grip-mm", type=float, choices=(.5, 2., 3.5), default=.5)
    parser.add_argument("--opening-grip-mm", type=float, choices=(.5, 2., 3.5), default=.5)
    parser.add_argument("--close-wrist-policy", choices=("nearest", "current", "reverse", "reverse_regrasp", "feedback"), default="nearest")
    parser.add_argument("--regrasp-edge", choices=("front", "left", "right"), default="front")
    parser.add_argument("--alternate-close-regrasp", action="store_true")
    parser.add_argument("--reset-before-close-grasp", action="store_true")
    parser.add_argument("--other-arm-close-grasp", action="store_true")
    parser.add_argument("--recover-open-grasp", action="store_true")
    parser.add_argument("--retain-opening-grip", action="store_true")
    parser.add_argument("--screen-regrasp-closure", action="store_true")
    parser.add_argument("--regrip-at-peak-mm", type=float, choices=(-6., 4., 8.))
    parser.add_argument("--align-peak-grip", action="store_true")
    parser.add_argument("--arm", type=int, choices=(0, 1))
    args = parser.parse_args(argv)
    translation_limit = .088 if args.hard else {28: .105, 35: .085, 40: .085}.get(args.session, .060)
    if (not all(math.isfinite(value) for value in args.layout_offset)
            or sum(value ** 2 for value in args.layout_offset) > (translation_limit + 1e-7) ** 2):
        parser.error(f"layout translation for this session must be at most {translation_limit * 100:g} cm")
    if not -12. <= args.layout_yaw_deg <= 12.:
        parser.error("layout yaw adjustment must be within 12°")
    if not 0. <= args.close_centering_mm <= 8.:
        parser.error("closing correction must be within 0–8 mm")
    if args.regrasp_at is not None and (not args.expert or not 20. <= args.regrasp_at <= 80.):
        parser.error("regrasp requires the expert and an angle between 20 and 80 degrees")
    if args.finish_open_with_press and not (args.expert and args.press_from_peak):
        parser.error("finishing by pressing requires the expert and closing by pressing")
    if args.press_other_arm and not (args.expert and (args.press_from_peak or args.press_after_reverse)):
        parser.error("closing with the other arm requires the expert and closing by pressing")
    if args.other_arm_close_grasp and not args.reset_before_close_grasp:
        parser.error("switching arms for closing requires resetting the opening arm")
    if args.edge_station is not None and not .035 <= args.edge_station <= .115:
        parser.error("edge station must be within the lid")
    if args.grasp_roll_pitch is not None:
        roll, pitch = args.grasp_roll_pitch
        if args.edge_station is None or roll not in (0., 180.) or not -70. <= pitch <= 70.:
            parser.error("recorded grasp requires an edge station, roll 0° or 180°, and pitch within 70°")
    if args.replay_diagnostic and args.replay_source is None:
        parser.error("--replay-diagnostic requires --replay-source")
    if args.planned_capture and (args.replay_source is None or args.no_video or args.replay_diagnostic):
        parser.error("--planned-capture requires five-camera replay of a physically valid plan")
    if args.revise_hard_scene_from is not None:
        if not args.planned_capture:
            parser.error("--revise-hard-scene-from requires --planned-capture")
        args.revise_hard_scene_from = args.revise_hard_scene_from.resolve()
        args.revise_hard_scene_from.relative_to(ROOT)
    if args.skip_warmup_step and not args.planned_capture:
        parser.error("skipping the render warmup physics step requires planned capture")
    if args.replay_source is not None:
        args.replay_source = args.replay_source.resolve()
        args.replay_source.relative_to(ROOT)
        if any(args.layout_offset) or args.layout_yaw_deg:
            parser.error("replay uses the exact source layout")
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    return args


def start_app(gpu):
    from shared_runtime.gpu_identity import resolve_gpu_selection
    from shared_runtime.official_launch import launch_official_app

    selection = resolve_gpu_selection(gpu, graphics_order="kit_pci")
    print("Starting Isaac Sim")
    return launch_official_app(REPO, gpu, gpu_selection=selection, isolate_cuda=True,
                               isaaclab_root=REPO / "third_party/IsaacLab",
                               extra_kit_args="--/validate/p2p/enabled=false")


def run_one(args, app):
    args.output.mkdir(parents=True, exist_ok=False)
    env = None
    try:
        import carb
        from env.environment.task_env import TaskEnv
        from env.robot_manager.control_manager import MetaControl
        from omegaconf import OmegaConf
        from pxr import UsdPhysics
        from shared_runtime.native_x5 import NativeJointView, NativeX5Arm, numpy_value
        from shared_runtime.official_environment import load_official_config
        from shared_runtime.official_scene import create_official_scene
        from shared_runtime.native_recording import NativeRecording
        from shared_runtime.lerobot_storage import DepthParquetWriter

        class LaptopProbeTask(TaskEnv):
            def run_reward(self):
                return None

            def gen_instruction(self, env_idx):
                return ["Open and close the laptop."]

        print('Loading official config')
        seed = (28000 if args.hard else 18000) + args.session
        conf = load_official_config(REPO, "store_laptop_and_headphones", 0, seed, capture_depth=not args.no_video)
        conf.task_env = OmegaConf.create({})
        source = (args.replay_source / "layout.json" if args.replay_source is not None
                  else ROOT / "layouts" / ("hard" if args.hard else "clean") / f"session_{args.session:03d}.json")
        layout = json.loads(source.read_text())
        hard_reference = layout["_icl018"] if layout["_icl018"].get("profile") == "hard" else None
        if args.hard and hard_reference is None:
            raise ValueError("Hard acquisition needs a paired Hard layout")
        asset_variant = args.asset_variant
        if args.replay_source is not None:
            expected = json.loads((args.replay_source / "asset_provenance.json").read_bytes())
            saved_variant = expected.get("variant", "standard")
            if saved_variant not in ASSET_VARIANTS:
                raise ValueError("Unexpected source asset variant")
            asset_variant = saved_variant
            seed = int(layout["_icl018"]["seed"])
            conf = load_official_config(REPO, "store_laptop_and_headphones", 0, seed,
                                        capture_depth=not args.no_video)
            conf.task_env = OmegaConf.create({})
            for robot in conf.robot.robots:
                robot.need_planner = False
        asset_dir = ROOT / "assets"
        if asset_variant != "standard":
            asset_dir = asset_dir / "variants" / asset_variant
        provenance = (asset_dir / "laptop_provenance.json").read_bytes()
        asset = json.loads(provenance)
        live_asset_hash = hashlib.sha256((ROOT / asset["asset"]).read_bytes()).hexdigest()
        if asset["asset_sha256"] != live_asset_hash:
            raise ValueError("Local asset digest differs from provenance")
        if args.replay_source is not None and live_asset_hash != expected["asset_sha256"]:
            raise ValueError("Replay asset differs from the recorded asset")
        if any(args.layout_offset):
            laptop_layout, = layout["Articulation"]["laptop"]
            for index, delta in enumerate(args.layout_offset):
                laptop_layout["default_pos"][index] += delta
                key = ("xlim", "ylim")[index]
                laptop_layout[key] = [value + delta for value in laptop_layout[key]]
            layout["_icl018"]["translation_from_human_candidate_m"] = list(args.layout_offset)
        if args.layout_yaw_deg:
            laptop_layout, = layout["Articulation"]["laptop"]
            half = math.radians(args.layout_yaw_deg) / 2
            cos, sin = math.cos(half), math.sin(half)
            w, x, y, z = laptop_layout["default_ori"]
            orientation = [cos * w - sin * z, cos * x - sin * y,
                           cos * y + sin * x, cos * z + sin * w]
            laptop_layout["default_ori"] = orientation
            laptop_layout["qpos"] = orientation
            layout["_icl018"]["yaw_from_human_candidate_deg"] = args.layout_yaw_deg
        layout["_icl018"]["initial_hinge_deg"] = asset["initial_joint_position_deg"]
        (args.output / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")
        (args.output / "asset_provenance.json").write_bytes(provenance)
        layout.pop("_icl018")
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/updateToUsd", True)
        if args.expert or args.replay_source is not None:
            settings.set_bool("/physics/disableContactProcessing", False)
        print('Creating official scene')
        import env.scene_manager.layout_manager as loader
        original_objects_path = loader.OBJECTS_PATH
        loader.OBJECTS_PATH = str(asset_dir / "objects")
        try:
            env, cfg, visuals = create_official_scene(
                REPO, "store_laptop_and_headphones", 0, seed, app, layout,
                native_config=conf, task_factory=LaptopProbeTask,
                capture_depth=not args.no_video,
            )
        finally:
            loader.OBJECTS_PATH = original_objects_path
        settings.set_bool("/physics/updateToUsd", True)
        class Episode(NativeRecording):
            def open_recording(self):
                super().open_recording()
                self.depth_writer.close()
                self.depth_writer = DepthParquetWriter(
                    self.args.output_dir / "depth.parquet",
                    buffer_frames_per_camera=8,
                    compression_level=5,
                )

            def setup_video(self):
                if not args.skip_warmup_step:
                    return super().setup_video()
                # The shared renderer normally advances physics once after
                # the initial saved state. A plan without cameras has no
                # such step. Warm its render products without changing state.
                original_step = self.native_env.sim_step
                self.native_env.sim_step = lambda *_, **__: None
                try:
                    super().setup_video()
                finally:
                    self.native_env.sim_step = original_step

            def step(self):
                self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
                self.native_env.sim_step(render=False)
                self.step_count += 1
                if contacts is not None:
                    contacts.sample_forces()
                self.capture_after_step()

            def state(self, label):
                obj = self.native_objects[label]
                position, rotation = obj.get_world_pose()
                return {
                    "position_m": numpy_value(position).tolist(),
                    "quaternion_wxyz": numpy_value(rotation).tolist(),
                    "joint_positions_rad": numpy_value(obj.get_joint_positions()).tolist(),
                }


        episode = Episode()
        episode.args = SimpleNamespace(output_dir=args.output, contact_edge=args.contact_edge, edge_calibrated=args.edge_calibrated,
                                       screen_open_route=args.screen_open_route, edge_station=args.edge_station,
                                       lookahead_open_wrist=args.lookahead_open_wrist,
                                       search_grasp_yaw=args.search_grasp_yaw,
                                       front_wrist_range=args.front_wrist_range,
                                       grasp_roll_pitch=args.grasp_roll_pitch, open_step_deg=args.open_step_deg,
                                       grasp_backoff_mm=args.grasp_backoff_mm,
                                       lip_lift_mm=args.lip_lift_mm,
                                       adaptive_wrist=args.adaptive_wrist, arm=args.arm,
                                       faster_motion=args.faster_motion, regrasp_at=args.regrasp_at,
                                       regrasp_edge=args.regrasp_edge,
                                       alternate_close_regrasp=args.alternate_close_regrasp,
                                       reset_before_close_grasp=args.reset_before_close_grasp,
                                       other_arm_close_grasp=args.other_arm_close_grasp,
                                       recover_open_grasp=args.recover_open_grasp,
                                       retain_opening_grip=args.retain_opening_grip,
                                       screen_regrasp_closure=args.screen_regrasp_closure,
                                       regrip_at_peak_mm=args.regrip_at_peak_mm,
                                       align_peak_grip=args.align_peak_grip,
                                       open_centering_mm=args.open_centering_mm,
                                       open_vertical_feedback=args.open_vertical_feedback,
                                       brace_at_deg=args.brace_at_deg,
                                       close_centering_mm=args.close_centering_mm,
                                       close_step_deg=args.close_step_deg,
                                       closing_grip_mm=args.closing_grip_mm, staged_release=args.staged_release,
                                       opening_grip_mm=args.opening_grip_mm,
                                       release_gap_mm=args.release_gap_mm,
                                       seating_retry=args.seating_retry,
                                       seat_after_release=args.seat_after_release,
                                       close_wrist_policy=args.close_wrist_policy,
                                       press_from_peak=args.press_from_peak,
                                       press_other_arm=args.press_other_arm,
                                       oblique_press=args.oblique_press,
                                       side_entry_press=args.side_entry_press,
                                       press_top_edge=args.press_top_edge,
                                       press_centering=args.press_centering,
                                       overhead_seating=args.overhead_seating,
                                       press_on_close_stall=args.press_on_close_stall,
                                       press_after_reverse=args.press_after_reverse,
                                       regrasp_after_reverse=args.regrasp_after_reverse,
                                       finish_open_with_press=args.finish_open_with_press,
                                       press_close_at=args.press_close_at, open_angle=args.open_angle)
        episode.repo = REPO
        episode.result = {"source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), ROOT / "tools/laptop_expert.py",
                         ROOT / "tools/motion.py", ROOT / "tools/laptop_replay.py", source)
        }}
        if hard_reference is not None:
            snapshot_digest = REPO / "ready.sha256"
            if snapshot_digest.is_file():
                episode.result["source_sha256"]["robodojo_snapshot_manifest"] = hashlib.sha256(
                    snapshot_digest.read_bytes()).hexdigest()
            asset_root = os.environ.get("ROBODOJO_ASSET_ROOT")
            assets_digest = Path(asset_root) / "ready.sha256" if asset_root else None
            if assets_digest is not None and assets_digest.is_file():
                episode.result["source_sha256"]["robodojo_assets_manifest"] = hashlib.sha256(
                    assets_digest.read_bytes()).hexdigest()
            profile = ROOT / "tools/hard_profile.py"
            episode.result["source_sha256"][profile.name] = hashlib.sha256(profile.read_bytes()).hexdigest()
        episode.stream = episode.recorder = episode.video_index = episode.depth_writer = None
        episode.step_count = episode.frame_count = 0
        episode.pending_controls = {}
        episode.native_env = env
        episode.manager = env.robot_manager
        episode.stage = env.scene_manager.stage
        episode.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
        episode.robots = [NativeJointView(key) for key in episode.manager.robot_key]
        episode.physics_dt = float(cfg.sim.dt)
        episode.result["physics_dt_s"] = episode.physics_dt
        episode.result["camera_warmup_physics_steps"] = int(not args.no_video and not args.skip_warmup_step)
        objects = env.scene_manager.get_objects(env_ids=[0], object_type="articulation")
        laptop, = objects.values()
        episode.native_objects = {"laptop": laptop}
        episode.arms = [NativeX5Arm(episode, index) for index in range(2)]
        hard_scene = None
        saved_hard_scene = args.replay_source is not None and (args.replay_source / "hard_scene.json").is_file()
        if hard_reference is not None and (not args.no_video or saved_hard_scene):
            from hard_profile import apply_profile
            hard_scene = apply_profile(
                episode, hard_reference, args.revise_hard_scene_from or args.replay_source,
                args.hard_clutter_retry, revise_saved=args.revise_hard_scene_from is not None,
            )
            episode.result["hard_scene"] = hard_scene
        contacts = None
        if args.expert:
            from contact_trace import ContactTrace
            contacts = ContactTrace(episode)
        if args.expert or (args.replay_source is not None and not args.replay_diagnostic):
            from laptop_replay import INITIAL_CLOSED_DEG
            from math import degrees, isfinite

            initial = degrees(float(laptop.get_joint_positions()[0]))
            episode.result["initial_hinge_deg"] = initial
            if not isfinite(initial) or abs(initial) > INITIAL_CLOSED_DEG:
                raise RuntimeError(f"Initial lid is {initial:.2f} degrees before recording")
        print('Opening recording')
        episode.open_recording()
        try:
            if not args.no_video:
                if hard_scene is not None:
                    from hard_profile import check_render
                    episode.result["hard_visual_quality"] = check_render(episode, hard_scene)
                    if not episode.result["hard_visual_quality"]["passed"]:
                        raise ValueError("Hard clutter failed rendered visibility or geometry checks")
                episode.setup_video()
            if args.replay_source is None:
                for _ in range(round(.25 / episode.physics_dt)):
                    episode.step()
            else:
                from laptop_replay import physical_result, read_trace, replay
                trace_path = args.replay_source / "trajectory.jsonl"
                episode.result["replay_source_trajectory_sha256"] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
                replay_source_rows = read_trace(trace_path, episode.physics_dt)
                expected = physical_result(replay_source_rows, episode.physics_dt)
                if not expected["passed"] and not args.replay_diagnostic:
                    raise ValueError("Replay source did not pass the physical task contract")
                episode.result["replay_source_physical_result"] = expected
                replay(episode, replay_source_rows)
            if args.expert:
                import laptop_expert
                laptop_expert.run(episode)
            if args.motion:
                from motion import FREE_SECONDS, RETURN_SECONDS, execute
                from shared_runtime.native_curobo import NativeCuroboBackend
                backend = NativeCuroboBackend(episode)
                arm = episode.arms[0]
                current = arm.robot.get_joint_positions()[arm.arm]
                target = current.copy()
                target[0] += .15
                for phase, goal, seconds in (("free_space", target, FREE_SECONDS), ("return_home", current, RETURN_SECONDS)):
                    arm.phase = phase
                    path = backend.plan_joints(arm.index, arm.robot.get_joint_positions()[arm.arm], goal, phase)
                    execute(episode, arm, path, .044, seconds=seconds)
            joints = []
            from pxr import Usd
            laptop_root = episode.stage.GetPrimAtPath(str(laptop.prim_path))
            if laptop_root.HasAPI(UsdPhysics.RigidBodyAPI):
                laptop_root = laptop_root.GetParent()
            for prim in Usd.PrimRange(laptop_root):
                if prim.IsA(UsdPhysics.RevoluteJoint):
                    joint = UsdPhysics.RevoluteJoint(prim)
                    joints.append(dict(path=str(prim.GetPath()), axis=joint.GetAxisAttr().Get(),
                                       lower=joint.GetLowerLimitAttr().Get(), upper=joint.GetUpperLimitAttr().Get(),
                                       body0=[str(p) for p in joint.GetBody0Rel().GetTargets()],
                                       body1=[str(p) for p in joint.GetBody1Rel().GetTargets()]))
            episode.result.update(physx_steps=episode.step_count, frames=episode.frame_count, joints=joints,
                                  root_pose=[numpy_value(x).tolist() for x in laptop.get_world_pose()],
                                  joint_rad=numpy_value(laptop.get_joint_positions()).tolist(),
                                  scene=visuals, seed=seed, diagnostic=True, success=False)
        except BaseException:
            try:
                episode.close_recording()
            except BaseException:
                (args.output / "recording_error.txt").write_text(traceback.format_exc())
            raise
        else:
            episode.close_recording()
        finally:
            if contacts is not None:
                contacts.close()
        if args.expert or args.replay_source is not None:
            from laptop_replay import fidelity, physical_result, read_trace

            actual_rows = read_trace(args.output / "trajectory.jsonl", episode.physics_dt)
            result = physical_result(actual_rows, episode.physics_dt)
            episode.result["physical_result"] = result
            if hard_scene is not None:
                from hard_profile import check_motion_clearance

                clearance = check_motion_clearance(episode, args.output / "trajectory.jsonl", hard_scene)
                episode.result["hard_motion_clearance"] = clearance
                if not clearance["passed"]:
                    raise ValueError("Measured X5 link clearance failed in the Hard scene")
            if args.replay_source is not None:
                episode.result["replay_fidelity"] = fidelity(actual_rows, replay_source_rows)
                episode.result["replay_validated"] = (
                    result["passed"] and episode.result["replay_fidelity"]["passed"])
                if args.planned_capture and episode.result["replay_validated"]:
                    source_report = (args.replay_source / "diagnostic.json").read_bytes()
                    planned = json.loads(source_report)
                    if (planned.get("planner_backend") != "curobo"
                            or not planned.get("laptop_contact_pilot_passed")
                            or not planned.get("physical_result", {}).get("passed")
                            or planned.get("planned_capture_source") is not None):
                        raise ValueError("Capture source is not an original successful cuRobo execution")
                    for name in ("curobo_planner_calls.jsonl", "curobo_nominal_paths.jsonl",
                                 "curobo_scene_snapshots.jsonl"):
                        os.link(args.replay_source / name, args.output / name)
                    episode.result.update(
                        planner_backend="curobo", laptop_contact_pilot_passed=True,
                        planned_capture_source={
                            "episode": str(args.replay_source.relative_to(ROOT)),
                            "diagnostic_sha256": hashlib.sha256(source_report).hexdigest(),
                            "trajectory_sha256": episode.result["replay_source_trajectory_sha256"],
                        },
                    )
        (args.output / "diagnostic.json").write_text(json.dumps(episode.result, indent=2) + "\n")
    except BaseException:
        (args.output / "error.txt").write_text(traceback.format_exc())
        if 'episode' in locals():
            (args.output / "partial_diagnostic.json").write_text(json.dumps(episode.result, indent=2) + "\n")
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()


def main():
    argv = sys.argv[1:]
    group = len(argv) == 2 and argv[0] == "--probe-group"
    if group:
        path = Path(argv[1]).resolve()
        path.relative_to(ROOT)
        probes = [parse_args(arguments) for arguments in json.loads(path.read_text())]
        if len(probes) < 2 or any(
            not p.no_video or not p.expert or p.gpu != probes[0].gpu for p in probes
        ):
            raise ValueError("A probe group needs at least two expert diagnostics on one GPU")
    else:
        probes = [parse_args(argv)]
    faulthandler.dump_traceback_later(150, repeat=True)
    app = start_app(probes[0].gpu)
    try:
        for args in probes:
            print(f"Running {args.output.name}")
            try:
                run_one(args, app)
            except Exception as error:
                if not group or "CUDA error" in str(error) or "CUDA out of memory" in str(error):
                    raise
                continue
            if group:
                result = json.loads((args.output / "diagnostic.json").read_text())
                if result.get("physical_result", {}).get("passed"):
                    break
    finally:
        app.close(wait_for_replicator=False)
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
