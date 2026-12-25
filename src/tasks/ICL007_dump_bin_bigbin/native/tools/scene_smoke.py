"""Initialize one native ICL007 scene and inspect the liquid at rest."""
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scene_layout import OFFICIAL_ASSETS, ROOT, authored_scene
from pour_reach import possible as _preload_reach

REPO = Path("/data0/ouziyi/workspace/RoboDojo")


def link_children(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        target = destination / child.name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(child, target_is_directory=child.is_dir())


def overlay():
    local = ROOT / "assets"
    local_objects = local / "Object/RoboDojo"
    # Reuse the complete local overlay. Re-listing every remote object and
    # following hundreds of NAS symlinks on every launch stalls concurrent jobs.
    if (all((local / name).is_symlink() for name in ("Robots", "Room", "Background", "Material"))
            and all((local_objects / "Rigid" / name / "00000/object.usd").is_file()
                    for name in ("icl007_ivory_bowl", "icl007_green_bowl"))
            and (local_objects / "Fluid/icl007_liquid/00000/object.usd").is_file()):
        return local
    for category in ("Rigid", "Fluid"):
        link_children(OFFICIAL_ASSETS / "Object/RoboDojo" / category, local_objects / category)
    link_children(OFFICIAL_ASSETS / "Object/RoboDojo", local_objects)
    link_children(OFFICIAL_ASSETS, local)
    return local


def ensure_camera_recording_compatibility():
    """Keep native five-camera validation available across shared imports."""
    from shared_runtime.official_environment import DEFAULT_CAMERA_PROFILE

    profile_type = type(DEFAULT_CAMERA_PROFILE)
    if hasattr(profile_type, "validate_five_camera_recording"):
        return

    def validate_five_camera_recording(profile, env, camera_name, fps):
        if camera_name != profile.camera_name or fps != 30:
            raise ValueError(f"Collection requires {profile.camera_name} at 30 recording fps")
        manager = env.camera_manager
        index = list(manager.camera_names[0]).index(profile.camera_name)
        sensor = manager.cameras[0][index]
        from pxr import UsdGeom

        camera = UsdGeom.Camera(env.scene_manager.stage.GetPrimAtPath(sensor.prim_path))
        profile.validate_live_head(camera, sensor.get_resolution())

    profile_type.validate_five_camera_recording = validate_five_camera_recording


def run(args, scene, *, app=None, gpu_selection=None):
    from shared_runtime.gpu_identity import resolve_gpu_selection
    from shared_runtime.official_launch import launch_official_app
    from shared_runtime.official_scene import create_official_scene

    selection = gpu_selection or resolve_gpu_selection(args.gpu, graphics_order="kit_pci")
    if args.result_dir.exists():
        raise FileExistsError(args.result_dir)
    args.result_dir.mkdir()
    if hasattr(args, 'ik_retry_index'):
        (args.result_dir/'ik_applied.json').write_text(json.dumps({
            'version':args.ik_retry_version,'index':args.ik_retry_index,
            'preferred_pour':args.preferred_pour,'arm':args.ik_retry_target_arm,
            'pitch':args.rim_pitch,'roll':args.rim_roll,'angle_offset':args.rim_angle_offset}))
    os.environ["ROBODOJO_ASSET_ROOT"] = str(overlay())
    owns_app = app is None
    if owns_app:
        app = launch_official_app(REPO, args.gpu, gpu_selection=selection, isolate_cuda=True,
                                  isaaclab_root=REPO / "third_party/IsaacLab")
    env = recorder = None
    motion_source = getattr(args, 'motion_source', None)
    motion_draft = getattr(args, 'motion_draft', False)
    draft_trajectory_only = getattr(args, 'draft_trajectory_only', False)
    command_replay = args.clutter_replay_source or args.retimed_replay_source or motion_source
    try:
        with ExitStack() as stack:
            scene_options = {}
            if command_replay is not None:
                from omegaconf import OmegaConf
                from shared_runtime.official_environment import load_official_config

                replay_config = load_official_config(
                    REPO, "pour_liquid_into_cup", selection["cuda_gpu"], scene["seed"], capture_depth=True,
                )
                from task.RoboDojo import task_registry

                _, task_class = task_registry.load_task_class("pour_liquid_into_cup")
                for robot in replay_config.robot.robots:
                    # This path submits the source episode's joint commands directly.
                    OmegaConf.update(robot, "need_planner", False, force_add=True)
                scene_options.update(native_config=replay_config, task_factory=task_class)
            if args.water_mass:
                from env.scene_manager.objects.fluid import particleUtils

                add_particles = particleUtils.add_physx_particleset_pointinstancer
                fluid = scene["native_layout"]["Fluid"]["icl007_liquid"][0]
                spacing = 2 * fluid["physics"]["particle_system"]["fluid_rest_offset"]
                mass = 1000 * spacing**3

                def with_water_mass(*positional, **kwargs):
                    if "icl007_liquid" in str(kwargs.get("path", "")):
                        kwargs["particle_mass"] = mass
                    return add_particles(*positional, **kwargs)

                stack.enter_context(patch.object(
                    particleUtils, "add_physx_particleset_pointinstancer", with_water_mass
                ))
            env, config, visuals = create_official_scene(
                REPO, "pour_liquid_into_cup", selection["cuda_gpu"], scene["seed"], app,
                scene["native_layout"], capture_depth=not (args.rgb_only_replay or draft_trajectory_only),
                **scene_options,
            )
        import numpy as np
        objects = env.scene_manager.get_objects(env_ids=[0], object_type="fluid")
        liquid, = objects.values()
        initial = len(liquid.get_particle_positions()[0])
        from pxr import UsdPhysics
        set_mass = UsdPhysics.MassAPI(liquid.point_instancer.GetPrim()).GetMassAttr().Get()
        if args.water_mass and not np.isclose(set_mass, initial * mass):
            raise RuntimeError(f"Expected liquid set mass {initial * mass}, got {set_mass}")
        render_during_settle = not (
            (args.rim_probe and args.pour and not args.grasp_tab)
            or args.replay_trajectory is not None or command_replay is not None
        )
        for _ in range(75):
            env.sim_step(render=render_during_settle)
        if args.hard and not motion_draft:
            from hard_profile import apply_profile

            clutter_source = command_replay
            apply_profile(env, args.result_dir, scene, clutter_retry=args.clutter_retry,
                          replay_plan_path=args.hard_scene_replay_plan,
                          placement_variant=getattr(args, 'clutter_placement_variant', 0),
                          replay_trajectory=(clutter_source / 'trajectory.jsonl' if clutter_source else None))
        positions, _, _ = liquid.get_particle_positions()
        if initial == 0 or len(positions) != initial or not np.isfinite(positions).all():
            raise RuntimeError("Invalid PhysX particle state")
        scene.update(particle_count=initial, liquid_set_mass_kg=set_mass,
                     water_mass=args.water_mass, scene_interface=visuals["scene_interface"],
                     gpu_selection=selection, status="native_reset_and_particle_step_completed")
        (args.result_dir / "scene_smoke.json").write_text(json.dumps(scene, indent=2) + "\n")
        if command_replay is not None:
            from clutter_replay import record

            ensure_camera_recording_compatibility()
            record(env, config, REPO, args, scene)
        elif args.motion_probe or args.rim_probe:
            if not draft_trajectory_only:
                ensure_camera_recording_compatibility()
            from shared_runtime.tiled_video_capture import RGBVideoRecorder

            if not args.dataset:
                recorder = RGBVideoRecorder(
                    env, args.result_dir / "video.mp4", camera_name="cam_head", fps=30,
                    every_steps=1, all_cameras=True, include_third_person=True,
                )
                recorder.warmup()
            if args.rim_probe:
                from rim_probe import probe
                motion = probe(env, config, REPO, args.result_dir, recorder,
                               vertical=args.vertical_rim, rim_depth_mm=args.rim_depth_mm,
                               holding_gains=args.holding_gains, hold_m=args.hold_mm / 1000,
                               grasp_tab=args.grasp_tab, pour=args.pour,
                               tab_pitch=args.tab_pitch, pour_yaw=args.pour_yaw,
                               pour_direction=args.pour_direction, stiffness=args.grip_stiffness,
                               dataset=args.dataset, axial_entry=args.axial_entry,
                               joint_recovery=args.joint_recovery, check_clearance=args.bowl_clearance,
                               check_tilt_clearance=args.tilt_clearance,
                               near_side=args.near_side_pour, target_arm=args.target_arm,
                               screen_ik=args.screen_pour_ik, wide_approach=args.wide_approach,
                               smooth_transport=args.smooth_transport,
                               clear_after_pour=args.clear_after_pour, route_skip=args.route_skip,
                               rim_aim=args.rim_aim, transport_settle=args.transport_settle,
                               pour_lateral_mm=args.pour_lateral_mm,
                               finish_draining=args.finish_draining,
                               retreat_before_upright=args.retreat_before_upright,
                               reverse_pour_exit=args.reverse_pour_exit,
                               reuse_tilt_plan=args.reuse_tilt_plan,
                               track_grasp=args.track_grasp,
                               recover_placement=args.recover_placement,
                               lift_height_mm=args.lift_height_mm,
                               bowl_contact_numerics=args.bowl_contact_numerics,
                               final_tilt=args.final_tilt, aim_inset_mm=args.aim_inset_mm,
                               hard_scene=scene.get("hard_scene"), rim_pitch=args.rim_pitch,
                               rim_radial_mm=args.rim_radial_mm, rim_angle_offset=args.rim_angle_offset,
                               rim_height_mm=args.rim_height_mm,
                               rim_roll=args.rim_roll, preferred_pour=args.preferred_pour,
                               retrace_transport=args.retrace_transport,
                               execution_profile=args.execution_profile,
                               preferred_arm=getattr(args, 'ik_retry_target_arm', args.preferred_arm),
                               fast_tilt_dynamics=args.fast_tilt_dynamics,
                               fast_tilt_exit=args.fast_tilt_exit,
                               stabilize_lift=args.stabilize_lift,
                               level_lift=args.level_lift,
                               lift_level_fraction=args.lift_level_fraction,
                               smooth_close=args.smooth_close,
                               stabilize_source_return=args.stabilize_source_return,
                               stabilize_source_transport=args.stabilize_source_transport,
                               upright_transport=args.upright_transport,
                               joint_retimed_tilt=args.joint_retimed_tilt,
                               draft_trajectory_only=draft_trajectory_only,
                               draft_commands_only=draft_trajectory_only and not args.hard,
                               extend_motion_draft=args.extend_motion_draft,
                               direct_home_after_release=args.direct_home_after_release)
            else:
                from motion_probe import probe
                motion = probe(env, config, REPO, args.result_dir, recorder)
            if args.dataset:
                if args.hard and not args.grasp_tab and not motion_draft:
                    from hard_profile import make_table_texture_portable

                    make_table_texture_portable(args.result_dir, scene["hard_scene"])
                    (args.result_dir / "scene_smoke.json").write_text(
                        json.dumps(scene, indent=2) + "\n")
                pour = json.loads((args.result_dir / "pour_probe.json").read_text())
                scene["variant"].update(target_opening_diameter_m=pour["target_opening_diameter_m"],
                                        completion_ratio=pour["completion_ratio"])
                scene["status"] = "motion_draft_validated" if motion_draft else "validated"
                result = {**scene, **motion, "motion_settings": {
                    key: value for key, value in vars(args).items() if key not in
                    {"gpu", "result_dir", "print_layout", "session"}
                }}
                if args.hard and motion_draft:
                    # Preserve the Hard draft key used by already running collectors.
                    result["motion_settings"]["hard_motion_draft"] = True
                result_file = "motion_draft.json" if motion_draft else "episode.json"
            else:
                result = {"motion": motion, "rgb_frames": recorder.frame_count,
                          "camera_videos": recorder.camera_videos}
                result_file = "motion_probe.json"
            (args.result_dir / result_file).write_text(json.dumps(result, indent=2) + "\n")
        elif args.replay_trajectory is not None:
            import numpy as np
            ensure_camera_recording_compatibility()
            with args.replay_trajectory.open() as trajectory:
                rows = [json.loads(line) for line in trajectory]
            from env.robot_manager.control_manager import MetaControl
            from motion_probe import build_episode

            recorded_episode = build_episode(env, config, REPO, args.result_dir)

            if args.rgb_only_replay:
                from shared_runtime.tiled_video_capture import RGBVideoRecorder

                recorder = RGBVideoRecorder(
                    env, args.result_dir / "video.mp4", camera_name="cam_head", fps=30,
                    every_steps=1, all_cameras=True, include_third_person=True,
                )
                recorder.warmup(render_frames=10)
                dt = float(config.sim.dt)
                for row in rows[1:]:
                    for robot in row["robots"]:
                        index = 0 if robot["arm"] == "left" else 1
                        command = np.asarray(robot["joint_position_command"], dtype=float)
                        arm = recorded_episode.arms[index]
                        arm.command(command[arm.arm], float(command[arm.grip].mean()))
                    env.step([MetaControl(recorded_episode.pending_controls)])
                    env.sim_step(render=False)
                    if row["step"] * dt * 30 + 1e-6 >= recorder.frame_count:
                        recorder.capture(force=True)
                recorder.close()
                replay_cameras = recorder.camera_videos
                replay_frames = recorder.frame_count
                replay_validation = None
                replay_export = None
            else:
                from episode_recording import EpisodeRecording
                from scipy.spatial.transform import Rotation
                from shared_runtime.native_x5 import numpy_value

                manager = env.scene_manager.layout_manager

                def object_pose(label):
                    position, quaternion = manager.get_instance_pose(0, label=label, relative=False)
                    return (numpy_value(position).reshape(3),
                            Rotation.from_quat(np.roll(numpy_value(quaternion).reshape(4), -1)).as_matrix())

                recording = EpisodeRecording(recorded_episode, object_pose)
                with recording.session():
                    for row in rows[1:]:
                        for robot in row["robots"]:
                            index = 0 if robot["arm"] == "left" else 1
                            command = np.asarray(robot["joint_position_command"], dtype=float)
                            arm = recorded_episode.arms[index]
                            arm.command(command[arm.arm], float(command[arm.grip].mean()))
                        env.step([MetaControl(recorded_episode.pending_controls)])
                        env.sim_step(render=False)
                        recording.step_count = row["step"]
                        recording.capture_after_step()
                replay_cameras = recorded_episode.result.get("camera_videos", {})
                replay_frames = recording.frame_count
                replay_validation = recorded_episode.result.get("dataset_validation")
                replay_export = recorded_episode.result.get("trajectory_export")
            if args.hard:
                from hard_profile import make_table_texture_portable

                make_table_texture_portable(args.result_dir, scene["hard_scene"])
                (args.result_dir / "scene_smoke.json").write_text(
                    json.dumps(scene, indent=2) + "\n")
            (args.result_dir / "replay.json").write_text(json.dumps({
                "source_trajectory": str(args.replay_trajectory),
                "trajectory_steps": rows[-1]["step"] + 1,
                "rgb_frames": replay_frames,
                "camera_videos": replay_cameras,
                "dataset_validation": replay_validation,
                "trajectory_export": replay_export,
                "hard_scene": scene.get("hard_scene"),
            }, indent=2) + "\n")
    except Exception as exc:
        import traceback

        (args.result_dir / 'failure.txt').write_text(traceback.format_exc())
        print(f'ICL007 probe failed: {exc}', flush=True)
        raise
    finally:
        try:
            if recorder is not None:
                recorder.close()
        finally:
            try:
                if (owns_app and os.environ.get('ICL007_BATCH_TAG') in ('fast30', 'fast30_compact')
                        and ((args.result_dir / 'episode.json').is_file()
                             or (args.result_dir / 'motion_draft.json').is_file()
                             or (args.result_dir / 'failure.txt').is_file())):
                    # The recorder and exports are closed. The monitor can
                    # reap this process if Kit stalls while releasing resources.
                    (args.result_dir / 'capture_closed').touch()
                if env is not None:
                    if args.hard and not motion_draft:
                        from shared_runtime.hard_scene import close_hard_environment
                        close_hard_environment(env)
                    else:
                        env.close()
            finally:
                if owns_app:
                    app.close(wait_for_replicator=False)


def main(argv=None, *, app=None, selection=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="session_009")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--result-dir", type=Path)
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--motion-probe", action="store_true")
    probes.add_argument("--rim-probe", action="store_true")
    parser.add_argument("--rim-bowl", action="store_true")
    parser.add_argument("--cup-source", action="store_true")
    parser.add_argument("--grasp-tab", action="store_true")
    parser.add_argument("--target-shift-x", type=float, default=0.0)
    parser.add_argument("--target-shift-y", type=float, default=0.0)
    parser.add_argument("--source-shift-x", type=float, default=0.0)
    parser.add_argument("--source-shift-y", type=float, default=0.0)
    parser.add_argument("--source-yaw", type=float, choices=(-110., -75., -45., -25., 0., 25., 45., 60., 65., 75., 85., 90., 95., 110.), default=0.)
    parser.add_argument("--tab-pitch", type=float, default=90.)
    parser.add_argument("--axial-entry", action="store_true")
    parser.add_argument("--joint-recovery", action="store_true")
    parser.add_argument("--bowl-clearance", action="store_true")
    parser.add_argument("--tilt-clearance", action="store_true")
    parser.add_argument("--bowl-contact-numerics", action="store_true")
    parser.add_argument("--near-side-pour", action="store_true")
    parser.add_argument("--target-arm", action="store_true")
    parser.add_argument("--screen-pour-ik", action="store_true")
    parser.add_argument("--wide-approach", action="store_true")
    parser.add_argument("--smooth-transport", action="store_true")
    parser.add_argument("--clear-after-pour", action="store_true")
    parser.add_argument("--route-skip", type=int, choices=(0, 1, 3), default=0)
    parser.add_argument("--rim-aim", action="store_true")
    parser.add_argument("--aim-inset-mm", type=int)
    parser.add_argument("--pour-lateral-mm", type=int, choices=range(-15, 16), default=0)
    parser.add_argument("--finish-draining", action="store_true")
    parser.add_argument("--transport-settle", action="store_true")
    parser.add_argument("--retreat-before-upright", action="store_true")
    parser.add_argument("--reverse-pour-exit", action="store_true")
    parser.add_argument("--reuse-tilt-plan", action="store_true")
    parser.add_argument("--track-grasp", action="store_true")
    parser.add_argument("--recover-placement", action="store_true")
    parser.add_argument("--final-tilt", type=int, choices=(75, 85, 95), default=95)
    parser.add_argument("--pour-yaw", type=float, default=0.)
    parser.add_argument("--pour-direction", type=float)
    parser.add_argument("--preferred-pour", type=float, nargs=5,
                        metavar=("YAW", "DIRECTION", "HEIGHT_MM", "INSET_MM", "APPROACH_MM"))
    parser.add_argument("--preferred-arm", type=int, choices=(0, 1))
    parser.add_argument("--fast-tilt-dynamics", action="store_true")
    parser.add_argument("--fast-tilt-exit", action="store_true")
    parser.add_argument("--joint-retimed-tilt", action="store_true")
    parser.add_argument("--stabilize-lift", action="store_true")
    parser.add_argument("--level-lift", action="store_true")
    parser.add_argument("--lift-level-fraction", type=float, choices=(.3, .45, .6, .75))
    parser.add_argument("--smooth-close", action="store_true")
    parser.add_argument("--lift-height-mm", type=int, choices=(60, 64, 68, 76), default=60)
    parser.add_argument("--stabilize-source-return", action="store_true")
    parser.add_argument("--stabilize-source-transport", action="store_true")
    parser.add_argument("--upright-transport", action="store_true")
    parser.add_argument("--retrace-transport", action="store_true")
    parser.add_argument("--direct-home-after-release", action="store_true")
    parser.add_argument("--pour", action="store_true")
    parser.add_argument("--dataset", action="store_true")
    parser.add_argument("--execution-profile", choices=("fast30",))
    parser.add_argument("--vertical-rim", action="store_true")
    parser.add_argument("--holding-gains", action="store_true")
    parser.add_argument("--grip-stiffness", type=float, default=23000.)
    parser.add_argument("--water-mass", action="store_true")
    parser.add_argument("--hold-mm", type=int, choices=range(-10, 1), default=0)
    parser.add_argument("--rim-depth-mm", type=int, choices=range(0, 31), default=0)
    parser.add_argument("--print-layout", action="store_true")
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--clutter-replay-source", type=Path)
    parser.add_argument("--retimed-replay-source", type=Path)
    motion_capture = parser.add_mutually_exclusive_group()
    motion_capture.add_argument("--motion-draft", "--hard-motion-draft", action="store_true")
    motion_capture.add_argument("--motion-source", "--hard-motion-source", type=Path)
    parser.add_argument("--draft-trajectory-only", action="store_true")
    parser.add_argument("--extend-motion-draft", action="store_true")
    parser.add_argument("--preserve-replay-grasp", action="store_true")
    parser.add_argument("--retime-pour", action="store_true")
    parser.add_argument("--retime-empty-replay", action="store_true")
    parser.add_argument("--replay-extra-drain-s", type=float, default=0.)
    parser.add_argument("--clutter-placement-variant", type=int, choices=range(12), default=0)
    parser.add_argument("--replay-trajectory", type=Path)
    parser.add_argument("--hard-scene-replay-plan", type=Path)
    parser.add_argument("--repair-hard-visuals", nargs='+')
    parser.add_argument("--rgb-only-replay", action="store_true")
    parser.add_argument("--clutter-retry", type=int, default=0)
    parser.add_argument("--hard-layout-scale", type=float, nargs=2, default=(.72, .88))
    parser.add_argument("--rim-pitch", type=float, default=None)
    parser.add_argument("--rim-radial-mm", type=float, default=0.)
    parser.add_argument("--rim-height-mm", type=int, choices=range(-8, 9), default=0)
    parser.add_argument("--rim-angle-offset", type=float, default=0.)
    parser.add_argument("--rim-roll", type=float, default=0.)
    args = parser.parse_args(argv)
    from rim_retry import apply as apply_rim_retry
    apply_rim_retry(args)
    if not 1000 <= args.grip_stiffness <= 23000:
        parser.error("--grip-stiffness must be between 1000 and 23000")
    if args.pour and not (args.rim_probe and args.water_mass):
        parser.error("--pour requires --rim-probe and --water-mass")
    if args.dataset and not args.pour:
        parser.error("--dataset requires --pour")
    if args.replay_trajectory is not None and (not args.hard or args.rim_probe or args.motion_probe):
        parser.error("--replay-trajectory requires Hard scene initialization without a motion probe")
    if args.replay_trajectory is not None:
        args.replay_trajectory = args.replay_trajectory.resolve()
        if not args.replay_trajectory.is_relative_to(ROOT) or not args.replay_trajectory.is_file():
            parser.error("--replay-trajectory must name a trajectory inside the ICL007 task")
    if args.hard_scene_replay_plan is not None:
        args.hard_scene_replay_plan = args.hard_scene_replay_plan.resolve()
        if not args.hard or not args.hard_scene_replay_plan.is_relative_to(ROOT):
            parser.error("--hard-scene-replay-plan requires a local Hard plan")
        if not args.hard_scene_replay_plan.is_file():
            parser.error("--hard-scene-replay-plan does not exist")
    if ((args.replay_trajectory is None) != (args.hard_scene_replay_plan is None)):
        parser.error("Trajectory replay requires its source Hard scene plan")
    if args.rim_depth_mm and not (args.rim_probe and (args.vertical_rim or args.rim_pitch is not None)):
        parser.error("--rim-depth-mm requires --rim-probe and a rim approach")
    if args.rim_height_mm and not (args.rim_probe and args.rim_pitch is not None and not args.grasp_tab):
        parser.error("--rim-height-mm requires a tilted handleless rim approach")
    if args.lift_level_fraction is not None and not args.level_lift:
        parser.error("--lift-level-fraction requires --level-lift")
    if args.aim_inset_mm is not None and not 25 <= abs(args.aim_inset_mm) <= 55:
        parser.error("--aim-inset-mm magnitude must be between 25 and 55")
    if args.motion_draft and not (
            args.dataset and args.execution_profile == 'fast30' and not args.grasp_tab
            and not args.cup_source and not args.rim_bowl):
        parser.error("--motion-draft requires fast30 handleless motion capture")
    if args.draft_trajectory_only and not args.motion_draft:
        parser.error("--draft-trajectory-only requires a motion draft")
    if args.extend_motion_draft and not args.draft_trajectory_only:
        parser.error("--extend-motion-draft requires a trajectory-only screening run")
    if not 0. <= args.replay_extra_drain_s <= 3. or (args.replay_extra_drain_s and not args.motion_source):
        parser.error("--replay-extra-drain-s requires a motion draft replay and a value from 0 to 3 seconds")
    if args.retime_empty_replay and not args.motion_source:
        parser.error("--retime-empty-replay requires a motion draft replay")
    if args.motion_source is not None:
        source = args.motion_source.resolve()
        profile = 'hard' if args.hard else 'clean'
        tag = 'fast30_compact' if args.hard else 'fast30'
        attempts = ROOT / f'{profile}_handleless_collection_{tag}' / 'attempts'
        if (source.parent != attempts or not args.water_mass
                or args.clutter_replay_source or args.retimed_replay_source or args.replay_trajectory
                or args.rim_probe or args.motion_probe):
            parser.error("--motion-source requires a local motion draft from the same split")
        from retimed_replay import validate_motion_draft

        try:
            witness = json.loads((source / 'motion_draft.json').read_text())
            validate_motion_draft(witness, args.session, profile)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc))
        settings = witness['motion_settings']
        for key in ('target_shift_x', 'target_shift_y', 'source_shift_x', 'source_shift_y',
                    'source_yaw', 'hard_layout_scale', 'clutter_retry'):
            setattr(args, key, settings[key])
        args.motion_source = source
    if args.repair_hard_visuals is not None:
        if args.gpu is None:
            parser.error("--repair-hard-visuals requires --gpu")
        from repair_hard_visuals import repair_many

        repair_many(args.gpu, args.repair_hard_visuals, rgb_only=args.rgb_only_replay)
        return
    if args.clutter_replay_source is not None:
        source = args.clutter_replay_source.resolve()
        prior = {ROOT / f'hard_handleless_collection_{tag}' / 'episodes'
                 for tag in ('fast30', 'fast30_surround', 'fast30_clutter')}
        attempts = ROOT / 'hard_handleless_collection_fast30_compact' / 'attempts'
        if not args.hard or source.parent not in prior | {attempts}:
            parser.error("Clutter repair requires a local Hard capture")
        witness = json.loads((source / 'episode.json').read_text())
        settings = witness['motion_settings']
        if (witness['session_id'] != args.session or witness['profile'] != 'hard'
                or witness['status'] != 'validated' or witness['variant']['completion_ratio'] < .90
                or not witness['dataset_validation']['passed']
                or witness['hard_runtime_validation']['status'] != 'passed'
                or any(settings.get(key) for key in ('grasp_tab', 'cup_source', 'rim_bowl'))):
            parser.error("Clutter repair requires a matching capture with validated motion")
        for key in ('target_shift_x', 'target_shift_y', 'source_shift_x', 'source_shift_y',
                    'source_yaw', 'hard_layout_scale', 'clutter_retry'):
            setattr(args, key, settings[key])
        args.clutter_replay_source = source
        args.hard_scene_replay_plan = source / 'hard_scene.json'
    if args.retime_pour and args.retimed_replay_source is None:
        parser.error("--retime-pour requires a retimed replay source")
    if args.retimed_replay_source is not None:
        source = args.retimed_replay_source.resolve()
        split = 'hard' if args.hard else 'clean'
        prior = {ROOT / f'{split}_handleless_collection{tag}' / 'episodes'
                 for tag in ('', '_nas_original_v1')}
        if (source.parent not in prior or source.name != args.session or not args.water_mass
                or args.clutter_replay_source is not None or args.replay_trajectory is not None
                or args.rim_probe or args.motion_probe):
            parser.error("Retimed replay requires an accepted matching handleless episode")
        prior_episode = json.loads((source / 'episode.json').read_text())
        settings = prior_episode['motion_settings']
        if (prior_episode['status'] != 'validated' or prior_episode['profile'] != split
                or prior_episode['variant']['completion_ratio'] < .90
                or not prior_episode['dataset_validation']['passed']
                or any(settings.get(k) for k in ('grasp_tab', 'cup_source', 'rim_bowl'))):
            parser.error("Retimed replay source must have passed the handleless capture contract")
        for key in ('target_shift_x', 'target_shift_y', 'source_shift_x', 'source_shift_y',
                    'source_yaw', 'hard_layout_scale', 'clutter_retry'):
            setattr(args, key, settings[key])
        if args.hard:
            args.hard_scene_replay_plan = source / 'hard_scene.json'
        args.retimed_replay_source = source
    scene = authored_scene(args.session, rim_bowl=args.rim_bowl, cup_source=args.cup_source,
                           grasp_tab=args.grasp_tab, target_shift_x=args.target_shift_x,
                           target_shift_y=args.target_shift_y, source_shift_x=args.source_shift_x,
                           source_shift_y=args.source_shift_y, source_yaw=args.source_yaw, hard=args.hard,
                           hard_layout_scale=args.hard_layout_scale)
    if args.print_layout:
        print(json.dumps(scene, indent=2))
        return
    if args.gpu is None or args.result_dir is None:
        parser.error("Native smoke requires --gpu and --result-dir")
    args.result_dir = args.result_dir.resolve()
    if not args.result_dir.is_relative_to(ROOT):
        parser.error("--result-dir must be inside the ICL007 task")
    run(args, scene, app=app, gpu_selection=selection)


def keep_kit():
    import gc, sys, time, traceback
    from shared_runtime.official_launch import launch_official_app
    from shared_runtime.gpu_identity import resolve_gpu_selection
    argv = sys.argv[1:]
    gpu = int(argv[argv.index("--gpu")+1])
    selection = resolve_gpu_selection(gpu, graphics_order="kit_pci")
    os.environ["ROBODOJO_ASSET_ROOT"] = str(overlay())
    app = launch_official_app(REPO, gpu, gpu_selection=selection, isolate_cuda=True,
                              isaaclab_root=REPO / "third_party/IsaacLab")
    try:
        for index in range(4):
            directory = Path(argv[argv.index("--result-dir")+1]).resolve()
            directory.relative_to(ROOT)
            if int(argv[argv.index("--gpu")+1]) != gpu:
                raise ValueError("Unexpected GPU switch")
            if os.environ.get("ICL007_KEEP_ONLY_DRAFTS") and "--draft-trajectory-only" not in argv:
                raise ValueError("The reused Kit process is reserved for motion drafts")
            failed = False
            try:
                main(argv, app=app, selection=selection)
            except Exception as exc:
                failed = True
                traceback.print_exc()
                if not (directory / "failure.txt").is_file() or any(
                        term in str(exc).lower() for term in
                        ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
            gc.collect()
            if index == 3 or (ROOT/"reports/restart_1216/single").exists():
                break
            ready = directory.with_suffix(".ready")
            ready.write_text("failed" if failed else "ok")
            request = directory.with_suffix(".next")
            deadline = time.monotonic()+240
            while not request.exists() and time.monotonic()<deadline:
                time.sleep(1.)
            if not request.exists(): break
            argv = json.loads(request.read_text())
            if not argv: break
            log = Path(argv[argv.index("--result-dir")+1]).resolve().with_suffix(".log")
            log.relative_to(ROOT)
            sys.stdout.flush()
            sys.stderr.flush()
            with log.open("a") as stream:
                os.dup2(stream.fileno(), 1)
                os.dup2(stream.fileno(), 2)
            print(f"[ICL007] Reusing Kit on GPU {gpu} for fresh scene {index+2}", flush=True)
    finally:
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    if os.environ.get("ICL007_KEEP_KIT"):
        keep_kit()
    else:
        main()
