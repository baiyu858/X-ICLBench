"""Exercise a short empty-hand cuRobo move and return during scene validation."""
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from shared_runtime.curobo_execution import execute_path
from shared_runtime.native_curobo import NativeCuroboBackend
from shared_runtime.native_x5 import NativeJointView, NativeX5Arm


def build_episode(env, cfg, repo, output):
    manager = env.robot_manager
    episode = SimpleNamespace(
        native_env=env,
        manager=manager,
        robots=[NativeJointView(key) for key in manager.robot_key],
        repo=repo,
        physics_dt=float(cfg.sim.dt),
        result={},
        args=SimpleNamespace(output_dir=output),
        configs=OmegaConf.to_container(cfg.robot.robots, resolve=True),
        stage=env.scene_manager.stage,
        native_objects={
            obj.instance_config["label"]: obj
            for obj in env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values()
        },
        pending_controls={},
    )
    episode.arms = [NativeX5Arm(episode, i) for i in range(len(episode.robots))]
    return episode


def probe(env, cfg, repo, output, recorder):
    from env.robot_manager.control_manager import MetaControl

    episode = build_episode(env, cfg, repo, output)
    arm = episode.arms[0]
    home = arm.robot.get_joint_positions()[arm.arm].copy()
    displaced = home.copy()
    displaced[0] += 0.20
    planner = NativeCuroboBackend(episode)
    reports = []
    steps = 0
    fps = 30
    for phase, goal in (("empty_move", displaced), ("return", home)):
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        path = planner.plan_joints(0, current, goal, phase)
        # Start with a short command window. The planner's waypoint count sets
        # a lower bound because physics consumes each optimized knot.
        commanded_seconds = 0.35
        phase_steps = 0
        previous = current
        peak_velocity = 0.0
        for _ in execute_path(arm, path, commanded_seconds, .044, settle_steps=24):
            env.step([MetaControl(episode.pending_controls)])
            env.sim_step(render=False)
            measured = arm.robot.get_joint_positions()[arm.arm]
            peak_velocity = max(peak_velocity, float(np.abs(measured - previous).max())
                                / episode.physics_dt)
            previous = measured
            steps += 1
            phase_steps += 1
            if steps * episode.physics_dt * fps + 1e-6 >= recorder.frame_count:
                recorder.capture(force=True)
        error = float(np.abs(previous - goal).max())
        reports.append({
            "phase": phase,
            "requested_trajectory_s": commanded_seconds,
            "simulated_s": phase_steps * episode.physics_dt,
            "peak_measured_joint_speed_rad_s": peak_velocity,
            "final_max_joint_error_rad": error,
        })
        if error > .05:
            raise RuntimeError(f"{phase} tracking error {error:.4f} rad")
    return reports
