"""Collect measured PhysX state and native frame times for later five-camera replay."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import numpy as np

from collect_clean import variants
import grasp_pilot
from grasp_pilot import Recording
import scene


ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "reports/physics_sources"
ATTEMPTS = ROOT / "reports/physics_source_attempts"
EXISTING = {"session_000", "session_022", "session_067", "session_069", "session_070"}
PREFERRED = {"session_001": (True, (0., 0.)), "session_008": (False, (.01, 0.)),
             "session_009": (False, (0., 0.))}


class PhysicsRecording(Recording):
    @contextmanager
    def session(self):
        self.previous_ee_pose = {}
        with (self.args.output_dir / "trajectory.jsonl").open("x") as self.stream, (
                self.args.output_dir / "video_frames.jsonl").open("x") as self.video_index:
            self.sample()
            self.record_frame(0)
            self.frame_count = 1
            self.next_capture = 1 / 30
            yield self

    def capture_after_step(self):
        self.sample()
        if self.step_count * self.physics_dt + 1e-9 >= self.next_capture:
            self.record_frame(self.frame_count)
            self.frame_count += 1
            self.next_capture += 1 / 30


def reset(env, objects, layout, seed):
    """Use the T32 fixed-inventory reset with the cap joint re-engaged."""
    from pxr import Gf

    manager = env.scene_manager
    entries = {a["label"]: a for items in layout["Rigid"].values() for a in items}
    live = {a["label"]: a for items in manager.config["env0"]["Rigid"].values() for a in items}
    records = {a["label"]: a for a in manager.layout_manager.get_layout_records(0, "Rigid")}
    if set(entries) != {"body", "cap"} or set(objects) != set(entries):
        raise RuntimeError("Invalid ICL016 fixed inventory")
    joint = manager.stage.GetPrimAtPath("/World/ICL016ThreadPilot")
    joint.GetAttribute("physics:jointEnabled").Set(False)
    env.update_seed([seed])
    env.robot_manager.reset()
    for robot in env.robot_manager.robot_key:
        positions = robot.data.default_joint_pos.clone()
        velocities = robot.data.default_joint_vel.clone().zero_()
        robot.write_joint_state_to_sim(positions, velocities)
        robot.set_joint_position_target(positions)
        robot.set_joint_velocity_target(velocities)
        robot.reset()
    for label, obj in objects.items():
        src = entries[label]
        for target in (obj.instance_config, live[label], records[label]):
            for key in ("default_pos", "default_ori", "xlim", "ylim", "zlim"):
                target[key] = deepcopy(src[key])
        obj.default_pos, obj.default_ori = list(src["default_pos"]), list(src["default_ori"])
        obj.set_local_pose(translation=obj.default_pos, orientation=obj.default_ori)
        obj._apply_default_velocities()
    joint.GetAttribute("physics:localPos0").Set(Gf.Vec3f(0., 0., scene.CAP_OFFSET))
    joint.GetAttribute("physics:jointEnabled").Set(True)
    saved = deepcopy(manager.config["env0"])
    saved["Rigid"] = deepcopy(layout["Rigid"])
    manager.layout_manager.set_saved_layout(0, saved)
    env.reward_manager.reset()
    env.success = [True] * env.num_envs
    env.end_flag = [False] * env.num_envs
    for name in ("episode_length_buf", "reset_buf", "reset_terminated", "reset_time_outs"):
        value = getattr(env.sim, name, None)
        if hasattr(value, "zero_"):
            value.zero_()
    for _ in range(75):
        env.sim_step(render=False)


def check_source(folder, motion, layout):
    dt, steps, frames = (motion[n] for n in ("physics_dt_s", "steps_completed", "video_frames"))
    if not (motion["success"] and motion["measured_cap_turn_degrees"] >= 240.
            and motion["cap_lift_m"] >= .034 and steps > 0 and dt > 0):
        raise ValueError("Physics execution failed")
    requested = {a["label"]: a for items in layout["Rigid"].values() for a in items}
    with (folder / "trajectory.jsonl").open() as stream:
        first = json.loads(next(stream))
        for label, state in first["objects"].items():
            if (np.linalg.norm(np.asarray(state["position_m"]) - requested[label]["default_pos"]) > .008
                    or abs(np.dot(state["quaternion_wxyz"], requested[label]["default_ori"])) < .995):
                raise ValueError(f"{label} initial measured pose differs from the source layout")
        if any(np.max(np.abs(arm["positions"][:6])) > .025 for arm in first["robots"]):
            raise ValueError("Initial arm joints differ from home")
        rows = 1
        for line in stream:
            state = json.loads(line)
            if state["step"] != rows or abs(state["time_s"] - rows * dt) > 1e-8:
                raise ValueError("Physics time or step discontinuity")
            rows += 1
    times = [json.loads(x) for x in (folder / "video_frames.jsonl").read_text().splitlines()]
    for i, frame in enumerate(times):
        t = frame["time_s"]
        if (frame["frame"] != i or not 0 <= frame["step"] <= steps
                or abs(t - dt * frame["step"]) > 1e-8 or not -1e-8 <= t - i/30 < dt + 1e-8):
            raise ValueError(f"Invalid original frame timing: {i}")
    if rows != steps + 1 or frames != len(times) or abs(times[-1]["time_s"] - steps*dt) >= 1/30 + dt:
        raise ValueError("Incomplete trajectory or original frame table")
    return {"passed": True, "physics_samples": rows, "mapped_frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Maximum attempts for this process")
    parser.add_argument("--only", nargs="+", help="Restrict this worker to these layout IDs")
    args = parser.parse_args()
    SOURCES.mkdir(exist_ok=True)
    ATTEMPTS.mkdir(exist_ok=True)
    lock_dir = ATTEMPTS / "locks"
    lock_dir.mkdir(exist_ok=True)
    layouts = json.loads((ROOT/"layouts/clean_queue.json").read_text())
    all_layouts = {item["human_reference"]["session_id"]: item for item in layouts}
    if len(layouts) != 75 or set(all_layouts) != {f"session_{i:03d}" for i in range(75)}:
        raise ValueError("Expected the 75 approved clean layouts from session_000 to session_074")
    queue = {name: item for name, item in all_layouts.items() if name not in EXISTING}
    if args.only:
        queue = {name: queue[name] for name in args.only}
    shifts = variants()
    manifest = json.loads((scene.ASSETS / "manifest.json").read_text())
    provenance = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                  for p in ("physics_sources.py", "grasp_pilot.py", "scene.py")}
    batches = ATTEMPTS / f"batch_gpu{args.gpu}_{time.time_ns()}"
    initial_name = "session_001" if args.lane % 2 == 0 else "session_008"
    initial = deepcopy(queue.get(initial_name, next(iter(queue.values()))))
    scene.shift_scene(initial, (0., 0.))

    def collect(env, cfg, visual, selection, objects):
        attempts = 0
        while not args.limit or attempts < args.limit:
            pending = [name for name in queue if not (SOURCES/name/"episode.json").is_file()]
            if not pending:
                return
            counts = {n: len(list(ATTEMPTS.glob(n + "_try*"))) for n in pending}
            order = sorted(pending, key=lambda n: (counts[n], n not in PREFERRED,
                           (int(n[-3:]) % 2) != (1 - args.lane % 2), n))
            lease = None
            for name in order:
                lease = (lock_dir / name).open("a")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    lease = None
                    continue
                if (SOURCES/name/"episode.json").is_file():
                    lease.close()
                    lease = None
                    continue
                break
            if lease is None:
                time.sleep(5)
                continue
            with lease:
                if not (SOURCES/name).exists():
                    attempt = len(list(ATTEMPTS.glob(name + "_try*"))) + 1
                    source = deepcopy(queue[name])
                    position = source["layout"]["Rigid"]["icl016_body"][0]["default_pos"]
                    preferred = position[0] >= 0.
                    right, shift = preferred, shifts[((attempt-1)//2) % len(shifts)]
                    if attempt % 2 == 0:
                        right = not right
                    if attempt <= 2 and name in PREFERRED:
                        right, shift = PREFERRED[name]
                    elif attempt == 2 and name not in PREFERRED:
                        right = preferred
                        shift = (-.015 * np.sign(position[0]), -.015)
                    scene.shift_scene(source, shift)
                    folder = ATTEMPTS/f"{name}_try{attempt:03d}_gpu{args.gpu}_{time.time_ns()}"
                    folder.mkdir()
                    print(f"START {name} attempt={attempt} right={right} shift={shift}", flush=True)
                    try:
                        reset(env, objects, source["layout"], source["seed"])
                        current_hash = hashlib.sha256((ROOT/"grasp_pilot.py").read_bytes()).hexdigest()
                        if current_hash != provenance["grasp_pilot.py"]:
                            importlib.reload(grasp_pilot)
                            provenance["grasp_pilot.py"] = current_hash
                        motion = grasp_pilot.run_grasp(env, cfg, scene.REPO, folder, objects, right,
                                                       True, dataset=True, recording_class=PhysicsRecording)
                        validation = check_source(folder, motion, source["layout"])
                        metadata = dict(source, **motion, visuals=visual, gpu_selection=selection,
                                        asset_manifest=manifest, physics_source={
                                            "type": "measured_physx_native", "fps": 30,
                                            "code_sha256": provenance, "validation": validation},
                                        clean_collection={"human_session_id": name, "profile": "clean",
                                            "accepted_attempt": attempt, "layout_shift_xy_m": list(shift),
                                            "holding_arm": "right" if right else "left"})
                        (folder/"episode.json").write_text(json.dumps(metadata, indent=2) + "\n")
                        folder.rename(SOURCES/name)
                        print(f"PASSED {name} {validation}", flush=True)
                    except Exception:
                        (folder/"failure.txt").write_text(traceback.format_exc())
                        # Only the current unpublished failed attempt's large raw trace is transient.
                        (folder/"trajectory.jsonl").unlink(missing_ok=True)
                        print(f"FAILED {name} {traceback.format_exc().splitlines()[-1][:350]}", flush=True)
                    attempts += 1
    scene.run(SimpleNamespace(gpu=args.gpu, output=batches, thread_pilot=True), initial, collect)


if __name__ == "__main__":
    main()
