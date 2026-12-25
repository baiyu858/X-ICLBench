"""Task expert using official cuRobo paths and measured PhysX feedback."""
import copy
import itertools
import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.episode_recorder import EpisodeRecorder, TCP, arr
from shared_runtime.curobo_planning import quaternion, resample_path
from shared_runtime.native_curobo import NativeCuroboBackend
from shared_runtime.native_x5 import NativeJointView, NativeX5Arm
from spec import CLOSED_DEG, HINGE, LID, RIM_Z, ROOT, SHELL, SLOT_X_BOUNDS, SLOT_Y_LIMIT, TARGETS, save

UP = np.array([0., 0., 1.])
CORNERS = np.array(list(itertools.product((-.5, .5), repeat=3)))
OPEN_GRIP = .044


def pose(obj):
    pos, quat = obj.get_world_pose()
    return arr(pos).reshape(3), Rotation.from_quat(np.roll(arr(quat).reshape(4), -1)).as_matrix()


def run_expert(env, cfg, props, toolbox, out, dt, replay_source=None, dry=False, lid_probe=False):
    from env.robot_manager.control_manager import MetaControl
    from omegaconf import OmegaConf
    from isaacsim.core.prims import RigidPrim

    if dry and replay_source:
        raise ValueError("Replay requires recording")
    if replay_source:
        replay_source = replay_source.resolve()
        replay_source.relative_to(ROOT)
    result = {"success": False, "events": [], "steps": 0}
    manager = env.robot_manager
    manager.set_origin_endpose()
    manager.set_robot_init_state()
    env.reward_manager.init_state()
    episode = SimpleNamespace(
        native_env=env, manager=manager, stage=env.scene_manager.stage,
        repo=ROOT / "runtime/RoboDojo", physics_dt=dt, result=result,
        args=SimpleNamespace(output_dir=out), configs=OmegaConf.to_container(cfg.robot.robots, resolve=True),
        pending_controls={}, arms=[], step_count=0,
    )
    episode.robots = [NativeJointView(key) for key in manager.robot_key]
    episode.arms = [NativeX5Arm(episode, i) for i in range(2)]
    homes = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in episode.arms]
    body = RigidPrim(prim_paths_expr=[toolbox.prim_path + "/Base"], name="icl034_toolbox_base",
                     reset_xform_properties=False)
    body.initialize()
    position, orientation = body.get_world_poses()
    box_pos = arr(position)[0].copy()
    box_rot = Rotation.from_quat(np.roll(arr(orientation)[0], -1)).as_matrix()
    rigid_view = RigidPrim(prim_paths_expr=[obj.prim_path for obj in props.values()],
                           name="icl034_props", reset_xform_properties=False)
    rigid_view.initialize()
    labels_by_path = {obj.prim_path: label for label, obj in props.items()}
    body_ids = {labels_by_path[path]: i for i, path in enumerate(rigid_view.prim_paths)}
    if body_ids.keys() != props.keys():
        raise RuntimeError("Physics rigid body view missed a required prop")
    active = None
    held = None

    def snapshots():
        positions, quats = rigid_view.get_world_poses()
        rotations = Rotation.from_quat(np.roll(arr(quats), -1, axis=1)).as_matrix()
        return {label: (arr(positions)[i], rotations[i]) for label, i in body_ids.items()}

    def hinge_deg():
        return float(np.degrees(arr(toolbox.get_joint_positions())[0]))

    def local_to_world(point):
        return box_pos + box_rot @ np.asarray(point)

    def lid_rot(angle):
        return Rotation.from_euler("x", angle, degrees=True).as_matrix()

    def obstacles():
        for name, (center, size) in SHELL.items():
            yield "case/" + name, local_to_world(center), box_rot, np.asarray(size)
        rot = lid_rot(hinge_deg())
        for name, (center, size) in LID.items():
            yield "lid/" + name, local_to_world(np.asarray(HINGE) + rot @ center), box_rot @ rot, np.asarray(size)
        for label, (center, rotation) in snapshots().items():
            yield label, center, rotation, np.asarray(TARGETS[label]["size"])

    def excluded(name, carried, phase):
        return (name == carried or (name == active and phase in ("grasp", "lift", "released_retreat"))
                or (name.startswith("lid/") and phase in ("push_lid", "lid_clearance")))

    class Backend(NativeCuroboBackend):
        def scene(self, index, carried, phase=None):
            from pxr import Usd, UsdGeom
            from shared_runtime.native_x5 import robot_root

            model = copy.deepcopy(self.table)
            base = episode.arms[index].kine.base
            entries = list(obstacles())
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
            other_root = robot_root(manager.robot_key[1 - index], episode.stage)
            for link in ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8", "camera"):
                prim = episode.stage.GetPrimAtPath(other_root + "/" + link)
                if not prim.IsValid():
                    continue
                bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not bound.IsEmpty():
                    low, high = np.asarray(bound.GetMin()), np.asarray(bound.GetMax())
                    entries.append(("other_arm/" + link, (low + high) / 2, np.eye(3), high - low))
            for name, center, rotation, size in entries:
                relative = base[:3, :3].T @ (center - base[:3, 3])
                if excluded(name, carried, phase):
                    relative = np.full(3, 100.)
                model.setdefault("cuboid", {})[name.replace("/", "_")] = {
                    "dims": np.maximum(size, .0005).tolist(),
                    "pose": relative.tolist() + quaternion(base[:3, :3].T @ rotation),
                }
            return model

        def plan_pose(self, index, current, position, orientation, phase, carried=None):
            path = super().plan_pose(index, current, position, orientation, phase, carried)
            if held is None or carried is None:
                return path
            _, label, relative, local_rotation = held
            if carried != label:
                raise RuntimeError("Planner payload does not match the measured grasp")
            corners = CORNERS * TARGETS[label]["size"]
            hard_geometry = [entry for entry in obstacles() if entry[0] != label]
            for joints_at_sample in resample_path(path, 65):
                tool = episode.arms[index].kine.fk(joints_at_sample)
                center = tool[:3, 3] + tool[:3, :3] @ relative
                rotation = tool[:3, :3] @ local_rotation
                points = corners @ rotation.T + center
                for name, obs_center, obs_rot, obs_size in hard_geometry:
                    local_points = (points - obs_center) @ obs_rot
                    lower = np.maximum(local_points.min(axis=0), -obs_size / 2)
                    upper = np.minimum(local_points.max(axis=0), obs_size / 2)
                    if np.all(upper - lower > .001):
                        raise RuntimeError(f"{phase}: carried {label} sweeps through {name}")
            return path

    def event(phase, **info):
        row = {"phase": phase, "step": episode.step_count, **info}
        result["events"].append(row)
        print("[ICL034]", json.dumps(row), flush=True)
        save(out / "motion_progress.json", result)

    if not replay_source:
        event("warming_curobo")
        backend = Backend(episode)

    def joints(arm):
        return arm.robot.get_joint_positions()[arm.arm].copy()

    def check_items():
        stable = {}
        velocities = arr(rigid_view.get_velocities())
        for label, (center, rotation) in snapshots().items():
            points = (CORNERS * TARGETS[label]["size"]) @ rotation.T + center
            local = (points - box_pos) @ box_rot
            low, high = local.min(axis=0), local.max(axis=0)
            x_min, x_max = SLOT_X_BOUNDS[label]
            epsilon = .0005  # Numerical allowance at a measured collider face.
            bounds_ok = bool(x_min - epsilon <= low[0] and high[0] <= x_max + epsilon
                             and -SLOT_Y_LIMIT - epsilon <= low[1] and high[1] <= SLOT_Y_LIMIT + epsilon
                             and .006 <= low[2] <= .017 and high[2] <= RIM_Z + .001)
            velocity = velocities[body_ids[label]]
            stable[label] = {
                "inside_correct_slot": bounds_ok, "low_m": low.tolist(), "high_m": high.tolist(),
                "linear_speed_mps": float(np.linalg.norm(velocity[:3])),
                "angular_speed_radps": float(np.linalg.norm(velocity[3:])),
            }
        return stable

    capture = None if dry else EpisodeRecorder(env, cfg, out, dt, bounded_video_encoder=True)
    commands = (out / "commands.jsonl").open("w")
    observations = (out / "physics_trace.jsonl").open("w")

    def step():
        env.step([MetaControl(copy.deepcopy(episode.pending_controls))])
        env.sim_step(render=False)
        episode.step_count += 1
        if held is not None:
            arm, label, relative, _ = held
            position, rotation = arm.pose()
            actual = snapshots()[label][0]
            drift = float(np.linalg.norm(actual - (position + rotation @ relative)))
            worst = result.setdefault("max_payload_drift_m", {})
            worst[label] = max(worst.get(label, 0.), drift)
            if drift > .018:
                raise RuntimeError(f"{label} slipped during transport by {drift:.4f} m")
        commands.write(json.dumps({"control": episode.pending_controls}) + "\n")
        if capture and capture.tick(episode.step_count):
            observations.write(json.dumps({
                "step": episode.step_count, "hinge_deg": hinge_deg(),
                "props": {label: value[0].tolist() for label, value in snapshots().items()},
            }) + "\n")

    def hold(arm, grip, duration):
        target = arm.commanded[arm.arm].copy()
        for _ in range(round(duration / dt)):
            arm.command(target, grip)
            step()

    def execute(arm, path, grip, phase, duration=1.0, goal=None, rot=None, contact=False):
        event(phase, arm=arm.index)
        for joint in resample_path(path, round(duration / dt)):
            arm.command(joint, grip)
            step()
        hold(arm, grip, .14)
        if goal is not None:
            actual, actual_rot = arm.pose()
            position_error = float(np.linalg.norm(goal - actual))
            rotation_error = float(np.degrees(Rotation.from_matrix(rot @ actual_rot.T).magnitude()))
            if not contact and (position_error > .010 or rotation_error > 6):
                event("tracking_failure", target_m=goal.tolist(), actual_m=actual.tolist(),
                      angle_error_deg=rotation_error, hinge_deg=hinge_deg(), segment=phase,
                      goal_joints=path[-1].tolist(), measured_joints=joints(arm).tolist())
                raise RuntimeError(f"{phase}: tracking error {position_error:.4f} m / {rotation_error:.1f} deg")

    def plan(arm, start, tcp, rot, phase, carried=None):
        return backend.plan_pose(arm.index, start, np.asarray(tcp) - rot @ TCP, rot, phase, carried)

    def move(arm, tcp, rot, phase, grip, carried=None, contact=False, duration=1.0):
        path = plan(arm, joints(arm), tcp, rot, phase, carried)
        execute(arm, path, grip, phase, duration, np.asarray(tcp) - rot @ TCP, rot, contact)

    def park(arm):
        path = backend.plan_joints(arm.index, joints(arm), homes[arm.index], "park")
        execute(arm, path, OPEN_GRIP, "park")
        if np.max(np.abs(joints(arm) - homes[arm.index])) > .038:
            raise RuntimeError("Arm did not settle at home")

    def placement_rotation(label, source_rotation):
        if label == "tape_roll":
            return source_rotation
        angles = (0, 180) if label == "glue_stick" else (0, 90, 180, 270)
        candidates = [
            box_rot @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
            for angle in angles
        ]
        return min(candidates, key=lambda candidate: Rotation.from_matrix(
            candidate @ source_rotation.T).magnitude())

    def pick_place(label):
        nonlocal active, held
        active = label
        source, object_rot = snapshots()[label]
        object_yaw = Rotation.from_matrix(object_rot).as_euler("xyz")[2]
        target = TARGETS[label]
        destination = local_to_world((target["slot_x"], 0., RIM_Z + target["size"][2] / 2 + .025))
        arms = sorted(episode.arms, key=lambda arm: max(
            np.linalg.norm(source[:2] - arm.kine.base[:2, 3]),
            np.linalg.norm(destination[:2] - arm.kine.base[:2, 3])))
        errors = []
        selected = None
        for pitch in (76., 62., 84., 50.):
            if selected:
                break
            for arm in arms:
                if selected:
                    break
                offsets = (90., -90., 0., 180.) if label == "glue_stick" else (0., 180., 90., -90.)
                for azimuth in offsets:
                    rot = (Rotation.from_euler("z", object_yaw + np.radians(azimuth))
                           * Rotation.from_euler("y", pitch, degrees=True)).as_matrix()
                    width = float(np.abs(object_rot.T @ rot[:, 1]) @ target["size"])
                    if width > .077:
                        continue
                    grasp = source + .003 * UP
                    lift = grasp + .110 * UP
                    desired = placement_rotation(label, object_rot)
                    place_rot = desired @ object_rot.T @ rot
                    try:
                        approach_q = plan(arm, joints(arm), grasp + .057 * UP, rot, "approach")
                        grasp_q = plan(arm, approach_q[-1], grasp, rot, "grasp")
                        lift_q = plan(arm, grasp_q[-1], lift, rot, "lift", label)
                        nominal_drop = destination + place_rot @ rot.T @ (grasp - source)
                        nominal_transfer = plan(arm, lift_q[-1], nominal_drop + .015 * UP, place_rot, "transfer", label)
                        plan(arm, nominal_transfer[-1], nominal_drop, place_rot, "place_over_slot", label)
                    except RuntimeError as error:
                        errors.append(str(error)[:220])
                        continue
                    selected = (arm, rot, approach_q, grasp, lift)
                    break
        save(out / f"{label}_grasp_search.json", {"candidate_failures": errors, "candidate_found": bool(selected)})
        if not selected:
            raise RuntimeError(f"No cuRobo grasp and transfer candidate for {label}")
        arm, rot, approach_q, grasp, lift = selected
        execute(arm, approach_q, OPEN_GRIP, "approach", goal=grasp + .057 * UP - rot @ TCP, rot=rot)
        move(arm, grasp, rot, "grasp", OPEN_GRIP)
        grip = .003
        event("close_gripper", prop=label)
        hold(arm, grip, .55)
        move(arm, lift, rot, "lift", grip, label)
        picked, picked_rot = snapshots()[label]
        if picked[2] - source[2] < .054:
            raise RuntimeError(f"{label} did not lift with the fingers")
        position, measured_rot = arm.pose()
        relative = measured_rot.T @ (picked - position)
        held = (arm, label, relative, measured_rot.T @ picked_rot)
        place_rot = placement_rotation(label, picked_rot) @ picked_rot.T @ measured_rot
        drop = destination - place_rot @ relative + place_rot @ TCP
        transfer_errors = []
        front_center = local_to_world((TARGETS[label]["slot_x"], -.123, RIM_Z + target["size"][2] / 2 + .049))
        side_center = box_pos + box_rot @ np.array([
            ((picked - box_pos) @ box_rot)[0], -.131, max(picked[2] - box_pos[2], .096)
        ])
        for waypoints in ((), (front_center,), (side_center, front_center)):
            candidates = []
            current = joints(arm)
            try:
                for number, waypoint in enumerate(waypoints):
                    wrist = measured_rot if len(waypoints) == 2 and number == 0 else place_rot
                    tcp = waypoint - wrist @ relative + wrist @ TCP
                    path = plan(arm, current, tcp, wrist, "transfer_waypoint", label)
                    candidates.append((path, tcp, wrist, "transfer_waypoint"))
                    current = path[-1]
                transfer = drop + .015 * UP
                path = plan(arm, current, transfer, place_rot, "transfer", label)
                candidates.append((path, transfer, place_rot, "transfer"))
                plan(arm, path[-1], drop, place_rot, "place_over_slot", label)
                break
            except RuntimeError as error:
                transfer_errors.append(str(error)[:240])
        else:
            raise RuntimeError(f"{label}: no collision-free measured transfer: {transfer_errors}")
        for path, tcp, rotation, phase in candidates:
            if phase == "transfer":
                path = plan(arm, joints(arm), tcp, rotation, phase, label)
            execute(arm, path, grip, phase, duration=1.3, goal=tcp - rotation @ TCP, rot=rotation)
        # Rebind the payload transform after transport, as the measured grip
        # may shift slightly while the object stays safely between the fingers.
        picked, picked_rot = snapshots()[label]
        position, measured_rot = arm.pose()
        relative = measured_rot.T @ (picked - position)
        held = (arm, label, relative, measured_rot.T @ picked_rot)
        place_rot = placement_rotation(label, picked_rot) @ picked_rot.T @ measured_rot
        drop = destination - place_rot @ relative + place_rot @ TCP
        move(arm, drop, place_rot, "place_over_slot", grip, label)
        held = None
        hold(arm, OPEN_GRIP, .60)
        retreat_errors = []
        for height, offset_y in ((.036, 0.), (.024, 0.), (.040, -.025), (.055, -.05)):
            retreat = drop + np.array([0., offset_y, height])
            try:
                retreat_path = plan(arm, joints(arm), retreat, place_rot, "released_retreat")
                backend.plan_joints(arm.index, retreat_path[-1], homes[arm.index], "preflight_park")
                break
            except RuntimeError as error:
                retreat_errors.append(str(error)[:210])
        else:
            raise RuntimeError(f"{label}: no safe withdrawal after placement: {retreat_errors}")
        execute(arm, retreat_path, OPEN_GRIP, "released_retreat", goal=retreat - place_rot @ TCP, rot=place_rot)
        check = check_items()[label]
        event("verify_placement", prop=label, **check)
        if not check["inside_correct_slot"]:
            raise RuntimeError(f"{label} did not settle in its designated compartment")
        active = None
        park(arm)

    def close_lid():
        initial = hinge_deg()
        side = box_rot @ np.array([0., 1., 0.])
        errors = []

        def contact_at(angle, x, reach):
            # Place the contact on the exterior face, away from the hinge.
            return local_to_world(np.asarray(HINGE) + lid_rot(angle) @ [x, -reach, .010])

        def find_approach():
            for reach in (.080, .093, .069):
                for arm in episode.arms:
                    preferred = -.156 if arm.index == 0 else .156
                    for point_x in (preferred, .92 * preferred):
                        point = contact_at(initial, point_x, reach)
                        yaw_from_side = 0. if arm.index == 0 else 180.
                        inward = 1. if arm.index == 0 else -1.
                        yaw_from_side += np.degrees(np.arctan2(box_rot[1, 0], box_rot[0, 0]))
                        wrists = [(yaw_from_side + inward * angle, pitch, roll)
                                  for angle, pitch, roll in ((20, 56, 0), (0, 55, 0), (30, 55, 0),
                                                             (15, 48, 90), (0, 46, -90), (33, 62, 0),
                                                             (24, 68, 90), (10, 68, 0), (0, 56, 180))]
                        for yaw, pitch, roll in wrists:
                            rotation = (Rotation.from_euler("z", np.radians(yaw))
                                        * Rotation.from_euler("y", pitch, degrees=True)
                                        * Rotation.from_euler("x", roll, degrees=True)).as_matrix()
                            start = point + .050 * side + .018 * UP
                            near_side = box_rot[:, 0] * np.sign(point_x)
                            outside = start + .045 * near_side + .012 * UP
                            first_push = point - .014 * side
                            try:
                                excursion = plan(arm, joints(arm), outside, rotation, "lid_outboard")
                                approach = plan(arm, excursion[-1], start, rotation, "lid_approach")
                                plan(arm, approach[-1], first_push, rotation, "push_lid")
                                return arm, rotation, outside, excursion, start, point_x, reach
                            except RuntimeError as error:
                                errors.append({"arm": arm.index, "point_x": point_x, "reach": reach,
                                               "yaw": yaw, "pitch": pitch, "roll": roll, "error": str(error)[:140]})
            return None

        candidate = find_approach()
        save(out / "lid_approach_search.json", {"candidate": candidate is not None, "failures": errors})
        if candidate is None:
            raise RuntimeError("Could not approach the open lid from its closing side")
        arm, rotation, outside, excursion, start, point_x, reach = candidate
        event("selected_lid_contact", arm=arm.index, point_x=point_x, hinge_lever_m=reach, target_tcp=start.tolist())
        hold(arm, .002, .28)
        execute(arm, excursion, .002, "lid_outboard", goal=outside - rotation @ TCP, rot=rotation)
        move(arm, start, rotation, "lid_approach", .002)
        actual = initial
        for goal_angle in (-104., -99., -93., -86., -79., -70., -60., -50.):
            if actual > -54.:
                break
            push_point = contact_at(goal_angle, point_x, reach) - .017 * side
            move(arm, push_point, rotation, "push_lid", .002, contact=True, duration=.50)
            actual = hinge_deg()
            hand_position, hand_rotation = arm.pose()
            event("lid_contact_feedback", goal_deg=goal_angle, measured_deg=actual,
                  target_tcp=push_point.tolist(), actual_tcp=(hand_position + hand_rotation @ TCP).tolist(),
                  predicted_contact=contact_at(actual, point_x, reach).tolist())
        if actual < -83.:
            raise RuntimeError(f"Robot contact failed to cross the over-centre hinge point: {actual:.1f} degrees")
        position, measured_rot = arm.pose()
        retreat = position + measured_rot @ TCP + .021 * side + .035 * UP
        move(arm, retreat, rotation, "lid_clearance", OPEN_GRIP)
        previous_angle = hinge_deg()
        stationary_samples = 0
        for _ in range(48):
            hold(arm, OPEN_GRIP, .25)
            angle = hinge_deg()
            stationary_samples = stationary_samples + 1 if angle - previous_angle < .12 else 0
            previous_angle = angle
            angular_speed = abs(float(arr(toolbox.get_joint_velocities())[0]))
            if abs(angle) < CLOSED_DEG - .5 and angular_speed < .06:
                break
            if stationary_samples >= 5 and abs(angle) > CLOSED_DEG:
                raise RuntimeError(f"Released lid stalled at {angle:.1f} degrees")
        else:
            raise RuntimeError(f"Released lid did not settle closed: {hinge_deg():.1f} degrees")
        event("verified_lid_closed", hinge_deg=hinge_deg(), angular_speed_radps=angular_speed)
        park(arm)

    try:
        if lid_probe:
            close_lid()
            result["lid_probe_passed"] = abs(hinge_deg()) <= CLOSED_DEG
            result["probe_hinge_deg"] = hinge_deg()
            return result
        frames = []
        hold_steps = round(.13 / dt)
        if replay_source:
            expected = json.loads((replay_source / "result.json").read_text())["steps"]
            checks = set(range(expected - 7 * hold_steps, expected + 1, hold_steps))
            with (replay_source / "commands.jsonl").open() as commands_in:
                for line in commands_in:
                    episode.pending_controls = json.loads(line)["control"]
                    step()
                    if episode.step_count in checks:
                        frames.append({"hinge_deg": hinge_deg(), "items": check_items()})
            if episode.step_count != expected or len(frames) != 8:
                raise RuntimeError("Replay command stream length mismatch")
        else:
            for label in TARGETS:
                pick_place(label)
            close_lid()
            for _ in range(8):
                for _ in range(hold_steps):
                    step()
                frames.append({"hinge_deg": hinge_deg(), "items": check_items()})
        strict = all(abs(frame["hinge_deg"]) <= CLOSED_DEG and
                     all(item["inside_correct_slot"] and item["linear_speed_mps"] <= .018
                         and item["angular_speed_radps"] <= .23 for item in frame["items"].values())
                     for frame in frames)
        env.run_reward()
        env.reward_manager.step()
        reward = env.reward_manager.get_reward()
        if isinstance(reward, tuple):
            reward = reward[0]
        result.update(strict_success=strict, final_frames=frames, reward=arr(reward).tolist())
        result["success"] = strict and bool(arr(reward).astype(bool).all())
    finally:
        commands.close()
        observations.close()
        result["steps"] = episode.step_count
        if capture:
            capture.close()
            from validate_episode import validate_modalities
            result["modalities"] = validate_modalities(out)
            result["success"] = result["success"] and result["modalities"]["passed"]
        save(out / "expert_result.json", result)
    return result
