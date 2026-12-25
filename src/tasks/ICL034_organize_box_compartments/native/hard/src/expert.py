"""Task expert using official cuRobo paths and measured PhysX feedback."""
import copy
import itertools
import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon

from core.common.episode_recorder import EpisodeRecorder, TCP, arr
from shared_runtime.curobo_planning import quaternion, resample_path
from shared_runtime.fast30 import retime_path
from shared_runtime.native_curobo import NativeCuroboBackend
from shared_runtime.native_x5 import NativeJointView, NativeX5Arm
from spec import CLOSED_DEG, FLOOR_Z, HINGE, INSERT_TOP_Z, LID, RIM_Z, ROOT, SHELL, SLOT_BOUNDS, SLOT_GEOMETRY, TARGETS, resolve_replay_source, save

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
        replay_source = resolve_replay_source(replay_source)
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
    slots = json.loads(SLOT_GEOMETRY.read_text())["slots"]
    footprints = {label: np.asarray(slot["payload_outline_local_m"]) for label, slot in slots.items()}
    cavities = {label: Polygon(slot["pocket_outline_case_m"]) for label, slot in slots.items()}
    fit_boundary = {label: pocket.buffer(.0008) for label, pocket in cavities.items()}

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
        yield ("case/insert", local_to_world((0., 0., (FLOOR_Z + INSERT_TOP_Z) / 2)),
               box_rot, np.array([.236, .143, INSERT_TOP_Z - FLOOR_Z]))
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
            if phase == "approach" and np.max(np.abs(path - path[0])) > 4.0:
                raise RuntimeError("Approach used a long joint winding; evaluate another grasp")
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
            edge_low, edge_high = map(np.asarray, SLOT_BOUNDS[label])
            epsilon = .0007
            bounds_ok = bool(np.all(low[:2] >= edge_low - epsilon)
                             and np.all(high[:2] <= edge_high + epsilon)
                             and FLOOR_Z - .002 <= low[2] <= FLOOR_Z + .008
                             and high[2] <= RIM_Z + .001)
            local_center = (center - box_pos) @ box_rot
            local_rotation = box_rot.T @ rotation
            silhouette = Polygon(footprints[label] @ local_rotation[:2, :2].T + local_center[:2])
            contained = fit_boundary[label].covers(silhouette)
            center_error = float(np.linalg.norm(local_center[:2] - slots[label]["center_case_m"]))
            yaw = TARGETS[label]["yaw"]
            if yaw is None:
                alignment = 1.
            else:
                angle = np.radians(yaw)
                axis = np.array([-np.sin(angle), np.cos(angle), 0.])
                alignment = float(axis @ local_rotation[:, 1])
            if label == "battery":
                alignment = abs(alignment)
            keyed = label in {"hammer", "screwdriver"}
            seated = abs(float(low[2] - FLOOR_Z)) < .003
            bounds_ok = bool(bounds_ok and contained and seated and center_error <= .008
                             and (not keyed or alignment >= np.cos(np.radians(12))))
            velocity = velocities[body_ids[label]]
            stable[label] = {
                "inside_correct_slot": bounds_ok, "low_m": low.tolist(), "high_m": high.tolist(),
                "long_axis_alignment": alignment,
                "outline_inside_pocket": bool(contained),
                "seat_height_error_m": float(low[2] - FLOOR_Z),
                "center_error_m": center_error,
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

    def execute(arm, path, grip, phase, duration=.56, goal=None, rot=None, contact=False):
        carrying = held is not None or phase == "lift"
        guarded = contact or phase in {"grasp", "place_over_slot"}
        velocity = 2.1 if carrying else 1.4 if guarded else 3.6
        acceleration = 38. if carrying else 24. if guarded else 86.
        if carrying and active in {"hammer", "screwdriver"}:
            velocity = 1.8
            acceleration = 31.
        trajectory = retime_path(path, duration, dt, carrying=carrying, contact=guarded,
                                 velocity_limit=velocity, acceleration_limit=acceleration)
        event(phase, arm=arm.index, motion_seconds=(len(trajectory) - 1) * dt)
        for joint in trajectory:
            arm.command(joint, grip)
            step()
        hold(arm, grip, .090 if guarded or carrying else .075)
        if goal is not None:
            actual, actual_rot = arm.pose()
            position_error = float(np.linalg.norm(goal - actual))
            rotation_error = float(np.degrees(Rotation.from_matrix(rot @ actual_rot.T).magnitude()))
            if not contact and (position_error > .010 or rotation_error > 6):
                if position_error < .040 and rotation_error < 15:
                    hold(arm, grip, .18)
                    actual, actual_rot = arm.pose()
                    position_error = float(np.linalg.norm(goal - actual))
                    rotation_error = float(np.degrees(Rotation.from_matrix(rot @ actual_rot.T).magnitude()))
                    if position_error <= .010 and rotation_error <= 6:
                        return
                event("tracking_failure", target_m=goal.tolist(), actual_m=actual.tolist(),
                      angle_error_deg=rotation_error, hinge_deg=hinge_deg(), segment=phase,
                      goal_joints=path[-1].tolist(), measured_joints=joints(arm).tolist())
                raise RuntimeError(f"{phase}: tracking error {position_error:.4f} m / {rotation_error:.1f} deg")

    def plan(arm, start, tcp, rot, phase, carried=None):
        return backend.plan_pose(arm.index, start, np.asarray(tcp) - rot @ TCP, rot, phase, carried)

    def move(arm, tcp, rot, phase, grip, carried=None, contact=False, duration=.56):
        path = plan(arm, joints(arm), tcp, rot, phase, carried)
        execute(arm, path, grip, phase, duration, np.asarray(tcp) - rot @ TCP, rot, contact)

    def park(arm):
        path = backend.plan_joints(arm.index, joints(arm), homes[arm.index], "park")
        execute(arm, path, OPEN_GRIP, "park", duration=.47)
        if np.max(np.abs(joints(arm) - homes[arm.index])) > .030:
            hold(arm, OPEN_GRIP, .12)
        if np.max(np.abs(joints(arm) - homes[arm.index])) > .038:
            raise RuntimeError("Arm did not settle at home")

    def placement_rotation(label, source_rotation):
        yaw = TARGETS[label]["yaw"]
        if yaw is None:
            return source_rotation
        angles = (yaw, yaw + 180.) if label == "battery" else (yaw,)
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
        # Lower the narrow parts farther into the recess before opening the jaws.
        release_bottom = {"battery": .032, "hammer": .034, "screwdriver": .032}.get(label, .044)
        destination = local_to_world((*target["slot"], release_bottom + target["size"][2] / 2))
        arms = sorted(episode.arms, key=lambda arm: max(
            np.linalg.norm(source[:2] - arm.kine.base[:2, 3]),
            np.linalg.norm(destination[:2] - arm.kine.base[:2, 3])))
        errors = []
        selected = None
        front_center = local_to_world((target["slot"][0], -.131, RIM_Z + target["size"][2] / 2 + .049))
        is_long = label in {"hammer", "screwdriver"}
        for pitch in (76., 62., 84., 50., 68., 90.):
            if selected:
                break
            for arm in arms:
                if selected:
                    break
                if is_long:
                    offsets = (90., -90., 73., -73., 107., -107., 56., -56., 124., -124.)
                else:
                    offsets = (90., -90., 0., 180.) if target["yaw"] is not None else (0., 180., 90., -90.)
                for azimuth in offsets:
                    rot = (Rotation.from_euler("z", object_yaw + np.radians(azimuth))
                           * Rotation.from_euler("y", pitch, degrees=True)).as_matrix()
                    width = float(np.abs(object_rot.T @ rot[:, 1]) @ target["size"])
                    if width > 2 * OPEN_GRIP - .004:
                        continue
                    grasp = source + .003 * UP
                    lift = grasp + .110 * UP
                    desired = placement_rotation(label, object_rot)
                    place_rot = desired @ object_rot.T @ rot
                    try:
                        approach_q = plan(arm, joints(arm), grasp + .057 * UP, rot, "approach")
                        grasp_q = plan(arm, approach_q[-1], grasp, rot, "grasp")
                        lift_q = plan(arm, grasp_q[-1], lift, rot, "lift", label)
                        nominal_offset = place_rot @ rot.T @ (grasp - source)
                        nominal_drop = destination + nominal_offset
                        nominal_entry = nominal_drop + .015 * UP
                        try:
                            nominal_transfer = plan(arm, lift_q[-1], nominal_entry, place_rot, "transfer", label)
                        except RuntimeError:
                            waypoint = plan(arm, lift_q[-1], front_center + nominal_offset, place_rot,
                                            "transfer_waypoint", label)
                            nominal_transfer = plan(arm, waypoint[-1], nominal_entry, place_rot, "transfer", label)
                        plan(arm, nominal_transfer[-1], nominal_drop, place_rot, "place_over_slot", label)
                    except RuntimeError as error:
                        errors.append(str(error)[:220])
                        continue
                    selected = (arm, rot, approach_q, grasp, lift, desired)
                    break
        save(out / f"{label}_grasp_search.json", {"candidate_failures": errors, "candidate_found": bool(selected)})
        if not selected:
            raise RuntimeError(f"No cuRobo grasp and transfer candidate for {label}")
        arm, rot, approach_q, grasp, lift, desired = selected
        execute(arm, approach_q, OPEN_GRIP, "approach", goal=grasp + .057 * UP - rot @ TCP, rot=rot)
        move(arm, grasp, rot, "grasp", OPEN_GRIP)
        grip = .003
        event("close_gripper", prop=label)
        hold(arm, grip, .34)
        move(arm, lift, rot, "lift", grip, label)
        picked, picked_rot = snapshots()[label]
        if picked[2] - source[2] < .054:
            raise RuntimeError(f"{label} did not lift with the fingers")
        position, measured_rot = arm.pose()
        relative = measured_rot.T @ (picked - position)
        held = (arm, label, relative, measured_rot.T @ picked_rot)
        place_rot = desired @ picked_rot.T @ measured_rot
        drop = destination - place_rot @ relative + place_rot @ TCP
        transfer_errors = []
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
            execute(arm, path, grip, phase, duration=.70, goal=tcp - rotation @ TCP, rot=rotation)
        # Rebind the payload transform after transport, as the measured grip
        # may shift slightly while the object stays safely between the fingers.
        picked, picked_rot = snapshots()[label]
        position, measured_rot = arm.pose()
        relative = measured_rot.T @ (picked - position)
        held = (arm, label, relative, measured_rot.T @ picked_rot)
        place_rot = desired @ picked_rot.T @ measured_rot
        drop = destination - place_rot @ relative + place_rot @ TCP
        move(arm, drop, place_rot, "place_over_slot", grip, label)
        if label != "tape_roll":
            center, actual_tool_rot = snapshots()[label]
            local_center = (center - box_pos) @ box_rot
            dx = destination - center
            angle_error = Rotation.from_matrix(desired @ actual_tool_rot.T).magnitude()
            event("pre_release_pose", prop=label, center_case_m=local_center.tolist(),
                  error_m=float(np.linalg.norm(dx)), angle_error_deg=float(np.degrees(angle_error)))
            if .003 < np.linalg.norm(dx) < .012 and angle_error < np.radians(8):
                drop += dx
                move(arm, drop, place_rot, "place_over_slot", grip, label, duration=.40)
        held = None
        if label != "tape_roll":
            target_joints = arm.commanded[arm.arm].copy()
            finger = float(arm.robot.get_joint_positions()[arm.grip[0]])
            for gap in np.linspace(finger, OPEN_GRIP, round(.18 / dt)):
                arm.command(target_joints, gap)
                step()
        hold(arm, OPEN_GRIP, .38)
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
        hold(arm, .002, .19)
        execute(arm, excursion, .002, "lid_outboard", goal=outside - rotation @ TCP, rot=rotation)
        move(arm, start, rotation, "lid_approach", .002)
        actual = initial
        for goal_angle in (-104., -99., -93., -86., -79., -70., -60., -50.):
            if actual > -54.:
                break
            push_point = contact_at(goal_angle, point_x, reach) - .017 * side
            move(arm, push_point, rotation, "push_lid", .002, contact=True, duration=.34)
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
            initial = snapshots()
            order = sorted(TARGETS, key=lambda label: (np.sign(TARGETS[label]["slot"][1]),
                           np.linalg.norm(initial[label][0] - local_to_world((*TARGETS[label]["slot"], 0.)))))
            for label in order:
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
        result["physics_dt_s"] = dt
        result["motion_duration_s"] = episode.step_count * dt
        if capture:
            capture.close()
            from validate_episode import validate_modalities
            result["modalities"] = validate_modalities(out)
            result["success"] = result["success"] and result["modalities"]["passed"]
        save(out / "expert_result.json", result)
    return result
