"""Physical X5 serveware placement for the ICL036 Clean pilot."""

import json
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


TABLE_Z = 0.765
OPEN = 0.044
CLOSED = 0.006
TCP = np.array([0.151, 0.0, -0.000244])
TOP_DOWN = np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])
# Measured wall midline radius and depth below the rim of the current models.
WALL_CONTACT = {"bowl": (0.0357, 0.011), "cup": (0.0345, 0.016)}
# Replay of the original wall pinch identifies a stable sector in the cup frame.
CUP_GRASP_SECTOR_DEG = (20.0, 17.0, 23.0)
WALL_CLOSE = -0.006  # X5 position target adds preload against the vessel wall.
PLATE_RIM_RADIUS = 0.0371
PLATE_RIM_DEPTH = 0.002
PLATE_TILT_DEG = 33
PLATE_OPEN = 0.018
PLATE_TABLE_MARGIN = 0.001
PLATE_ENTRY_OFFSET = 0.018
MOTION_SECONDS = {
    "approach_high": 1.35, "approach": 1.05, "grasp": 0.90,
    "lift": 1.85, "transfer": 2.8, "lower": 1.6, "withdraw": 1.05, "return_zero": 1.35,
}
FAST_SORT_SECONDS = {
    "approach_high": 0.67, "approach": 0.41, "grasp": 0.45,
    "lift": 1.00, "transfer": 1.08, "lower": 0.72,
    "withdraw": 0.45, "return_zero": 0.57, "rim_height": 0.39, "rim_clear": 0.39,
}
ZERO_TOLERANCE_RAD = 0.025


def run_motion(env, config, repo, output, evidence, result, targets):
    from env.robot_manager.control_manager import MetaControl
    from omegaconf import OmegaConf
    from tasks.ICL010_place_dual_shoes.collection_tools.pilot import configure_fingertip_material
    from pxr import Gf, Usd, UsdGeom
    from core.common.curobo_execution import execute_path
    from core.common.curobo_planning import quaternion
    from core.common.native_curobo import NativeCuroboBackend
    from core.common.native_x5 import NativeJointView, NativeX5Arm, numpy_value
    from core.common.tiled_video_capture import RGBVideoRecorder
    from core.common.x5_kinematics import cartesian_joint_path

    class ServewarePlanner(NativeCuroboBackend):
        def exclude_obstacle(self, name, carried, phase):
            return name == carried or (name == self.env.active_target and phase in {"grasp", "withdraw"})

        def scene(self, index, carried, phase=None):
            model = super().scene(index, carried, phase)
            base = self.env.arms[index].kine.base
            for name, low, high in obstacles:
                center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
                model["cuboid"][f"icl036_clutter_{name}"] = {
                    "dims": (high - low).tolist(), "pose": center.tolist() + quaternion(base[:3, :3].T),
                }
            return model

        def plan_pose(self, index, current, position, orientation, phase, carried=None):
            try:
                return super().plan_pose(index, current, position, orientation, phase, carried)
            except RuntimeError as failure:
                if "pose planning failed" not in str(failure):
                    raise
                kine = self.env.arms[index].kine
                seen = []
                for seed in (current, *np.random.default_rng(36).uniform(-1.8, 1.8, (6, 6))):
                    try:
                        goal = kine.solve(position, orientation, seed)
                    except RuntimeError:
                        continue
                    if any(np.max(np.abs(goal - previous)) < 0.03 for previous in seen):
                        continue
                    seen.append(goal)
                    answer = self.planner.plan_joint(current, goal)
                    if answer.get("status") != "Success":
                        continue
                    path = np.asarray(answer["position"], dtype=float)
                    if (path.ndim == 2 and path.shape[1] == 6 and len(path) and np.isfinite(path).all()
                            and np.max(np.abs(path[0] - current)) <= 0.03
                            and np.max(np.abs(path[-1] - goal)) <= 0.03):
                        result.setdefault("joint_goal_replans", []).append({"phase": phase, "arm": index})
                        return path
                raise

    manager = env.robot_manager
    manager.set_origin_endpose()
    manager.set_robot_init_state()
    result["fingertip_contact"] = configure_fingertip_material(env, manager)
    objects = {obj.instance_config.get("label"): obj
               for obj in env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values()}
    episode = SimpleNamespace(
        native_env=env, manager=manager, repo=repo, args=SimpleNamespace(output_dir=output),
        stage=env.scene_manager.stage, native_objects=objects,
        robots=[NativeJointView(key) for key in manager.robot_key],
        configs=OmegaConf.to_container(config.robot.robots, resolve=True),
        pending_controls={}, physics_dt=float(config.sim.dt), step_count=0, result=result, active_target=None,
    )
    result.update(events=[], pilot_objects=list(targets), item_motion={}, objects_completed=[], motion_completed=False)
    obstacles = [(row["asset"]["id"], *np.asarray(row["actual_bounds_world_m"]))
                 for row in result.get("hard_scene", {}).get("distractors", [])]
    episode.arms = [NativeX5Arm(episode, index) for index in range(2)]
    use_plate_rim = "plate" in targets
    finger_meshes = {}
    if use_plate_rim:
        from scipy.spatial import ConvexHull

        cache = UsdGeom.XformCache()
        for path in result["fingertip_contact"]["colliders"]:
            collider = episode.stage.GetPrimAtPath(path)
            root, link = path.split("/collisions/", 1)[0].rsplit("/", 1)
            link_prim = episode.stage.GetPrimAtPath(f"{root}/{link}")
            vertices = []
            for child in Usd.PrimRange(collider, Usd.TraverseInstanceProxies()):
                if child.IsA(UsdGeom.Mesh):
                    relative, _ = cache.ComputeRelativeTransform(child, link_prim)
                    points = UsdGeom.Mesh(child).GetPointsAttr().Get()
                    vertices.extend(relative.Transform(Gf.Vec3d(*point)) for point in points)
            if not vertices:
                raise RuntimeError(f"Missing finger collision mesh at {path}")
            finger_meshes[root, link] = np.unique(np.asarray(vertices), axis=0)
        plate_prim = episode.stage.GetPrimAtPath(evidence["plate"]["prim_path"])
        plate_mesh = episode.stage.GetPrimAtPath(evidence["plate"]["collision_prims"][0])
        relative, _ = cache.ComputeRelativeTransform(plate_mesh, plate_prim)
        vertices = np.array([relative.Transform(Gf.Vec3d(*p))
                             for p in UsdGeom.Mesh(plate_mesh).GetPointsAttr().Get()])
        vertices *= evidence["plate"]["scale"]
        plate_hull = vertices[ConvexHull(vertices).vertices]
    episode.parking = [np.zeros(len(arm.arm)) for arm in episode.arms]
    motion_seconds = FAST_SORT_SECONDS if use_plate_rim else MOTION_SECONDS
    result["motion_seconds"] = motion_seconds
    result["zero_tolerance_rad"] = ZERO_TOLERANCE_RAD
    result["arm_zero_checks"] = []
    episode.curobo_backend = ServewarePlanner(episode)
    fps = 30
    stride = max(1, round(1 / (episode.physics_dt * fps)))
    recorder = RGBVideoRecorder(env, output / "video_head.mp4", camera_name="cam_head",
                                fps=fps, every_steps=1, include_third_person=True)

    def object_pose(name):
        pos, quat = objects[name].get_world_pose()
        return numpy_value(pos).reshape(3), Rotation.from_quat(np.roll(numpy_value(quat).reshape(4), -1)).as_matrix()

    def closest_arm(position):
        return min(episode.arms, key=lambda item: np.linalg.norm(position - item.kine.base[:3, 3]))

    def state(name):
        obj = objects[name]
        geometry = np.asarray(evidence[name]["bbox_local"])
        goal = evidence[name]["goal_center_xy"]
        zone = evidence[name]["goal_half_size_xy"]
        pos, rotation = object_pose(name)
        corners = geometry @ rotation.T + pos
        floor_z = float(np.min(plate_hull @ rotation[2]) + pos[2]) if use_plate_rim and name == "plate" else corners[:, 2].min()
        return {
            "position": pos.tolist(), "upright": bool(rotation[2, 2] >= math.cos(math.radians(12))),
            "orientation_xyzw": Rotation.from_matrix(rotation).as_quat().tolist(),
            "in_zone": bool(np.all(np.abs(corners[:, :2] - goal) <= zone)),
            "floor_gap_m": float(floor_z - TABLE_Z),
            "linear_m_s": float(np.linalg.norm(numpy_value(obj.get_linear_velocity()))),
            "angular_rad_s": float(np.linalg.norm(numpy_value(obj.get_angular_velocity()))),
            "gripper_m": float(np.mean(arm.robot.get_joint_positions()[arm.grip])),
        }

    def zero_error(item):
        return float(np.max(np.abs(item.robot.get_joint_positions()[item.arm] - episode.parking[item.index])))

    def finger_pose(link):
        view = arm.finger_views[link]
        positions, quaternions = view.get_world_poses()
        position = numpy_value(positions).reshape(3)
        orientation = Rotation.from_quat(np.roll(numpy_value(quaternions).reshape(4), -1)).as_matrix()
        return position, orientation

    def check_plate_table_clearance(phase):
        gap = math.inf
        for link in ("link7", "link8"):
            position, orientation = finger_pose(link)
            mesh = finger_meshes[arm.root_path, link]
            gap = min(gap, float(position[2] + (mesh @ orientation[2]).min() - TABLE_Z))
            if obstacles:
                points = mesh @ orientation.T + position
                low, high = points.min(axis=0), points.max(axis=0)
                distance, nearest = min(
                    (float(np.linalg.norm(np.maximum(np.maximum(low - end, start - high), 0))), name)
                    for name, start, end in obstacles
                )
                proof = result["item_motion"]["plate"].get("finger_clutter_clearance")
                if proof is None or distance < proof["min_gap_m"]:
                    result["item_motion"]["plate"]["finger_clutter_clearance"] = {
                        "min_gap_m": distance, "closest": nearest, "phase": phase, "step": episode.step_count,
                    }
                if distance <= 0.0:
                    raise RuntimeError(f"Plate gripper entered the bounds of {nearest} during {phase}")
        proof = result["item_motion"]["plate"]["table_clearance"]
        proof["samples"] += 1
        if proof["min_gap_m"] is None or gap < proof["min_gap_m"]:
            proof.update(min_gap_m=gap, phase=phase, step=episode.step_count)
        if gap < PLATE_TABLE_MARGIN:
            raise RuntimeError(f"Plate gripper tabletop clearance at {phase}: {gap:.4f} m")

    def step(stream, phase):
        for item in episode.arms:
            if item.index != arm.index:
                item.command(episode.parking[item.index], OPEN)
        env.step([MetaControl(episode.pending_controls.copy())])
        episode.step_count += 1
        env.sim_step(render=False)
        if plate_rim:
            check_plate_table_clearance(phase)
        if episode.step_count % stride == 0:
            recorder.capture(force=True)
            idle = next(item for item in episode.arms if item.index != arm.index)
            idle_error = zero_error(idle)
            if idle_error > ZERO_TOLERANCE_RAD:
                raise RuntimeError(f"Idle arm {idle.index} left zero: {idle_error:.4f} rad")
            stream.write(json.dumps({"step": episode.step_count, "phase": phase, "target": label,
                                     "idle_arm": idle.index, "idle_zero_error_rad": idle_error, **state(label)}) + "\n")
            stream.flush()

    def move(stream, phase, target, grip=OPEN):
        arm.mark(phase)
        if plate_rim and phase in {"approach", "rim_height", "grasp", "rim_clear", "withdraw"}:
            seconds = motion_seconds[phase]
            path = straight_path(target)
            for _ in execute_path(arm, path, seconds, grip, settle_steps=60):
                step(stream, phase)
            actual, orientation = arm.pose()
            if np.linalg.norm(actual - target) > 0.004 or Rotation.from_matrix(tool_rotation @ orientation.T).magnitude() > 0.055:
                joint_error = arm.robot.get_joint_positions()[arm.arm] - path[-1]
                raise RuntimeError(f"Plate gripper lost tracking at {phase}: {actual.tolist()} vs {target.tolist()}, "
                                   f"joint errors {joint_error.round(4).tolist()}")
            return
        for _ in arm.move(target, tool_rotation, seconds=motion_seconds[phase], grip=grip):
            step(stream, phase)

    def straight_path(target):
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        start = arm.kine.fk(current)
        return cartesian_joint_path(arm.kine, start[:3, 3], start[:3, :3], target,
                                    tool_rotation, current, position_step=0.007, angle_step=0.03)

    def carry_straight(stream, phase, target, *, seconds=None, held_offset=None):
        arm.mark(phase)
        path = straight_path(target)
        tool_position, tool_orientation = arm.pose()
        if held_offset is None:
            held_offset = tool_orientation.T @ (object_pose(label)[0] - tool_position)
        for _ in execute_path(arm, path, seconds or motion_seconds[phase], closed):
            step(stream, phase)
            if episode.step_count % stride != 0:
                continue
            measured = state(label)
            if measured["gripper_m"] < held_min or not measured["upright"]:
                raise RuntimeError(f"{label} slipped during {phase}: {measured}")
            tool_position, tool_orientation = arm.pose()
            offset = tool_orientation.T @ (np.asarray(measured["position"]) - tool_position)
            slip = float(np.linalg.norm(offset - held_offset))
            if label == "cup":
                proof = result["item_motion"][label].setdefault("grip_slip_m", {})
                proof[phase] = max(proof.get(phase, 0.0), slip)
            if slip > 0.010:
                raise RuntimeError(f"{label} moved relative to the jaws during {phase}: {measured}")
            if plate_rim:
                object_rotation = Rotation.from_quat(measured["orientation_xyzw"]).as_matrix()
                tilt = math.degrees(math.acos(np.clip(object_rotation[2, 2], -1.0, 1.0)))
                slip = float(np.linalg.norm(offset - plate_hold_position))
                angular = math.degrees(Rotation.from_matrix(
                    plate_hold_rotation.T @ tool_orientation.T @ object_rotation).magnitude())
                proof = result["item_motion"]["plate"]["carry"]
                proof["max_slip_m"] = max(proof["max_slip_m"], slip)
                proof["max_tilt_deg"] = max(proof["max_tilt_deg"], tilt)
                proof["max_grip_rotation_deg"] = max(proof["max_grip_rotation_deg"], angular)
                if slip > 0.006 or angular > 10:
                    raise RuntimeError(f"Plate shifted in the jaws during {phase}: {slip:.4f} m, {angular:.1f} deg")
            if obstacles:
                matrix = Rotation.from_quat(measured["orientation_xyzw"]).as_matrix()
                points = geometry @ matrix.T + measured["position"]
                low, high = points.min(axis=0), points.max(axis=0)
                distance, nearest = min(
                    (float(np.linalg.norm(np.maximum(np.maximum(low - b, a - high), 0))), name)
                    for name, a, b in obstacles
                )
                clearance = result["item_motion"][label].setdefault("hard_clearance", {})
                if phase not in clearance or distance < clearance[phase]["distance_m"]:
                    clearance[phase] = {"distance_m": distance, "nearest_clutter": nearest}
                if distance < 0.012:
                    raise RuntimeError(f"{label} lost clearance from {nearest} during {phase}: {distance:.4f} m")
            if phase == "transfer" and measured["floor_gap_m"] < 0.035:
                raise RuntimeError(f"{label} lost tabletop clearance during {phase}: {measured}")
        actual, orientation = arm.pose()
        if np.linalg.norm(actual - target) > 0.006 or Rotation.from_matrix(tool_rotation @ orientation.T).magnitude() > 0.055:
            raise RuntimeError(f"X5 did not track the straight {phase} target")

    def hold(stream, phase, grip, seconds, require_seated=False):
        arm.mark(phase)
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        samples = []
        for _ in range(math.ceil(seconds / episode.physics_dt)):
            arm.command(current, grip)
            step(stream, phase)
            if require_seated and episode.step_count % stride == 0:
                measured = state(label)
                samples.append(measured)
                held_ok = measured["gripper_m"] >= held_min if grip == closed else (
                    measured["linear_m_s"] <= 0.035 and measured["angular_rad_s"] <= 0.35)
                height_error = 0.001 if plate_rim else 0.007
                if not (measured["in_zone"] and measured["upright"] and abs(measured["floor_gap_m"]) <= height_error
                        and held_ok):
                    raise RuntimeError(f"{label} is not seated and stable during {phase}: {measured}")
        if require_seated:
            positions = np.asarray([sample["position"] for sample in samples])
            rotations = Rotation.from_quat([sample["orientation_xyzw"] for sample in samples])
            if (len(positions) < 2 or np.max(np.linalg.norm(positions - positions[0], axis=1)) > 0.003
                    or np.max((rotations[0].inv() * rotations).magnitude()) > 0.06):
                raise RuntimeError(f"{label} moved during {phase}")
            result["item_motion"][label][phase] = {"samples": len(samples), "seconds": seconds, "last": samples[-1]}

    def return_zero(stream):
        arm.mark("return_zero")
        for _ in arm.move_joints(episode.parking[arm.index], seconds=motion_seconds["return_zero"], grip=OPEN):
            step(stream, "return_zero")
        error = zero_error(arm)
        if error > ZERO_TOLERANCE_RAD:
            raise RuntimeError(f"Arm {arm.index} did not return to zero: {error:.4f} rad")
        arm.mark("zero_reached")
        result["arm_zero_checks"].append({"target": label, "arm": arm.index, "max_joint_error_rad": error})

    def verify_wall_contact(radial, radius, contact):
        center, _ = object_pose(label)
        pads = []
        for link, offset_y in (("link7", -0.0230), ("link8", 0.0230)):
            pose = manager.get_link_pose(arm.native_robot, link, env_idx_list=[0], is_relative=False)[0]
            transform = Rotation.from_quat(np.roll(pose[3:], -1))
            pad = np.asarray(pose[:3]) + transform.apply([0.0644, offset_y, 0.0])
            pads.append((float(np.dot(pad[:2] - center[:2], radial)), float(pad[2])))
        (inner, inner_z), (outer, outer_z) = sorted(pads)
        if not inner + 0.0002 < radius < outer - 0.0002:
            raise RuntimeError(f"{label} wall is not between the finger pads: {inner:.4f}, {outer:.4f}")
        result["item_motion"][label]["wall_contact"] = {"inner_pad_radius_m": inner, "outer_pad_radius_m": outer}
        if plate_rim:
            if not outer_z < contact[2] < inner_z:
                raise RuntimeError(f"Plate rim is not between the upper and lower fingertips: {outer_z:.4f}, {inner_z:.4f}")
            result["item_motion"][label]["wall_contact"].update(inner_pad_z_m=inner_z, outer_pad_z_m=outer_z)

    try:
        recorder.warmup()
        trace = "cup_trajectory.jsonl" if tuple(targets) == ("cup",) else "trajectory.jsonl"
        with (output / trace).open("w") as stream:
            for target_index, label in enumerate(targets):
                plate_rim = use_plate_rim and label == "plate"
                episode.active_target = label
                result["item_motion"][label] = {}
                geometry = np.asarray(evidence[label]["bbox_local"])
                goal = np.asarray(evidence[label]["goal_center_xy"])
                before, orientation = object_pose(label)
                arm = closest_arm(before)
                arm.target = label
                radius, depth = WALL_CONTACT.get(label, (0.0, 0.009))
                if plate_rim:
                    radius, depth = PLATE_RIM_RADIUS, PLATE_RIM_DEPTH
                    result["item_motion"][label].update(
                        table_clearance={"samples": 0, "min_gap_m": None},
                        carry={"max_slip_m": 0.0, "max_tilt_deg": 0.0, "max_grip_rotation_deg": 0.0},
                    )
                closed, held_min = (WALL_CLOSE, 0.0006) if radius else (CLOSED, 0.013)
                result["item_motion"][label].update(
                    closed_command_m=closed, held_min_m=held_min,
                    grasp_style="wall_pinch" if radius else "centered",
                    wall_radius_m=radius, contact_depth_m=depth,
                )
                world_top = float((geometry @ orientation.T + before)[:, 2].max())
                yaws = (0, 90, -90, 180, 45, -45, 135, -135)
                if label == "bowl":
                    # Start on the side of the rim facing the robot mounts.
                    yaws = (90, 0, -90, 180, 45, -45, 135, -135)
                if plate_rim:
                    yaws = (45, -135, 90, -90, 0, 180, -45, 135)
                approaches = [(yaw, None) for yaw in yaws]
                if label == "cup":
                    cup_yaw = math.degrees(math.atan2(orientation[1, 0], orientation[0, 0]))
                    # While the wrist can flip, both variants approach the same cup-wall sector.
                    approaches = [(cup_yaw + sector + flip, sign)
                                  for sector in CUP_GRASP_SECTOR_DEG
                                  for flip, sign in ((0, 1), (180, -1))]
                    result["item_motion"][label]["initial_body_yaw_deg"] = cup_yaw
                for approach_index, (yaw, side) in enumerate(approaches):
                    tool_rotation = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ TOP_DOWN
                    axis = tool_rotation[:2, 1]
                    toward_mount = arm.kine.base[:2, 3] - before[:2]
                    radial_sign = side if side is not None else (1 if np.dot(axis, toward_mount) >= 0 else -1)
                    radial = axis * radial_sign
                    if plate_rim:
                        tool_rotation = tool_rotation @ Rotation.from_euler(
                            "z", -radial_sign * PLATE_TILT_DEG, degrees=True).as_matrix()
                    contact = np.r_[before[:2] + radial * radius, world_top - depth]
                    down = contact - tool_rotation @ TCP
                    entry = np.r_[radial * PLATE_ENTRY_OFFSET, 0.0] if plate_rim else np.zeros(3)
                    start_step = episode.step_count
                    try:
                        move(stream, "approach_high", down + entry + [0, 0, 0.085])
                        result["item_motion"][label]["grasp_yaw_deg"] = yaw
                        result["item_motion"][label]["grasp_contact_xyz_m"] = contact.tolist()
                        if label == "cup":
                            local_radial = orientation.T @ np.r_[radial, 0]
                            result["item_motion"][label]["grasp_sector_deg"] = math.degrees(
                                math.atan2(local_radial[1], local_radial[0]))
                        break
                    except RuntimeError:
                        if episode.step_count != start_step or approach_index == len(approaches) - 1:
                            raise
                open_near = PLATE_OPEN if plate_rim else OPEN
                if plate_rim:
                    hold(stream, "pre_open", open_near, 0.19)
                move(stream, "approach", down + entry + [0, 0, 0.040], grip=open_near)
                if plate_rim:
                    move(stream, "rim_height", down + entry, grip=open_near)
                move(stream, "grasp", down, grip=open_near)
                if plate_rim:
                    drift = float(np.linalg.norm(object_pose(label)[0] - before))
                    result["item_motion"][label]["preclose_drift_m"] = drift
                    if drift > 0.003:
                        raise RuntimeError(f"Open plate gripper pushed the plate by {drift:.4f} m")
                hold(stream, "close", closed, 0.70 if label == "cup" else 0.48)
                if state(label)["gripper_m"] < held_min:
                    raise RuntimeError(f"{label} was not held after closing the jaws")
                if radius:
                    verify_wall_contact(radial, radius, contact)
                if plate_rim:
                    gripper_position, gripper_rotation = arm.pose()
                    plate_position, plate_rotation = object_pose(label)
                    plate_hold_position = gripper_rotation.T @ (plate_position - gripper_position)
                    plate_hold_rotation = gripper_rotation.T @ plate_rotation
                current, tool_rotation = arm.pose()
                if label == "cup":
                    offset = tool_rotation.T @ (object_pose(label)[0] - current)
                    carry_straight(stream, "lift", current + [0, 0, 0.014],
                                   seconds=0.85, held_offset=offset)
                    carry_straight(stream, "lift", current + [0, 0, 0.075],
                                   seconds=1.38, held_offset=offset)
                else:
                    carry_straight(stream, "lift", current + [0, 0, 0.075])
                lifted, _ = object_pose(label)
                if lifted[2] - before[2] < 0.055:
                    raise RuntimeError(f"{label} did not rise with the closed gripper")
                current, _ = arm.pose()
                carry_straight(stream, "transfer", current + np.r_[goal - lifted[:2], 0.0])
                measured = state(label)
                current, _ = arm.pose()
                seated_gap = -0.00035 if plate_rim else 0.0015
                delta = np.r_[goal - np.asarray(measured["position"])[:2], seated_gap - measured["floor_gap_m"]]
                carry_straight(stream, "lower", current + delta)
                hold(stream, "seat_check", closed, 0.30, require_seated=True)
                arm.mark("release_authorized")
                hold(stream, "release", open_near, 0.25 if use_plate_rim else 0.38)
                current, _ = arm.pose()
                if plate_rim and not obstacles:
                    move(stream, "rim_clear", current + entry, grip=open_near)
                    current, _ = arm.pose()
                move(stream, "withdraw", current + [0, 0, 0.075], grip=open_near)
                if plate_rim:
                    hold(stream, "reopen", OPEN, 0.19)
                hold(stream, "placed", OPEN, 0.43 if use_plate_rim else 0.55, require_seated=True)
                next_target = targets[target_index + 1:target_index + 2]
                next_arm = closest_arm(object_pose(next_target[0])[0]) if use_plate_rim and next_target else None
                if next_arm is not arm:
                    return_zero(stream)
                result["objects_completed"].append(label)
                print(f"ICL036_PLACEMENT_VERIFIED {label}", flush=True)
            final = {name: state(name) for name in targets}
            for name, measured in final.items():
                measured.pop("gripper_m")
                if not (measured["in_zone"] and measured["upright"] and abs(measured["floor_gap_m"]) <= 0.007
                        and measured["linear_m_s"] <= 0.035 and measured["angular_rad_s"] <= 0.35):
                    raise RuntimeError(f"{name} left its assigned region or lost stability")
            result["final_objects"] = final
            result["final_zero_error_rad"] = [zero_error(item) for item in episode.arms]
            if max(result["final_zero_error_rad"]) > ZERO_TOLERANCE_RAD:
                raise RuntimeError("One or more arms did not finish at their zero pose")
            result["motion_completed"] = True
            print("ICL036_MOTION_VERIFIED", flush=True)
    finally:
        recorder.close()
        result["motion_videos"] = recorder.camera_videos
