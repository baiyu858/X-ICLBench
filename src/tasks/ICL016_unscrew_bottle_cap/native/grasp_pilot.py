"""Plan and measure a native bottle pinch, trial lift and empty reset."""
import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from shared_runtime.asset_paths import asset_root
from shared_runtime.fast30 import retime_path
from shared_runtime.native_curobo import NativeCuroboBackend
from shared_runtime.native_recording import NativeRecording
from shared_runtime.native_x5 import NativeJointView, NativeX5Arm, numpy_value
from shared_runtime.curobo_planning import quaternion
from shared_runtime.x5_grasp_geometry import load_x5_gripper

TCP = np.array([.151, 0., -.000244])
OPEN = .044


def pose(obj):
    p, r = obj.get_world_pose()
    return numpy_value(p).reshape(3), Rotation.from_quat(
        np.roll(numpy_value(r).reshape(4), -1)).as_matrix()


class BottlePlanner(NativeCuroboBackend):
    """Use live PhysX transforms for moving obstacles in a Fabric scene."""

    def exclude_obstacle(self, name, carried, phase):
        if (name == "cap" and carried == "body" and phase in
                {"preflight_lift", "trial_lift", "preflight_stage", "stage_for_turn"}):
            joint = self.stage.GetPrimAtPath("/World/ICL016ThreadPilot")
            if joint and joint.GetAttribute("physics:jointEnabled").Get():
                return True
        return super().exclude_obstacle(name, carried, phase)

    def scene(self, index, carried, phase=None):
        from pxr import Usd, UsdGeom

        model = super().scene(index, carried, phase)
        base = self.env.arms[index].kine.base
        other = self.env.arms[1 - index]
        articulation = other.robot.key
        link_poses = numpy_value(articulation.data.body_link_pose_w[0])
        by_name = dict(zip(articulation.body_names, link_poses))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
        xforms = UsdGeom.XformCache()
        proxies = self.env.result["native_collision_proxies"][str(index)]
        for key, item in proxies.items():
            name = item["object"]
            path = item["prim_path"]
            prim = self.stage.GetPrimAtPath(path)
            if name in self.env.native_objects:
                position, rotation = pose(self.env.native_objects[name])
            elif name.startswith("other_arm/"):
                link = name.split("/")[-1]
                parent = link if link in by_name else "link6"
                native_pose = by_name[parent]
                position = native_pose[:3]
                rotation = Rotation.from_quat(np.roll(native_pose[3:], -1)).as_matrix()
                if parent != link:
                    if link not in ("camera", "camera_base"):
                        raise RuntimeError(f"Missing articulated link: {link}")
                    wrist = self.stage.GetPrimAtPath(other.root_path + "/link6")
                    relative = (np.linalg.inv(np.asarray(xforms.GetLocalToWorldTransform(wrist)).T)
                                @ np.asarray(xforms.GetLocalToWorldTransform(prim)).T)
                    position = position + rotation @ relative[:3, 3]
                    rotation = rotation @ relative[:3, :3]
            else:
                continue
            if name == "body":
                # Follow the tapered shoulder of the physical collision hull.
                ranges = [([-.034, -.034, -.109], [.034, .034, .045]),
                          ([-.034, -.034, .045], [.034, .034, .073]),
                          ([-.024, -.024, .073], [.024, .024, .093])]
            else:
                bounds = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
                ranges = [(bounds.GetMin(), bounds.GetMax())]
            for part, (low, high) in enumerate(ranges):
                low, high = np.asarray(low), np.asarray(high)
                center = position + rotation @ ((high + low) / 2)
                half_extent = np.abs(rotation) @ ((high - low) / 2)
                local = base[:3, :3].T @ (center - base[:3, 3])
                if self.exclude_obstacle(name, carried, phase):
                    local = np.full(3, 100.)
                model["cuboid"][key if part == 0 else f"{key}_{part}"] = {
                    "dims": np.maximum(high - low, .0001).tolist(),
                    "pose": local.tolist() + quaternion(base[:3, :3].T @ rotation),
                }
                if part == 0:
                    item["world_low_m"] = (center - half_extent).tolist()
                    item["world_high_m"] = (center + half_extent).tolist()
        return model


class Recording(NativeRecording):
    def __init__(self, episode):
        self.__dict__.update(vars(episode))
        self.step_count = self.frame_count = 0
        self.stream = self.video_index = self.depth_writer = self.recorder = None
        self.result["physics_dt_s"] = self.physics_dt

    def state(self, label):
        obj = self.native_objects[label]
        p, r = obj.get_world_pose()
        return dict(position_m=numpy_value(p).tolist(), quaternion_wxyz=numpy_value(r).tolist(),
                    linear_velocity_m_s=numpy_value(obj.get_linear_velocity()).tolist(),
                    angular_velocity_rad_s=numpy_value(obj.get_angular_velocity()).tolist())

    @contextmanager
    def session(self):
        try:
            self.open_recording()
            self.setup_video()
            yield self
        except BaseException:
            try:
                self.close_recording()
            except Exception as exc:
                print(f"Partial recording could not be validated: {exc}", flush=True)
            raise
        self.close_recording()


def run_grasp(env, cfg, repo, out, objects, right_arm, turn_pilot=False, dataset=False,
              recording_class=Recording):
    from env.robot_manager.control_manager import MetaControl

    manager = env.robot_manager
    episode = SimpleNamespace(native_env=env, manager=manager, repo=repo,
                              robots=[NativeJointView(key) for key in manager.robot_key],
                              physics_dt=float(cfg.sim.dt), args=SimpleNamespace(output_dir=out),
                              result={}, stage=env.scene_manager.stage, native_objects=objects,
                              configs=OmegaConf.to_container(cfg.robot.robots, resolve=True),
                              pending_controls={})
    episode.arms = [NativeX5Arm(episode, index) for index in range(len(episode.robots))]
    if dataset:
        with recording_class(episode).session() as recorder:
            run_motion(episode, out, right_arm, turn_pilot, recorder)
        return {**episode.result, "video_frames": recorder.frame_count,
                "steps_completed": recorder.step_count}
    return run_motion(episode, out, right_arm, turn_pilot)


def run_motion(episode, out, right_arm, turn_pilot, recorder=None):
    from env.robot_manager.control_manager import MetaControl

    env = episode.native_env
    objects = episode.native_objects
    arm = episode.arms[int(right_arm)]
    planner = BottlePlanner(episode)
    holding_arm = arm
    geometry = load_x5_gripper(asset_root(episode.repo) / "Robots/x5/X5A.urdf")
    body = objects["body"]
    measured = []
    turns = []
    grip = OPEN
    dt = episode.physics_dt

    def current():
        return arm.robot.get_joint_positions()[arm.arm].copy()

    def step(q):
        arm.command(q, grip)
        env.step([MetaControl(episode.pending_controls)])
        env.sim_step(render=False)
        monitor = getattr(episode, "held_cap_reference", None)
        if monitor is not None:
            cap_position, cap_rotation = pose(objects["cap"])
            tool_position, tool_rotation = cap_arm.pose()
            expected_position = tool_position + tool_rotation @ monitor["offset"]
            slip = float(np.linalg.norm(cap_position - expected_position))
            relative = tool_rotation.T @ cap_rotation
            angular_slip = np.degrees(Rotation.from_matrix(
                relative @ monitor["rotation"].T).magnitude())
            if slip > .018 or angular_slip > 28.:
                raise RuntimeError(
                    f"Bottle cap slipped in the gripper ({slip:.3f} m, {angular_slip:.1f} deg)")
        if recorder is not None:
            recorder.step_count += 1
            recorder.capture_after_step()

    def follow(path, phase, *, carrying=False, contact=False):
        arm.phase = phase
        velocity_limit = 1.8 if contact else 2.6 if carrying else 3.8
        acceleration_limit = 24. if contact else 40. if carrying else 60.
        samples = retime_path(path, .22, dt, carrying=carrying, contact=contact,
                              velocity_limit=velocity_limit,
                              acceleration_limit=acceleration_limit)
        peak_velocity = 0.
        previous = current()
        for q in samples:
            step(q)
            actual = current()
            peak_velocity = max(peak_velocity, float(np.max(np.abs(actual-previous))/dt))
            previous = actual
        settle_steps = 1
        for settle_steps in range(1, 51):
            step(samples[-1])
            if (np.max(np.abs(current()-samples[-1])) < .0015 and
                    np.max(np.abs(arm.robot.get_joint_velocities()[arm.arm])) < .08):
                break
        error = float(np.max(np.abs(current()-samples[-1])))
        with (out / "measured_phase_endpoints.jsonl").open("a") as trace:
            trace.write(json.dumps(dict(phase=phase, arm=arm.index,
                body=pose(body)[0].tolist(), cap=pose(objects["cap"])[0].tolist(),
                wrists=[a.pose()[0].tolist() for a in episode.arms],
                finger_joints=[a.robot.get_joint_positions()[a.grip].tolist() for a in episode.arms],
                endpoint_error_rad=error)) + "\n")
        allowed_error = .065 if phase in ("cap_table_approach", "cap_place") else .018
        if error > allowed_error:
            raise RuntimeError(f"{phase} endpoint tracking error {error:.5f} rad")
        measured.append(dict(phase=phase, duration_s=(len(samples)+settle_steps)*dt,
                             peak_measured_joint_speed_rad_s=peak_velocity,
                             final_joint_error_rad=error, settle_seconds=settle_steps*dt))
        (out / "grasp_progress.json").write_text(json.dumps(measured, indent=2) + "\n")

    def plan(p, r, phase, exempt=None, start=None):
        start = current() if start is None else start
        return planner.plan_pose(arm.index, start, p, r, phase, exempt)

    def set_grip(target, seconds):
        nonlocal grip
        q = current()
        for value in np.linspace(grip, target, max(2, round(seconds/dt))):
            grip = float(value)
            step(q)

    home = current()
    body_p, body_r = pose(body)
    body_start_p = body_p.copy()
    body_start_r = body_r.copy()
    axis = body_r[:, 2].copy()
    axis[2] = 0.
    axis /= np.linalg.norm(axis)
    transverse = np.cross([0., 0., 1.], axis)
    errors = []
    downwards = np.array([0., 0., -1.])
    candidates = [
        (tilt*transverse + np.sqrt(1.-tilt*tilt)*downwards, -.022)
        for tilt in (0., .44, -.44, .62, -.62)
    ]
    # ICL060's axial approach keeps the jaws parallel to the tabletop.
    candidates.extend(
        (tilt*axis + np.sqrt(1.-tilt*tilt)*downwards, band)
        for tilt in (.35, -.35, .6, -.6)
        for band in (-.035, .012)
    )
    reach_direction = body_p - np.asarray(episode.configs[arm.index]["default_root_pos"])
    reach_direction[2] = 0.
    reach_direction /= np.linalg.norm(reach_direction)
    for direction in (reach_direction, axis.copy(), -axis):
        for tilt in (.8, .93):
            down = tilt * direction + np.sqrt(1. - tilt*tilt) * downwards
            candidates.extend((down, band) for band in (-.045, .015))
    turn_side = -1. if holding_arm.index == 1 else 1.

    def work_pose(center, axis, wrist_position, wrist_rotation, fraction, twist_fraction,
                  offset_y=0., heading_y=.57, offset_x=0.):
        target_axis = np.array([turn_side * .82, heading_y])
        yaw = np.arctan2(target_axis[1], target_axis[0]) - np.arctan2(axis[1], axis[0])
        delta = Rotation.from_euler("z", twist_fraction * np.arctan2(np.sin(yaw), np.cos(yaw))).as_matrix()
        target = center + fraction * (np.array([-.01 * turn_side + offset_x,
                                                -.105 + offset_y, .865]) - center)
        return target + delta @ (wrist_position - center), delta @ wrist_rotation, target, delta

    stage_needed = turn_pilot
    stage_options = [(1., 1.), (1., 1., -.055), (1., 1., .045),
                     (.85, 1.), (.72, .72), (1., .5), (1., .25), (1., 0.), (.55, .25)]
    # A successful holder IK pose can block the other wrist. Alternate only
    # the after-lift work station across retries of the same initial layout.
    layout_attempt = next((int(token[3:]) for token in out.name.split("_")
                           if token.startswith("try") and token[3:].isdigit()), 0)
    if layout_attempt >= 24:
        # Give the other hand space at the cap. Rotate the first candidate
        # across retries so one feasible but sliding pinch cannot dominate.
        trials = [(-.48, -.052), (-.35, .012), (-.70, -.048),
                  (-.52, .004), (-.80, -.045), (-.66, -.028)]
        start = (layout_attempt // 2) % len(trials)
        candidates[:0] = [(tilt * axis + np.sqrt(1.-tilt*tilt) * downwards, band)
                           for tilt, band in trials[start:] + trials[:start]]
        if holding_arm.index == 0 and layout_attempt % 4 != 1:
            candidates.insert(0, (-.6 * axis + .8 * downwards, .012))
    if layout_attempt >= 9:
        alternatives = [(1., 1., -.030, -.35, .045 * turn_side),
                        (1., 1., .035, .95, .035 * turn_side),
                        (1., 1., -.075, .10, .055 * turn_side)]
        stage_options.insert(0, alternatives[(layout_attempt // 2) % len(alternatives)])

    def bottle_frame(orientation):
        # The horizontal bottle can roll on the table during the open approach.
        axis = orientation[:, 2]
        across = np.cross([0., 0., 1.], axis)
        across /= np.linalg.norm(across)
        return np.column_stack([across, np.cross(axis, across), axis])

    def open_target_boxes(center, frame):
        # Roll-invariant enclosures of the same rings as the ICL016 PhysX hull.
        axis = frame[:, 2]
        return [(name, center + axis*(low+high)/2, frame, np.array([2*r, 2*r, high-low]))
                for name, low, high, r in [('bottle', -.109, .045, .034),
                    ('shoulder', .045, .073, .034), ('neck', .073, .093, .024),
                    ('lid', .0965, .1097, .0161)]]

    frame = bottle_frame(body_r)
    boxes = open_target_boxes(body_p, frame)
    observed = np.eye(4)
    observed[:3, 3], observed[:3, :3] = arm.pose()
    fk_offset = observed @ np.linalg.inv(arm.kine.fk(current()))

    def check_open_route(path, boxes):
        geometry.check_path(path, lambda q: fk_offset @ arm.kine.fk(q), OPEN, boxes,
                            minimum_steps=12)

    for down, band in candidates:
        jaw_axis = np.cross(axis, down)
        jaw_axis /= np.linalg.norm(jaw_axis)
        signs = (-1., 1.) if layout_attempt >= 24 and holding_arm.index == 0 else (1., -1.)
        for sign in signs:
            side = sign*jaw_axis
            rotation = np.column_stack([down, side, np.cross(down, side)])
            tcp = body_p+band*axis+[0., 0., .005]
            grasp = tcp-rotation@TCP
            approach = grasp - .08 * down
            lift = grasp + [0., 0., .057]
            try:
                geometry.check_pose(grasp, rotation, OPEN, boxes)
                entry = plan(approach, rotation, "approach")
                descent = plan(grasp, rotation, "preflight_descend", "body", entry[-1])
                check_open_route(descent, boxes)
                raised = plan(lift, rotation, "preflight_lift", "body", descent[-1])
                if stage_needed:
                    held_center = body_p + [0., 0., .057]
                    for selected_stage in stage_options:
                        work_p, work_r, _, _ = work_pose(held_center, axis, lift, rotation, *selected_stage)
                        try:
                            transfer = plan(work_p, work_r, "preflight_stage", "body", raised[-1])
                            if np.max(np.abs(transfer - raised[-1])) < 3.2:
                                break
                        except RuntimeError:
                            continue
                    else:
                        raise RuntimeError("No short loaded path to the shared cap station")
                break
            except RuntimeError as exc:
                errors.append(str(exc))
        else:
            continue
        break
    else:
        raise RuntimeError(f"No feasible pinch and lift pose: {errors[-3:]}")
    # The bottle is free before closure. Re-register a disturbed bottle from
    # PhysX before trying the original bottle-local pinch point again.
    local_tcp = frame.T @ (tcp - body_p)
    local_rotation = frame.T @ rotation
    follow(entry, "approach")
    for attempt in range(2):
        center, orientation = pose(body)
        frame = bottle_frame(orientation)
        tcp = center + frame @ local_tcp
        rotation = frame @ local_rotation
        grasp = tcp - rotation @ TCP
        boxes = open_target_boxes(center, frame)
        geometry.check_pose(grasp, rotation, OPEN, boxes)
        descent = plan(grasp, rotation, "descend", "body")
        check_open_route(descent, boxes)
        follow(descent, "descend", contact=True)
        actual_center, actual_orientation = pose(body)
        displacement = np.linalg.norm(actual_center - center)
        tipped = actual_orientation[:, 2] @ orientation[:, 2] < np.cos(np.deg2rad(5.))
        tool_p, tool_r = arm.pose()
        actual_frame = bottle_frame(actual_orientation)
        measured_target = actual_center + actual_frame @ local_tcp
        residual = measured_target - (tool_p + tool_r @ TCP)
        error = np.linalg.norm(residual)
        can_correct = (.0025 < error <= .008 and displacement <= .008 and not tipped
                       and np.max(np.abs(current()-descent[-1])) < .004)
        if tipped or (displacement > .004 and not can_correct):
            if attempt:
                raise RuntimeError("Bottle moved again before open-gripper closure")
            # Retrace the known entry with open fingers to clear the bottle.
            retreat = np.vstack([current(), descent[::-1]])
            follow(retreat, "open_realign", contact=True)
            continue
        if can_correct:
            # Start a fresh registration at the measured roll position; the
            # validated in-place approach must still finish within 4 mm of it.
            center, orientation = actual_center, actual_orientation
            rotation = actual_frame @ local_rotation
            grasp = measured_target - rotation @ TCP
            correction = plan(grasp, rotation, "descend", "body")
            check_open_route(correction, open_target_boxes(center, actual_frame))
            follow(correction, "descend", contact=True)
        tool_p, tool_r = arm.pose()
        actual_center, actual_orientation = pose(body)
        measured_target = actual_center + bottle_frame(actual_orientation) @ local_tcp
        if (np.linalg.norm(tool_p + tool_r @ TCP - measured_target) > .006 or
                np.linalg.norm(actual_center-center) > .004 or
                actual_orientation[:, 2] @ orientation[:, 2] < np.cos(np.deg2rad(5.))):
            raise RuntimeError("Measured open pinch is not aligned with the current bottle")
        break
    set_grip(.027, .26)
    fingers = arm.robot.get_joint_positions()[arm.grip]
    if np.min(fingers-grip) < .0006:
        raise RuntimeError(f"No bilateral pinch resistance: {fingers.tolist()}")
    start_z = pose(body)[0][2]
    lift = grasp + [0., 0., .057]
    follow(plan(lift, rotation, "trial_lift", "body"), "trial_lift", carrying=True)
    rise = float(pose(body)[0][2] - start_z)
    if rise < .033:
        raise RuntimeError(f"Bottle did not follow gripper: rise={rise:.5f} m")
    if turn_pilot:
        cap = objects["cap"]
        body_p, body_r = pose(body)
        axis = body_r[:, 2]
        staging_return = None
        if stage_needed:
            lift_position, lift_rotation = arm.pose()
            # Bring the neck toward the opposite arm at a measured shared work pose.
            # Rotate around the held bottle, preserving its actual wrist offset.
            for option in [selected_stage, *(s for s in stage_options if s != selected_stage)]:
                new_position, new_rotation, target_body, delta = work_pose(
                    body_p, axis, lift_position, lift_rotation, *option)
                try:
                    staging_path = plan(new_position, new_rotation,
                                        "stage_for_turn", "body")
                    if np.max(np.abs(staging_path - current())) > 3.2:
                        continue
                except RuntimeError:
                    continue
                follow(staging_path, "stage_for_turn", carrying=True)
                staged_p, staged_r = pose(body)
                if (np.linalg.norm(staged_p - target_body) > .018
                        or staged_r[:, 2] @ (delta @ axis) < .99):
                    raise RuntimeError("Bottle slipped during transfer to the shared reach zone")
                staging_return = lift_position, lift_rotation
                body_p, body_r = staged_p, staged_r
                break
        holding_target = grip
        holding_arm.target = "body"
        arm = episode.arms[1 - arm.index]
        cap_arm = arm
        turning_home = current()
        grip = OPEN
        cap_p, cap_r = pose(cap)
        axis = body_r[:, 2]
        arm_base = np.asarray(episode.configs[arm.index]["default_root_pos"], float)
        radial = cap_p - arm_base
        radial[2] = 0.
        radial /= np.linalg.norm(radial)
        stroke_degrees = 9. if layout_attempt >= 15 and layout_attempt % 4 < 2 else 11.5
        strokes_per_grasp = 2 if holding_arm.index == 0 and stage_needed else 3
        if layout_attempt >= 15:
            strokes_per_grasp = 1
        spin = Rotation.from_rotvec(axis*np.deg2rad(stroke_degrees)).as_matrix()
        approach_directions = [Rotation.from_rotvec(axis*np.deg2rad(yaw)).apply(radial)
                               for yaw in (0., 25., -25., 50., -50., 65., -65.)]
        # Reach the exposed lid from its end or above when all rotations of
        # the base-to-lid direction would leave the wrist behind the bottle.
        radial_directions = len(approach_directions)
        for axial in (.92, .65, .3, 0.):
            direction = -axial * axis + np.sqrt(1. - axial*axial) * downwards
            for roll in (0., 35., -35., 70., -70.):
                approach_directions.append(Rotation.from_rotvec(axis * np.deg2rad(roll)).apply(
                    direction / np.linalg.norm(direction)))
        if layout_attempt >= 24:
            approach_directions = (approach_directions[radial_directions:]
                                   + approach_directions[:radial_directions])
        # The X5 fingertips extend beyond the lid midplane. An axial pinch
        # allows the lid's flat face to reach the tabletop before the fingertips.
        outward_pinch = [v for v in approach_directions if v @ axis <= -.48]
        sideways_pinch = [v for v in approach_directions if v @ axis > -.48]
        cap_candidates = [(direction, sign)
                          for group in (outward_pinch, sideways_pinch)
                          for sign in (1., -1.) for direction in group]
        if layout_attempt >= 24:
            holder_position, holder_rotation = holding_arm.pose()
            holder_opening = holding_arm.robot.get_joint_positions()[holding_arm.grip]
            held_fingers = []
            for name, vertices in geometry.meshes(holder_opening).items():
                low, high = vertices.min((0, 1)), vertices.max((0, 1))
                held_fingers.append((name, holder_position + holder_rotation @ ((low + high) / 2),
                                     holder_rotation, high - low))
            wrist_frame = np.eye(4)
            wrist_frame[:3, 3], wrist_frame[:3, :3] = arm.pose()
            cap_fk_offset = wrist_frame @ np.linalg.inv(arm.kine.fk(current()))
        for approach_axis, jaw_sign in cap_candidates:
            side = np.cross(axis, approach_axis)
            side *= jaw_sign / np.linalg.norm(side)
            cap_tool = np.column_stack([approach_axis, side, np.cross(approach_axis, side)])
            wrist = cap_p - cap_tool @ TCP
            cap_pre = wrist - approach_axis*.065
            try:
                approach_path = plan(cap_pre, cap_tool, "cap_approach")
                if np.max(np.abs(approach_path - current())) > np.pi:
                    raise RuntimeError("Cap approach requires a winding joint route")
                # Straight-elbow goals consistently stalled in measured runs.
                if approach_path[-1, 2] < .015:
                    raise RuntimeError("Cap approach crosses the straight elbow pose")
                endpoint = approach_path[-1]
                if endpoint[3] < -2.1 and abs(endpoint[4]) > 1.15:
                    raise RuntimeError("Cap approach folds the wrist into the forearm")
                preflight = plan(wrist, cap_tool, "cap_preflight", "cap", approach_path[-1])
                if layout_attempt >= 24:
                    geometry.check_path(preflight, lambda q: cap_fk_offset @ arm.kine.fk(q),
                                        OPEN, held_fingers, minimum_steps=12)
                test_rotation = cap_tool
                for stroke in range(strokes_per_grasp):
                    test_rotation = spin @ test_rotation
                    preflight = plan(cap_p - test_rotation @ TCP, test_rotation,
                                     f"cap_preflight_turn_{stroke}", "cap", preflight[-1])
                    if np.max(np.abs(preflight - preflight[0])) > 1.:
                        raise RuntimeError("Cap turn preflight requires a winding joint route")
            except RuntimeError as exc:
                errors.append(str(exc))
                continue
            try:
                follow(approach_path, "cap_approach")
            except RuntimeError as exc:
                if "endpoint tracking error" not in str(exc):
                    raise
                # The fingers are still open and clear of the lid. Return to
                # the measured start before trying a different approach.
                if np.linalg.norm(pose(body)[0] - body_p) > .008:
                    raise RuntimeError("Bottle disturbed during the open cap approach") from exc
                fallback = planner.plan_joints(arm.index, current(), turning_home,
                                               "cap_approach_retry_return")
                follow(fallback, "cap_approach_retry_return")
                errors.append(str(exc))
                continue
            break
        else:
            raise RuntimeError(f"No feasible cap grasp: {errors[-2:]}")
        follow(plan(wrist, cap_tool, "cap_descend", "cap"), "cap_descend", contact=True)
        set_grip(.006, .22)
        fingers = arm.robot.get_joint_positions()[arm.grip]
        if np.min(fingers-grip) < .0006:
            raise RuntimeError(f"No cap pinch resistance: {fingers.tolist()}")
        arm.target = "cap"
        joint = episode.stage.GetPrimAtPath("/World/ICL016ThreadPilot")
        cumulative_turn = 0.
        wrist_turn = 0.
        for index in range(48):
            before_p, before_r = pose(body)
            before_cap_p, before_cap_r = pose(cap)
            phase = f"turn_{index}"
            for command_degrees in (stroke_degrees, 8., 5.):
                turn_rotation = Rotation.from_rotvec(axis * np.deg2rad(command_degrees)).as_matrix()
                candidate_tool = turn_rotation @ cap_tool
                wrist = before_cap_p - candidate_tool @ TCP
                try:
                    turn_path = plan(wrist, candidate_tool, phase, "cap")
                    if np.max(np.abs(turn_path - turn_path[0])) > 1.:
                        raise RuntimeError("Loaded cap turn requires a winding joint route")
                except RuntimeError:
                    if command_degrees == 5.:
                        raise
                    continue
                break
            follow(turn_path, phase, contact=True)
            cap_tool = candidate_tool
            wrist_turn += command_degrees
            after_p, after_r = pose(body)
            after_cap_p, after_cap_r = pose(cap)
            relative_spin = (after_r.T @ after_cap_r) @ (before_r.T @ before_cap_r).T
            turn = np.degrees(np.arctan2(relative_spin[1, 0], relative_spin[0, 0]))
            turns.append(dict(index=index, command_degrees=command_degrees,
                              relative_turn_degrees=float(turn),
                              bottle_shift_m=float(np.linalg.norm(after_p-before_p)),
                              cap_shift_m=float(np.linalg.norm(after_cap_p-before_cap_p))))
            (out / "turn_progress.json").write_text(json.dumps(turns, indent=2) + "\n")
            if turn < command_degrees*.35 or turns[-1]["bottle_shift_m"] > .012:
                raise RuntimeError(f"Cap turn did not follow the commanded motion: {turns[-1]}")
            cumulative_turn += turn
            from pxr import Gf
            from scene import CAP_OFFSET
            joint.GetAttribute("physics:localPos0").Set(Gf.Vec3f(
                0., 0., CAP_OFFSET + .007*cumulative_turn/360.))
            if cumulative_turn >= 360.:
                break
            if (index + 1) % strokes_per_grasp == 0:
                set_grip(OPEN, .13)
                cap_p = pose(cap)[0]
                reset_turn = Rotation.from_rotvec(axis * np.deg2rad(-wrist_turn)).as_matrix()
                cap_tool = reset_turn @ cap_tool
                wrist = cap_p - cap_tool @ TCP
                follow(plan(wrist, cap_tool, f"regrasp_{index}", "cap"),
                       f"regrasp_{index}", contact=True)
                set_grip(.006, .16)
                if np.min(arm.robot.get_joint_positions()[arm.grip]-grip) < .0006:
                    raise RuntimeError("Cap contact lost after regrasp")
                wrist_turn = 0.
        if cumulative_turn < 240.:
            raise RuntimeError(f"Insufficient measured loosening angle {cumulative_turn:.1f} deg")
        joint.GetAttribute("physics:jointEnabled").Set(False)
        detached_start = pose(cap)[0]
        wrist = detached_start - cap_tool @ TCP + axis*.050
        follow(plan(wrist, cap_tool, "remove_cap", "cap"), "remove_cap", carrying=True)
        cap_lift = float(axis @ (pose(cap)[0] - detached_start))
        if cap_lift < .034:
            raise RuntimeError(f"Detached cap did not lift with left gripper ({cap_lift:.4f} m)")
        tool_p, tool_r = arm.pose()
        carry_offset = tool_r.T @ (pose(cap)[0] - tool_p)
        episode.held_cap_reference = {
            "offset": carry_offset.copy(),
            "rotation": tool_r.T @ pose(cap)[1],
        }
        cap_center = pose(body)[0] + np.cross([0., 0., 1.], axis)*.14
        cap_center[2] = .765 + .018
        placed = False
        place_errors = []
        near_arm = pose(body)[0].copy()
        toward_arm = arm_base[:2] - near_arm[:2]
        near_arm[:2] += .16 * toward_arm / np.linalg.norm(toward_arm)
        near_arm[2] = cap_center[2]
        near_detach = pose(cap)[0].copy()
        near_detach[2] = cap_center[2]
        # Keep the detached cap clear while the gripping hand parks the bottle.
        # A simultaneous cross-table cap placement can knock it out of the holder.
        cap_grip = grip
        def park_bottle(initial_path):
            nonlocal arm, grip
            arm = holding_arm
            grip = holding_target
            if initial_path is not None:
                follow(initial_path, "stage_return", carrying=True)
            follow(plan(grasp, rotation, "lower", "body"), "lower", carrying=True, contact=True)
            set_grip(OPEN, .18)
            arm.target = None
            released_at = pose(body)[0].copy()
            released_wrist, released_rotation = arm.pose()
            for distance in (.020, .043):
                clear_path = plan(released_wrist - released_rotation[:, 0] * distance,
                                  released_rotation, "body_release_clear", "body")
                if np.max(np.abs(clear_path - current())) > .75:
                    raise RuntimeError("Open gripper withdrawal requires a winding route")
                follow(clear_path, "body_release_clear", contact=True)
                if np.linalg.norm(pose(body)[0] - released_at) > .018:
                    raise RuntimeError("Open gripper pushed the bottle during withdrawal")
            follow(plan(approach, rotation, "retreat"), "retreat")
            follow(planner.plan_joints(arm.index, current(), home, "return"), "return")
            arm = cap_arm
            grip = cap_grip

        retreat_vector = (arm_base - tool_p).copy()
        retreat_vector[2] = 0.
        retreat_vector /= np.linalg.norm(retreat_vector)
        shifts = [axis * .055 + [0., 0., .025], axis * .035 + [0., 0., .025],
                  retreat_vector * .080 + [0., 0., .040], [0., 0., .060],
                  axis * .025 + [0., 0., .045]]
        for shift in shifts:
            try:
                path = plan(tool_p + shift, tool_r, "clear_bottle_neck", "cap")
                elbow, wrist_pitch, wrist_roll = path[-1, [2, 3, 4]]
                if (elbow < .015 or (wrist_pitch < -2. and abs(wrist_roll) > 1.)
                        or np.max(np.abs(path - path[0])) > 1.2):
                    continue
            except RuntimeError:
                continue
            follow(path, "clear_bottle_neck", carrying=True)
            break
        body_parked = False
        if staging_return is not None:
            arm = holding_arm
            return_position, return_rotation = staging_return
            try:
                return_path = plan(return_position, return_rotation, "preflight_body_return", "body")
            except RuntimeError:
                arm = cap_arm
            else:
                park_bottle(return_path)
                body_parked = True
        else:
            park_bottle(None)
            body_parked = True
        tool_p, tool_r = arm.pose()
        candidates = [(cap_center, tool_r), (cap_center + [0., .05, 0.], tool_r),
                      (cap_center + [.04, 0., 0.], tool_r), (near_arm, tool_r),
                      (near_detach, tool_r)]
        down = np.array([0., 0., -1.])
        side = tool_r[:, 1].copy()
        side[2] = 0.
        if np.linalg.norm(side) < .1:
            side = np.array([1., 0., 0.])
        side /= np.linalg.norm(side)
        overhead = np.column_stack([down, side, np.cross(down, side)])
        candidates.extend((center, overhead) for center in (near_detach, near_arm, cap_center))
        for yaw in (-30., 30., -60., 60.):
            candidates.append((near_arm, Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                               @ tool_r))
        outward = axis.copy()
        outward[2] = 0.
        outward /= np.linalg.norm(outward)
        # Clear the stationary gripping hand and let the symmetric jaws lower
        # the detached lid onto its rim from several overhead wrist angles.
        for travel in (.045, .08):
            center = near_detach + travel * outward
            for yaw in (0., 45., -45., 90., -90., 180.):
                orient = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ overhead
                candidates.append((center, orient))
        # A lid released on its cylindrical rim can roll beyond the placement
        # zone. Use the measured cap frame in the hand to place a flat face.
        cap_axis = pose(cap)[1][:, 2]
        flat_trials = []
        for face in (1., -1.):
            align, _ = Rotation.align_vectors([[0., 0., face]], [cap_axis])
            flat_wrist = align.as_matrix() @ tool_r
            for center in (near_detach + .045 * outward, near_arm, cap_center,
                           near_arm + [0., -.060, 0.], near_arm + [0., .055, 0.]):
                flat_center = center.copy()
                flat_center[2] = .765 + .0075
                for yaw in (0., 60., -60., 120., -120., 180.):
                    orient = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ flat_wrist
                    # Retain the measured attitude of the lid in the jaws.
                    # Account for finger clearance at both ends of jaw opening.
                    wrist0 = flat_center - orient @ carry_offset
                    min_z = min((vertices @ orient[2] + wrist0[2]).min()
                                for opening in (.006, OPEN)
                                for vertices in geometry.meshes(opening).values())
                    height = max(.002, .767 - min_z)
                    if height <= .035:
                        flat_trials.append((flat_center, orient, height))
        trials = flat_trials + [(center, orient, height) for center, orient in candidates
                                for height in (.004, .025, .04)]
        for candidate, candidate_rotation, release_height in trials:
            candidate_wrist = candidate - candidate_rotation @ carry_offset
            try:
                above = candidate_wrist + [0., 0., .085]
                lower = candidate_wrist + [0., 0., release_height]
                approach_path = None
                try:
                    lower_path = plan(lower, candidate_rotation, "cap_place_direct", "cap")
                except RuntimeError:
                    approach_path = plan(above, candidate_rotation, "cap_table_approach", "cap")
                    lower_path = plan(lower, candidate_rotation, "cap_place_preflight",
                                      "cap", approach_path[-1])
                start = current()
                segments = ([approach_path, lower_path] if approach_path is not None
                            else [lower_path])
                if any(np.max(np.abs(segment - start)) > np.pi for segment in segments):
                    raise RuntimeError("Cap placement requires a winding joint route")
                withdraw_targets = [candidate_wrist + [0., 0., .085]]
                withdraw_targets.extend(lower - candidate_rotation[:, 0] * distance
                                        for distance in (.065, .04))
                withdraw_targets.append(lower + [0., 0., .065])
                for withdrawal in withdraw_targets:
                    try:
                        plan(withdrawal, candidate_rotation, "cap_release_preflight",
                             "cap", lower_path[-1])
                        break
                    except RuntimeError:
                        continue
                else:
                    raise RuntimeError("No clear withdrawal from this cap placement")
                if approach_path is not None:
                    follow(approach_path, "cap_table_approach", carrying=True)
                    lower_path = plan(lower, candidate_rotation, "cap_place", "cap")
                follow(lower_path, "cap_place", carrying=True, contact=True)
                measured_cap = pose(cap)[0]
                if (np.linalg.norm(measured_cap - (candidate+[0., 0., release_height])) > .040
                        or not .770 < measured_cap[2] < .835):
                    raise RuntimeError("Cap missed the measured placement target")
            except RuntimeError as exc:
                place_errors.append(str(exc))
                continue
            cap_center = candidate
            wrist = candidate_wrist
            tool_r = candidate_rotation
            placed = True
            break
        if not placed:
            raise RuntimeError(f"No physically reachable cap placement: {place_errors[-3:]}")
        arm.phase = "cap_release"
        stationary = current()
        for _ in range(round(.20/dt)):
            step(stationary)
            if (np.linalg.norm(numpy_value(cap.get_linear_velocity())) < .012
                    and np.linalg.norm(numpy_value(cap.get_angular_velocity())) < .35):
                break
        episode.held_cap_reference = None
        set_grip(OPEN, .18)
        arm.target = None
        for retreat_target in [withdrawal, *withdraw_targets]:
            try:
                retreat_path = plan(retreat_target, tool_r, "cap_retreat", "cap")
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError("No withdrawal from the measured cap release pose")
        follow(retreat_path, "cap_retreat")
        arm.phase = "cap_settle"
        retreat_joints = current()
        stable_steps = 0
        for _ in range(round(.45/dt)):
            step(retreat_joints)
            cap_speed = float(np.linalg.norm(numpy_value(cap.get_linear_velocity())))
            stable_steps = stable_steps + 1 if cap_speed <= .025 else 0
            if stable_steps >= round(.06/dt):
                break
        cap_final = pose(cap)[0]
        placement_error = float(np.linalg.norm(cap_final[:2] - cap_center[:2]))
        if (placement_error > .045 or not .768 < cap_final[2] < .80
                or stable_steps < round(.06/dt)):
            raise RuntimeError(
                f"Released cap did not settle in the placement zone: "
                f"position={cap_final.tolist()}, XY error={placement_error:.3f} m, "
                f"speed={cap_speed:.3f} m/s")
        follow(planner.plan_joints(arm.index, current(), turning_home, "left_return"), "left_return")
        arm.target = None
        if not body_parked:
            arm = holding_arm
            return_position, return_rotation = staging_return
            park_bottle(plan(return_position, return_rotation, "stage_return", "body"))
        arm = holding_arm
    else:
        follow(plan(grasp, rotation, "lower", "body"), "lower", carrying=True, contact=True)
        set_grip(OPEN, .18)
        arm.target = None
        follow(plan(approach, rotation, "retreat"), "retreat")
        follow(planner.plan_joints(arm.index, current(), home, "return"), "return")
    result = dict(arm=arm.index, lift_rise_m=rise, motions=measured, turns=turns, success=True)
    if turn_pilot:
        final_body_p, final_body_r = pose(body)
        final_axis = final_body_r[:, 2]
        start_axis = body_start_r[:, 2]
        orientation_error = float(np.degrees(np.arccos(
            np.clip(final_axis @ start_axis, -1., 1.))))
        if np.linalg.norm(final_body_p - body_start_p) > .025 or orientation_error > 8.:
            raise RuntimeError(
                f"Bottle did not return to its horizontal starting pose: "
                f"translation={np.linalg.norm(final_body_p-body_start_p):.4f} m, "
                f"axis_error={orientation_error:.2f} deg")
        result.update(cap_lift_m=cap_lift, measured_cap_turn_degrees=cumulative_turn,
                      cap_target_m=cap_center.tolist(), cap_placement_error_m=placement_error,
                      cap_final_m=pose(cap)[0].tolist(),
                      body_final_m=final_body_p.tolist(),
                      body_final_quaternion_wxyz=quaternion(final_body_r))
    episode.result.update(result)
    (out / "grasp_pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
